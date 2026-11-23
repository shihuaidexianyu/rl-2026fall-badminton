# Booster T1 `be2e` Clean-Sheet Training Pipeline

Single-source-of-truth map of the refactored `be2e` humanoid badminton RL codebase on branch `be2e`.

训练中的失败案例、评测数字校对和复测口径见 [训练踩坑复盘](be2e_training_lessons.md)。

当前 6D 自对弈、评测、续训和课程的修复优先级见 [强化学习代码复审](be2e_code_review.md)。

## 1. Architecture & Module Map

### Core Library (`source/badmintonlab_game/badmintonlab_game/be2e/`)
| Module | Role |
|---|---|
| `action_contract.py` | Uniform `0.5 rad` action contract, `1.5×` PD torque-overshoot clamp (matching official `eval-play`), and unified `STD_PROFILES` (`default`, `finetune`, `precision`, `athletic`). |
| `obs_layout.py` | Frozen **216D Actor / 240D Critic** low-level contract and **76D → 6D** high-level tactical contract (`target_x, target_y, shot_arc, home_x, home_y, intercept_logit`). |
| `network.py` & `ppo.py` | LayerNorm MLP `Be2eActorCritic` (no `EmpiricalNormalization`) and `Be2ePPO` (Split Actor/Critic Adam, Critic-EV dynamic unfreeze, Actor LR warmup, per-mini-batch KL early stop). |
| `ball_state.py`, `ball_triton.py`, `ball_feeder.py` | Triton-accelerated RK4 shuttle free-flight preview, causal intercept anchor, ballistic incoming feed solver, and Stage 2C `StratifiedBallPool`. |
| `rewards.py` | Pure-PyTorch unit-tested reward primitives (locomotion, chase, nearest-side stance anchor, face-net footwork, RK4 placement/tempo-arc, contact-coupled airborne smash, fall clawback). |
| `skill_ladder.py` | Per-environment 5-stage progressive skill ladder (`L0..L4`: forehand/backhand → pinpoint accuracy → full-court sprint → extreme corners → multi-rally + noise/push) with 25% anti-forgetting retention replay. |
| `tactical.py`, `tactical_baseline.py`, `pfsp_pool.py`, `selfplay_env.py`, `fast_selfplay_env.py` | Stage 3 high-level 6D tactical policy (including `intercept_logit` out-of-bounds gate), 8-style baseline opponents, PFSP historical pool, fast surrogate warmup env, and 1 ms PhysX dual-agent self-play env. |

### Environments & Configs (`source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/`)
| Module | Role |
|---|---|
| `loco_cfg.py` | Shared scene/termination/subtask constants + Stage 1 locomotion configs (`Loco`, `LocoFast`, `LocoSprintFast`, `S1bEval`). |
| `hit_cfg.py` | Stage 2 hitting configs (`Hit2A`, `Hit2AFast`, `Hit2B`, `Hit2BFast`, `Hit2BPolish`, `Hit2C`, `Hit2CFast`). |
| `be2e_env_cfg.py` | Backward-compatible re-export barrel for `loco_cfg` + `hit_cfg`. |
| `agents.py` | RSL-RL PPO runner/algorithm configs for Stage 1, Stage 2A/2B, Stage 2BPolish, and Stage 2C. |
| `be2e_env.py` | Stage 1 agile locomotion + virtual recoil environment. |
| `be2e_hit_env.py` | Stage 2 direct-physics hitting, serve & multi-rally environment with modular `_compute_rewards` split (`_compute_loco_and_recovery_terms` / `_compute_chase_and_balance_terms` / `_compute_shot_outcome_events`). |
| `selfplay_cfg.py` | Stage 3 dual-agent 1 ms PhysX self-play config & tactical PPO runner config. |

### CLI Scripts (`scripts/be2e/`)
- **Training**: `train.py` (Stage 1 & 2, `--std_profile {default,finetune,precision,athletic}`), `train_stage3_fast.py`, `train_stage3.py`, and tmux launchers (`launch_tmux.sh`, `launch_stage3_fast_tmux.sh`, `launch_stage3_tmux.sh`).
- **Evaluation & Diagnostics**: `eval_s1b.py`, `eval_stage2.py`, `eval_stage3.py`, `collect_pool_2c.py`, `profile_stage0.py`.
- **Stage 4 export**: `export_stage4.py` writes `stage4.pt` and `player_cfg.py` for submission, plus side-specific configurations for local official play. The model uses standard TorchScript operators. It computes observation features and the RK4 ball preview on CPU, then runs both actors on the input device.
- **Visualization**: `plot_curve.py` (live Braille terminal dashboard, PNG & offline HTML), `record_loco.py`, `record_hit.py`, `record_stage3_match.py`.

---

## 2. Strict Hierarchical Separation Contract

- **Low-Level Executor (Stage 2, `216D → 23D`)**:
  - **No court-boundary (`land_in = 0.0`) awareness**: aims strictly at the commanded `(target_x, target_y)` with commanded `shot_arc`.
  - **Unconditional chase (`miss = 0.0`)**: chases incoming balls past singles lines (`[-6.85, -0.60] × [-2.85, 2.85]`) up to physical reach.
- **High-Level Strategy Network (Stage 3, `76D → 6D`)**:
  - Outputs `(target_x, target_y, shot_arc, home_x, home_y, intercept_logit)` (`INTERCEPT_THRESHOLD = -0.25`).
  - Owns all in/out judgement and tactical placement; leaving an out-of-bounds ball cleanly gates `ball_incoming -> 0` so the low-level executor recovers to `(home_x, home_y)`.

---

## 3. Canonical End-to-End Training Commands (From Scratch MLP)

```bash
# Stage 1: Agile omnidirectional locomotion (5 ms fast -> 1 ms official polish)
bash scripts/be2e/launch_tmux.sh s1_fast --task T1-Be2e-LocoFast-v0 --num_envs 49152 --max_iterations 3000 --seed 42
bash scripts/be2e/launch_tmux.sh s1_polish --task T1-Be2e-Loco-v0 --num_envs 32768 --max_iterations 200 --init_checkpoint <s1_fast_ckpt> --std_profile precision

# Stage 2A -> 2B -> 2BPolish: Serve, full-court hitting & 1 ms precision baseline
bash scripts/be2e/launch_tmux.sh s2a_fast --task T1-Be2e-Hit2AFast-v0 --num_envs 32768 --max_iterations 2700 --init_checkpoint <s1_polish_ckpt> --zero_stage2_obs_weights
bash scripts/be2e/launch_tmux.sh s2b_polish --task T1-Be2e-Hit2BPolish-v0 --num_envs 32768 --max_iterations 200 --init_checkpoint <s2b_ckpt> --std_profile precision

# Stage 2C: Full-court pure target-tracking executor (1.5x PD overshoot, 2 ms -> 1 ms polish)
bash scripts/be2e/launch_tmux.sh s2c_fast --task T1-Be2e-Hit2CFast-v0 --num_envs 32768 --max_iterations 400 --init_checkpoint <s2b_polish_ckpt> --std_profile athletic --pool_path logs/pools/pool_2c_1ms.pt
bash scripts/be2e/launch_tmux.sh s2c_polish --task T1-Be2e-Hit2C-v0 --num_envs 32768 --max_iterations 150 --init_checkpoint <s2c_fast_ckpt> --std_profile precision --pool_path logs/pools/pool_2c_1ms.pt

# Stage 3: 6D Tactical PFSP Self-Play (fast surrogate warmup -> 1 ms PhysX self-play)
bash scripts/be2e/launch_stage3_fast_tmux.sh s3_fast --max_iterations 400
bash scripts/be2e/launch_stage3_tmux.sh s3_physx --ll_checkpoint <s2c_polish_ckpt> --init_checkpoint <s3_fast_ckpt>

# Monitoring & Video
python scripts/be2e/plot_curve.py --watch 10
python scripts/be2e/record_hit.py --checkpoint <ckpt> --task T1-Be2e-Hit2C-v0 --suite fullcourt --output outputs/videos/demo.mp4
```

---

## 4. Preserved Milestone Checkpoints

| Milestone | Path | Key Verified Metrics |
|---|---|---|
| Stage 1 (1 ms polish) | `logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt` | S1b `passed=false`, travel speed `0.541 m/s` against `0.58 m/s`, fall rate `0.20%` |
| Stage 2B (1 ms precision) | `logs/rsl_rl/t1_be2e_hit/2026-11-21_14-28-43_s2b_polish1ms_pro6k/model_200.pt` | Saved report `passed=false`, three-shot clean rate `61.72%` against `65%`, single return `92.68%`, median error `0.292 m` |
| Stage 2C (`jump_v2` training snapshot) | `logs/rsl_rl/t1_be2e_hit/2026-11-22_14-12-29_s2cd_jump_v2/model_499.pt` | Training `~81%` contact, `93.2%` serve, `3.5%` fall, `2.46 m/s` peak speed |
| Stage 2C (de-cluttered clean v5) | `logs/rsl_rl/t1_be2e_hit/2026-11-22_19-22-19_s2cd_clean_v5/model_299.pt` | 1 ms fullcourt demo `8/8` sweet legal-in (`0.43 m` median err, `0%` fall); train `79.5%` contact, `2.50 m/s` |
| Stage 3 (legacy 5D PFSP) | `logs/rsl_rl/t1_be2e_selfplay/2026-11-21_18-52-59_s3_physx_alphago/model_75.pt` | Historical training metric of `89.9%` wins vs 8 tactical styles |

---

## 5. Reward definitions

The full per-stage reward registry — weights, gates, numeric zero points and cross-stage handoffs — lives in
[`be2e_reward_spec.md`](be2e_reward_spec.md). Two rules from it are load-bearing and easy to break:

- **One side definition.** Forehand vs backhand is decided purely by the ball's lateral coordinate in the
  robot's heading frame `H` (`world_to_heading`, x forward toward the net, y left): `y_h <= forehand_y_bias`
  means the forehand face (racket local `+X`). The stance latch, the stance anchor, the contact-side rule, the
  posture bonus and `face_min_align = 0.25` all read that same frame and that same threshold.
- **Hierarchy of rules.** Stage 2B pays `land_in` (learn to land inside); Stage 2C sets `land_in = 0` and
  `miss = 0` (aim only at the commanded point); Stage 3's `win ±1` decides in/out and whether to take the
  shot. A high Stage 2C out-of-bounds rate is therefore by design, not a regression.
