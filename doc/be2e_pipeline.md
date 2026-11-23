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

### Recommended: gate-driven full automation with SwanLab

```bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game

# Start (or resume) the complete Stage 1 -> Stage 4 lineage.
python scripts/be2e/pipeline.py --name full_v1

# Inspect the DAG or persisted state without starting a process.
python scripts/be2e/pipeline.py --name full_v1 --plan
python scripts/be2e/pipeline.py --name full_v1 --status

# Explicit offline mode is also supported.
python scripts/be2e/pipeline.py --name full_v1 --swanlab_mode offline
```

The pipeline runs `s1_fast -> s1_polish -> s1_gate -> s2a_fast -> s2b_polish -> s2b_gate ->
s2c_pool -> s2c_fast -> s2c_polish -> s2c_gate -> s3_fast -> s3_physx -> s3_gate -> s4_export`.
State, attempt-specific console logs, reports and checkpoints live under `logs/pipelines/<name>/`.
A crashed training process is resumed only from its newest checkpoint. A failed frozen acceptance gate
stops the chain instead of being hidden by a retry. Stage transfer uses a fresh critic/optimizer; crash
resume restores the optimizer, curriculum/skill ladder and PFSP pool.

### Individual stages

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
bash scripts/be2e/launch_stage3_tmux.sh s3_physx --low_level_checkpoint <s2c_polish_ckpt> --init_weights <s3_fast_ckpt>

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

---

## 6. SwanLab decision dashboard

All pipeline training children use `--swanlab` automatically. The default project is
`badmintonlab-be2e`; runs are private and grouped by pipeline name. The `...-orchestrator` run shows
stage-level progress, while each training run shows **per-PPO-iteration** live state. The local binding
is saved in `<run_dir>/params/swanlab.json` (run id, URL and mode only — never an API key). On an online
crash resume, the newest attempt reuses that run id so the same chart continues.

For an individual Stage 1/2 run, append `--swanlab`; Stage 3 and its fast surrogate accept the same flag.
Use `--swanlab_mode offline` for an explicitly offline run. A transient online failure can fall back to
offline without killing training, so check `params/swanlab.json: mode` before treating a run as cloud-visible.

### Recommended panels

| Panel | Actual metrics | Target / interpretation |
|---|---|---|
| Iteration progress | `Progress/iterations_completed`, `Progress/iterations_remaining`, `Progress/completion_fraction` | `Progress/iterations_target`; ETA is `Progress/estimated_eta_s`, throughput is `Perf/total_fps`. |
| Throughput | `Throughput/learner_samples_per_s`, `Throughput/rollout_samples_per_s` | The first includes rollout and PPO update time. The second measures rollout only. Stage 3 samples are tactical decisions. |
| Stage 1 and 2 behavior | `Loco/*`, `Diag/*`, `Episode_Termination/*`, `Hit/*`, `Jump/*`, `Skill/*` | Compare tracking, falls, movement speed, serve legality, contact, return placement and multi-shot quality. Metrics appear when the rollout observes the relevant sample. |
| Stage 2 level evidence | `Skill/L0..L4_{pass,samples}`, `Skill/L0..L4_{frontier,replay}_{pass,samples}` | Pass rates are weighted by completed attempts across the rollout. Frontier drives promotion; replay measures retention and must not be mistaken for new mastery. Zero-sample levels have no pass-rate point. |
| Stage 1 and 2 rewards | `Episode_Reward/<term>` | Signed reward contribution for finished episodes, divided by the configured episode horizon in seconds. |
| Stage 3 rewards | `Reward_Transition/<term>`, `Reward_Per_Second/<term>` | Signed learner-only contributions before PPO discounting. Includes action smoothness, saturation, net cross, self-fall and rally outcome. Per-second values use elapsed learner simulation time. |
| Stage 3 rally evidence | `SP/*_rate`, `SP/mean_rally_hits`, `SP/rally_samples`, `SP/learner_serve_attempts` | Rally rates and means are weighted by completed rallies, not by the number of macro-steps. Learner serve faults use learner serve attempts as their denominator. |
| Actor / Critic | `LearningState/actor_frozen`, `critic_frozen`, `actor_active`, `critic_active`, actor/critic LR, update batch counts, warmup remaining | `LearningState/critic_ev` versus `Target/PPO/critic_unfreeze_ev`; `Loss/mean_kl` versus `Target/PPO/desired_kl` and `max_kl`. |
| Optimization health | `LearningState/*grad_norm_mean`, `*grad_norm_max`, `LearningState/kl_early_stop`, `Policy/action_std_*` | `Policy/std_per_joint/<name>` exposes each low-level joint or each of the six tactical actions. |
| Hierarchical freeze scope | `LearningState/low_level_actor_frozen`, `high_level_training_scope` | In Stage 3 the low-level executor is frozen while the tactical Actor/Critic trains. |
| Environment levels | `EnvState/mastered_level_count/L0..L4` and matching fractions | Current per-env frontier/highest unlocked level, read directly from the ladder tensors. |
| Actual episode levels | `EnvState/active_episode_level_count/L0..L4`, `EnvState/replay_fraction` | The episodes being simulated now, including the 25% retention replay; do not confuse these with mastered level. |
| Ladder evidence | `EnvState/frontier_fail_streak_*`, `catastrophic_failures_total`, `l0_side_passed/*`, `l1_arc_passed/*` | `Target/Skill/...` contains the distance, landing error, speed, side, yaw, face and arc requirements. |
| Task mix | `EnvState/subtask_*`, `EnvState/hit_task_*`, `EnvState/receive_distance_level_*` | Current environment assignments, not episode-end averages. |
| Loco / Stage 2 curriculum | `Curriculum/*`, `HitCurriculum/*` | Compare with `Target/Curriculum/*`, `Target/HitCurriculum/*`; individual condition bits are under `TrainingReadiness/`. |
| PFSP | `PFSP/warmup_rallies`, `win_vs_*`, serve/fall/rally EMAs, `PFSP/courts_count/*`, all 8 `PFSP/baseline_style_*` series | `Target/PFSP/*` and `TrainingReadiness/PFSP/promotion/*`; `phase_selfplay=0/1` is warmup/self-play. Style counts/fractions include only courts actually playing a baseline. |
| Historical opponents | `PFSP/snapshot/<stable_tag>/{win_rate,games,iteration,retired,current_slot,assigned_courts}` | The stable tag prevents a retired slot from re-labeling another opponent's history. `current_slot` may change; the tag is the time-series identity. |
| Tactical behavior | `Tactical/action_mean/*`, `action_std/*`, `action_saturation/*` | `Tactical/decision_hz_last`, `macro_steps_min/max` show the actual schedule, not just its configured default. |
| Whole pipeline | `Pipeline/stages_completed`, `Pipeline/stages_remaining`, `Pipeline/completion_fraction` | `Pipeline/stages_total`; this orchestrator channel is event-based, whereas child training channels update every iteration. |

### Fast surrogate versus PhysX freeze metrics

The fast surrogate has no low-level Actor module, so `LearningState/low_level_actor_frozen` is intentionally
absent there. Its trainable tactical Actor/Critic remain visible under `LearningState/actor_*`, `critic_*`.
The PhysX Stage 3 run owns a real frozen low-level executor and additionally reports
`LearningState/low_level_actor_frozen=1` and `LearningState/high_level_training_scope=1`.

### Observability smoke verification (not a trained acceptance result)

On 2026-11-23, an independent **CPU-only** fast-surrogate smoke ran 128 courts for two PPO iterations and
uploaded [SwanLab run `cl5p7bjc`](https://swanlab.cn/@shihuaidexianyu/badmintonlab-be2e/runs/cl5p7bjc).
Cloud readback confirmed two actual points for all 24 sampled applicable keys, including every
`Reward_Transition` component, `Reward_Per_Second`, rally/serve sample counts, tactical action statistics,
Actor/Critic active state, and all eight baseline styles. At the last iteration the eight style counts summed
to exactly 128 active baseline courts. This validates collection and upload only; it is not a policy-quality
or frozen-gate result. Stage 2's full level/denominator key contract and the orchestrator's Eval/Pipeline
payloads are covered by simulator-free tests; a future real Stage 2 run and PhysX Stage 3 run still need
their own cloud and numerical verification.

### Frozen acceptance: target versus actual

`acceptance.py` is the single threshold source used by the three evaluators and by the SwanLab reporter.
After each stage gate, the orchestrator uploads:

- `Eval/<stage>/actual/<criterion>` — measured frozen-evaluation value;
- `Eval/<stage>/target/<criterion>` — required threshold;
- `Eval/<stage>/margin/<criterion>` — signed distance to the threshold, **positive means passing**;
- `Eval/<stage>/passed/<criterion>` — `0` or `1`;
- `Eval/<stage>/criteria_passed`, `criteria_total`, `criteria_pass_fraction`, `gate_passed` — summary.

The full threshold map, comparison direction and report path are also stored in SwanLab config under
`acceptance_targets`. `TrainingReadiness/*` is only an in-training curriculum/PFSP signal; it is **not**
a substitute for these frozen `Eval/*` gates. Likewise, an L4 ladder count means those envs unlocked the
L4 frontier, not that the final Stage 2/3 acceptance gates passed.
