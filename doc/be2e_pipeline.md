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
| `arm_sweep.py` | Stage 1.5 scripted right-arm takeover: FK-screened collision-free pose library (hub = racket-ready guard) and per-env min-jerk hub <-> pose trajectories. Pure torch. |
| `rewards.py` | Pure-PyTorch unit-tested reward primitives (locomotion, chase, nearest-side stance anchor, face-net footwork, RK4 placement/tempo-arc, contact-coupled airborne smash, fall clawback). |
| `skill_ladder.py` | Per-environment 5-stage progressive skill ladder (`L0..L4`: forehand/backhand → pinpoint accuracy → full-court sprint → extreme corners → multi-rally + noise/push) with 25% anti-forgetting retention replay. |
| `tactical.py`, `tactical_baseline.py`, `pfsp_pool.py`, `selfplay_env.py`, `fast_selfplay_env.py` | Stage 3 high-level 6D tactical policy (including `intercept_logit` out-of-bounds gate), 8-style baseline opponents, PFSP historical pool, fast surrogate warmup env, and 1 ms PhysX dual-agent self-play env. |

### Environments & Configs (`source/badmintonlab_game/badmintonlab_game/tasks/direct/t1_be2e/`)
| Module | Role |
|---|---|
| `loco_cfg.py` | Shared scene/termination/subtask constants + Stage 1 locomotion configs (`Loco`, `LocoFast`, `LocoSpeed`, `LocoSpeedFast`, `LocoReady`, `LocoSprintFast`, `S1bEval`). |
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

The pipeline runs `s1_fast -> s1_polish -> s1_gate -> s1_ready -> s1_ready_gate -> s2a_fast -> s2b_polish -> s2b_gate ->
s2c_pool -> s2c_fast -> s2c_polish -> s2c_gate -> s3_fast -> s3_physx -> s3_gate -> s4_export`.
State, console logs, reports and checkpoints live under `logs/pipelines/<name>/`.
The pipeline runs frozen evaluation every 25 PPO iterations in `s1_polish` (100-iteration budget) and `s1_ready` (300-iteration 1 ms racket-ready fine-tune with the scripted arm takeover), every 50 in
`s2b_polish` and `s2c_polish`, and every 100 in `s3_physx`. It hands the first passing checkpoint to the next stage. An interim failure
resumes training from that checkpoint. If the budget runs out, the pipeline stops with the final report.
Fast preparation stages use their configured training schedules. Each evaluation runs after the training
process exits, so the evaluator and training do not compete for GPU memory.
Stage transfer uses a fresh critic and optimizer. Within a stage, resume restores the optimizer,
curriculum or skill ladder, and PFSP pool as applicable.

Stage 1/2 training applies the same 10-40 ms actuator delay window as the official evaluator
(`be2e/actuator_delay.py`), and the pipeline passes explicit `--jitter_start_iter` /
`--fine50hz_start_iter` values to both Stage 3 entry points, so the final high-level policy sees
50 Hz before the mirror gate. `s2c_polish` has 300 iterations because it must re-satisfy the full
Stage 2 gate after the 2C overshoot/ball-pool change.

### Stage-entry Server酱 briefings

`pipeline.py` sends one Chinese briefing the first time it enters each stage (not on retries or
resumes of the same stage). Inject the key through the training command environment:

```bash
SERVERCHAN_SENDKEY='<your-sendkey>' python scripts/be2e/pipeline.py --name full_v1
```

`--notify auto` (default) sends only when `SERVERCHAN_SENDKEY` is set; `--notify on` requires it;
`--notify off` disables it. The key is read at send time and never written to `state.json`, logs,
or subprocess command lines. A failed notification prints one warning and never stops training.
The briefing includes the stage index, task, env/iteration budget, upstream checkpoints, the
previous stage's gate verdict, the run log path and the SwanLab URL.

### Individual stages

```bash
# Stage 1: Agile omnidirectional locomotion (5 ms fast -> 1 ms official polish)
bash scripts/be2e/launch_tmux.sh s1_fast --task T1-Be2e-LocoSpeedFast-v0 --num_envs 49152 --max_iterations 3000 --seed 42
bash scripts/be2e/launch_tmux.sh s1_polish --task T1-Be2e-LocoSpeed-v0 --num_envs 32768 --max_iterations 100 --init_checkpoint <s1_fast_ckpt> --std_profile precision

# Stage 2A -> 2B -> 2BPolish: Serve, full-court hitting & 1 ms precision baseline
bash scripts/be2e/launch_tmux.sh s2a_fast --task T1-Be2e-Hit2AFast-v0 --num_envs 32768 --max_iterations 2700 --init_checkpoint <s1_polish_ckpt> --zero_stage2_obs_weights
bash scripts/be2e/launch_tmux.sh s2b_polish --task T1-Be2e-Hit2BPolish-v0 --num_envs 32768 --max_iterations 200 --init_checkpoint <s2b_ckpt> --std_profile precision

# Stage 2C: Full-court pure target-tracking executor (1.5x PD overshoot, 2 ms -> 1 ms polish)
bash scripts/be2e/launch_tmux.sh s2c_fast --task T1-Be2e-Hit2CFast-v0 --num_envs 32768 --max_iterations 400 --init_checkpoint <s2b_polish_ckpt> --std_profile athletic --pool_path logs/pools/pool_2c_1ms.pt
bash scripts/be2e/launch_tmux.sh s2c_polish --task T1-Be2e-Hit2C-v0 --num_envs 32768 --max_iterations 300 --init_checkpoint <s2c_fast_ckpt> --std_profile precision --pool_path logs/pools/pool_2c_1ms.pt

# Stage 3: 6D Tactical PFSP Self-Play (fast surrogate warmup -> 1 ms PhysX self-play)
bash scripts/be2e/launch_stage3_fast_tmux.sh s3_fast --max_iterations 400 --jitter_start_iter 300 --fine50hz_start_iter 350
bash scripts/be2e/launch_stage3_tmux.sh s3_physx --low_level_checkpoint <s2c_polish_ckpt> --init_weights <s3_fast_ckpt> --jitter_start_iter 450 --fine50hz_start_iter 540

# Monitoring & Video
python scripts/be2e/plot_curve.py --watch 10
python scripts/be2e/record_hit.py --checkpoint <ckpt> --task T1-Be2e-Hit2C-v0 --suite fullcourt --output outputs/videos/demo.mp4
```

### Stage 1 per-environment curriculum

`s1_fast` and `s1_polish` use the same shared PPO policy across environments. Each environment locks
its task difficulty, speed caps, actuator delay and disturbance scales at reset. L0 uses forward-cone
walking and a fixed 10 ms delay. L1 adds omnidirectional movement and controlled stops with shorter
agile targets and milder delay and disturbances. L2 opens the full target and delay ranges and adds
in-motion retargeting.

Each environment advances after at least five passes in its last eight scored movement episodes, with
passes in both coverage categories (left/right at L0, agile/S1b at L1 and L2). A pass requires real
progress and speed tracking at L0, or arriving and holding the S1b stability criteria for 0.30 s
before the deadline at L1/L2 (while finishing the episode without falling or racket-ground contact).
Falls, racket-ground contact and unscored movement attempts count as failures. At L2, four failures
in a row, or at most two passes in a full window, drop the environment back to L1 (L1 never falls
back to cold-start L0). Eligible environments have a 15% chance of sampling a previously passed
lower level at reset. Replay and idle outcomes have their own metrics and carry no weight in the
movement window.

`--resume` restores the per-env levels and evidence windows for the same environment count. Stage 1
fast-to-polish transfer with `--init_checkpoint` carries the level distribution and collects fresh
evidence at the new physics step size. The fixed S1b acceptance suite runs independently of the
training curriculum.

### Stage 1.5 scripted right-arm takeover

`T1-Be2e-LocoReady-v0` hands the right arm (shoulder pitch/roll, elbow pitch/yaw) to the environment in
40% of the episodes (`Be2eArmSweepCfg`). The arm alternates between the racket-ready guard (plus up to
0.15 rad noise) and poses from a 512-entry library. The library is screened with URDF forward kinematics:
every point of the straight joint-space path from the guard must keep the forearm and racket clear of the
torso, head, left arm, legs and the floor. Segments follow a minimum-jerk profile (40% are 0.1-0.2 s
swings, peak speed at most 20 rad/s). The footwork therefore trains while the arm really moves and pushes
back on the trunk.

In takeover episodes the policy's four right-arm outputs never reach the robot. The env adds an
`action_mask` observation group, and `Be2ePPO` drops the masked joints from the PPO ratio
(`masked_log_prob`). `arm_ready`, torque, action-rate and soft-limit terms ignore those joints too.
`ArmSweep/*` metrics compare fall rate and tracking between takeover and own-arm episodes.

`stage1_ready_gate` runs S1b twice. The plain pass is unchanged: the library uses a private generator, and
nothing is drawn from the global RNG until a takeover is live. The second pass takes over the arm in every
episode and is reported under `arm_sweep`. Its thresholds are in `be2e/acceptance.py`.

### Stage 2A and 2B per-environment curriculum

The 2A and 2B training tasks lock feed settings, task mix and phase-dependent reward weights at
reset. Each environment starts at its configured stage. From 2A, promotion requires four legal
serves in the last four serve episodes and at least six passes in the last eight receive episodes,
with no falls in that receive window. The 2A reward bridge fades with completed 2B frontier
experience. Its coefficient updates at reset.

2B widens the receive-distance cap one level at a time after six passes in eight finished receive or
rally episodes, including a passed single return and a passed full rally. A pass requires legal
physical landings and completed recovery for the assigned trial. Falls before feed, partial rallies,
and timeout-only predicted landings count as failures. Four consecutive receive/rally failures
or at most two passes in a full window lower the cap by one level. Falling below the first 2B level
returns the environment to near-body 2A training. A reset has a 25% chance of replaying a previously
passed lower level when one exists. Replay outcomes have their own metrics and preserve frontier
evidence. `--resume` restores levels, bridge progress and evidence windows at the same environment
count. The 2B Polish task runs the 1 ms configuration with a fixed 2.8 m receive cap.

### Stage 2C per-environment curriculum trial

Set `--skill_ladder_mode windowed` on `train.py` or `launch_tmux.sh` for the new ladder. Fresh runs
default to `legacy`. For a paired run, use the same `--init_checkpoint`, seed, pool, environment count,
and iteration budget for `legacy` and `windowed`. Evaluate both checkpoints with `eval_stage2.py
--task T1-Be2e-Hit2C-v0` and the same suite seed and trial counts.

Each environment needs six passes in its last eight frontier trials. L0 needs both forehand and
backhand, L1 needs both arc bands, and L4 mastery needs at least two completed multi-shot trials
in the window. Four consecutive failures or at most two passes in eight trials move it down one
level. Each level change starts a fresh evidence window. Falls before the feed and unfinished
timeouts count as attempts. Replay takes 25% of eligible receive/rally episodes and contributes
to PPO and retention metrics. Frontier trials determine level changes.

`EnvState/current_level_*`, `EnvState/mastered_level_*`, and `EnvState/active_episode_level_*` report
the training level, highest passed level, and actual live receive/rally level. `Skill/L*_frontier_*`
and `Skill/L*_replay_*` include sample counts, and `Skill/L*_*_count` reports falls, timeouts and
level transitions by the sampled level. Resume inherits the saved mode and evidence window. An
explicit `--skill_ladder_mode windowed` can migrate a legacy checkpoint using its saved level and
an empty window.

### Stage 3 opponent transition

In `--phase auto`, the global warmup gate starts a linear transition lasting four completed rallies
per court, counted across all courts. Only resetting courts pick up the expanded self-play and
historical quotas. The default final mix is 50% latest self-play, 30% historical PFSP and 20% rule
baseline. Check `SP/selfplay_ramp_progress` for the schedule and `SP/nonbaseline_court_fraction`
for the mix in play. Checkpoints preserve the transition progress. An explicit fresh
`--phase selfplay` starts at the final quotas, including the fixed two-sided learner layout.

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

## 6. SwanLab 看板

新建的训练和流水线默认使用 `simple`，图表只有 `分组/指标` 两层。比率用百分比，预计剩余时间用分钟。
续训沿用已保存的格式，不再因为带 run ID 就退回英文全量看板；老 run 没有记录格式时也按 `simple` 处理。
流水线会为各阶段自动启用 SwanLab。单独训练时加 `--swanlab`，也可在离线环境加
`--swanlab_mode offline`。`params/swanlab.json` 会保存实际模式、看板格式和 run ID。

### 关键指标页

`simple` 看板里，所有阶段的决定性指标都写在同一个 **① 关键指标** 分组下，SwanLab 会把它渲染成
一个独立的图表区，只有这几张图，其余分组不用展开。

| 阶段 | 这一页上的图 |
|---|---|
| Stage 1 | 移动跟踪 (0-1)、移动速度、峰值速度、跌倒率、L1 攻关通过率 |
| Stage 2 | 触球率、落点误差、发球过高、追球速度、跌倒率 |
| Stage 3 | 对基线胜率、每分平均拍数、本方发球违例、本方跌倒率、自对弈切换进度 |

`已训练轮数` 由三个阶段共用，因此在同一张图上跨阶段连成一条线。指标名在各阶段之间保持一致，
所以 `full_v1` 组里打开这个分组，就是整条流水线的一页。需要固定成独立的看板时，在 SwanLab 网页
上新建自定义看板，把这一组图加进去即可。

| 想看什么 | 打开哪个分组 | 常用指标 |
|---|---|---|
| 跑到哪了 | 训练 | 已完成轮数、本段预计剩余时间、每秒采样步数、平均回合奖励 |
| 策略表现如何 | 表现 | Stage 1 看移动速度、跟踪得分和跌倒率。Stage 2 看触球、落点误差，再到攻关页看发球、接发和多拍。Stage 3 看基线胜率、每分平均拍数和本方违例率 |
| 难度是否在提高 | 课程 | 当前档和出场档各占多少、这一轮升退了多少、正在回练的比例 |
| 晋级证据是否足够，旧技能有没有退化 | 攻关 / 回练 | 分等级的通过率及样本数。Stage 2A 和 2B 按发球、单拍或多拍分别展示有样本的指标 |
| Stage 3 对手切换到哪了 | 对手 | 自对弈切换进度、各类对手的实际场地占比 |
| 策略是否在更新 | 优化 | 策略更新开关、学习率、价值预测解释方差、策略更新幅度和探索噪声 |
| 流水线和冻结验收到哪了 | 流程 / 验收 | 当前步骤、完成进度、各阶段的实测曲线和文字摘要 |

**当前档**是每个环境的攻关等级。**出场档**是正在进行的回合实际采样的等级，包含回练。
**攻关**使用当前等级的样本，**回练**使用已通过的旧等级样本。通过率沿用训练的聚合口径，按已结算样本数加权。
某档没有样本时只显示已有的样本计数。Stage 2A 在课程和证据图里标为 `2A`，Stage 2B 按 `L1` 起的档位显示。

简洁看板将每轮完整指标按原字段保存到训练目录的 `swanlab_metrics_raw.jsonl`，包括奖励分项、
各关节噪声和梯度、对手快照以及课程内部状态。需要在 SwanLab 查看全套原始曲线时，使用
`--swanlab_metrics full`。流水线自动续训沿用已有 run 的格式，显式切换格式会创建新的看板 run。
手动指定 `--swanlab_run_id` 时，给简洁看板续训需同时传 `--swanlab_metrics simple`。

`acceptance.py` 定义了冻结验收的阈值。流程 run 的配置页在 **验收门槛** 显示方向和阈值，单位与实测图一致。
每次评测的 `验收/结果摘要` 显示用掉的训练轮数、是否晋级以及未达标项的实测值和门槛。完整报告随流程 run 保存。

2026-11-23 的旧版全量采集验证使用 CPU 快速代理完成了两轮 PPO，并在
[SwanLab run `cl5p7bjc`](https://swanlab.cn/@shihuaidexianyu/badmintonlab-be2e/runs/cl5p7bjc) 核验了采集结果。
