# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Shared-policy self-play for Booster T1 humanoid badminton, built on Isaac Lab (manager-based RL env) and RSL-RL PPO. Each simulated court holds two T1 robots and one shuttle; a single policy controls both players.

Required stack (README is explicit): **Isaac Lab 2.3.2 + Isaac Sim 5.1.0**, Python 3.11, PyTorch 2.7, `rsl-rl-lib>=3.0.1`.

## Commands

All commands run from the repo root. Scripts import `cli_args` / `common` as sibling modules and write logs relative to CWD.

```bash
# Install (editable; the full checkout is required, see "Assets" below)
python -m pip install -e source/badmintonlab_game
python -m pip install -e 'source/badmintonlab_game[video]'   # for --video

# Train (default task BadmintonLab-Game, 2048 courts, 50000 iterations)
python scripts/rsl_rl/train.py --headless
# Smoke check: the only end-to-end validation available
python scripts/rsl_rl/train.py --headless --num_envs 4 --max_iterations 2
# Hydra overrides go after the normal args (env.* = env cfg, agent.* = PPO cfg)
python scripts/rsl_rl/train.py --headless env.process_reward_cap=10
# Resume (restores optimizer + iteration)
python scripts/rsl_rl/train.py --headless --resume --checkpoint path/to/model_1000.pt   # or --load_run RUN_DIR

# Playback: 1 court, deterministic policy; omitting --checkpoint picks the latest in logs/
python scripts/rsl_rl/play.py --checkpoint path/to/model_1000.pt --real-time
python scripts/rsl_rl/play.py --headless --checkpoint path/to/model.pt --video --video_length 500

# Lint / format (config in root pyproject.toml: line-length 120, target py310)
ruff check .
ruff format --check .
```

Logs and checkpoints go to `logs/rsl_rl/badmintonlab_game/<timestamp>[_run_name]/`, with resolved configs in `params/env.yaml` and `params/agent.yaml`. Playback videos go to `<checkpoint_dir>/videos/play/`.

In `train.py`/`play.py`, `AppLauncher` must be constructed before any `isaaclab`/`rsl_rl`/`badmintonlab_game` import. That is why those files (and `scripts/skill/*.py`) are exempt from E402/I001.

### Machine-specific environment (this workstation)

Python with Isaac Lab lives in the uv venv of the sibling repo. Its editable `badmintonlab_game` install points at **that** repo, so always put this checkout first on the path:

```bash
source /personal_fast_storage/badminton/activate.sh
export PYTHONPATH=$PWD/source/badmintonlab_game
```

The official evaluation code (`play` branch, `player_cfg.py` + TorchScript submission, 120-dim reference obs) is checked out at `/personal_fast_storage/badminton/eval-play`. `assets/robots/booster.py` and `assets/court.py` here are copied from it, so the delay bounds (10-40 x 1 ms) and the net-collider filtering match the evaluator.

### T1 skill pipeline (TODO.md)

`TODO.md` is the training spec: train everything from scratch on the official 1 ms x 20 clock. `doc/skill_pipeline.md` maps every TODO section to code, lists commands, and records deviations from the TODO's starting weights.

```bash
python -m pytest -q tests                            # pure-torch tests of skill/*, no Isaac Sim
python scripts/skill/stage0_checks.py --headless     # Stage 0 gate; writes logs/stage0/stage0_report.json
python scripts/skill/train.py --task T1-Skill-Move-v0 --headless --run_name NAME [--init_checkpoint X]
python scripts/skill/eval_s1b.py --headless --checkpoint X       # frozen S1b footwork gate
python scripts/skill/eval_serve.py --headless --phase 2 --checkpoint X
python scripts/skill/export_policy.py --checkpoint X             # TorchScript + numeric checks
```

Autonomous work follows `doc/goal.md` (milestones with machine-checkable gates, per-wake procedure, what may and may not be changed) and appends to `doc/progress.md`. `python scripts/skill/status.py` prints the state of all runs. Long runs are started with `scripts/skill/launch_tmux.sh <name> <train.py args>` in tmux sessions named `bl-game-*`, console log in `logs/console/`. Do not stop `train-*` sessions: those belong to the sibling project.

## Architecture

### Two players in one env, 2N samples for the learner

- `DualAgentBadmintonEnv` (`dual_agent_env.py`) is a `ManagerBasedRLEnv` with `num_envs = N` courts. It has two action terms (`player_0`, `player_1`) and two observation groups (`player_0`, `player_1`). The env-level action has shape `(N, 2·A)`: player 0's joints come first, then player 1's, following the declaration order in `DualActionsCfg`.
- `SharedPolicyVecEnvWrapper` (`shared_policy_wrapper.py`) is the `rsl_rl.VecEnv` given to `OnPolicyRunner`. It exposes **2N samples stacked by player, not interleaved**: rows `[0:N]` are player 0 on every court and rows `[N:2N]` are player 1. Actions are split the same way. Rewards come from `env.agent_reward_buf` of shape `(N, 2)`, transposed and flattened. Done flags are repeated for both players. The env's own `reward_buf` is just the mean of the two players and is not used for learning.
- The task is registered in `tasks/manager_based/badmintonlab_game/__init__.py` with an env cfg entry point and an `rsl_rl_cfg_entry_point` (`agents/rsl_rl_ppo_cfg.py`).

### Canonical court frame / mirroring

The court is centered at each env origin. x runs baseline to baseline, the net is the plane x = 0, and z is up. Player 0 occupies the negative-x half and player 1 the positive-x half (spawned with yaw π). To share one policy, player 1's observations and rewards are mirrored into player 0's frame by negating x and y. That is why most obs/reward functions take a `side` argument (`sign = 1 if side == 0 else -1`). Shuttle and opponent quantities are expressed in the observing robot's base frame or in the canonical court frame.

**Player configs are hand-written mirrors.** `Player0Cfg`/`Player1Cfg` (observations) and `Player0RewardsCfg`/`Player1RewardsCfg` (rewards) in `dual_agent_env_cfg.py` must be kept in sync: same term names, same order, same weights, with robot names and `side` swapped. Player 0's rewards are the standard `cfg.rewards`. Player 1's rewards live in `cfg.player_1_rewards` and run through a second `RewardManager` that the env creates itself. Episode logs are prefixed `Player0/` and `Player1/`, and rally metrics go under `Metrics/Rally/`.

### Custom `step()` and env-owned event state

`DualAgentBadmintonEnv.step()` overrides the base loop. Several reward and termination functions depend on this ordering:

1. On every physics substep (decimation 20, sim dt 0.001, so 50 Hz control, the official play clock): `_apply_shuttle_forces()` applies quadratic drag plus gravity as an external force (the shuttle rigid body has `disable_gravity=True`), then `_detect_landing()` runs.
2. After the substeps, the env updates its own state in this order: `_update_hits` → `_update_rally_result` → `_update_approach_state` → `_update_return_history`.
3. Only then are terminations, both reward managers, resets, and observations computed.

Reward functions in `mdp/rewards.py` read env attributes directly: `just_hit`, `hit_count`, `rally_just_resolved`, `rally_loser`, `approach_reward_event`, `approach_event_distance`, `outgoing_eval_step`. A new state-dependent reward usually means adding a buffer and update logic in the env, plus a reset in `_reset_idx`.

Game rules as implemented:
- **Hits.** A racket↔shuttle contact (sensor `racket_contact_{0,1}`, filtered to the Shuttle prim) counts only if that player is `next_hitter`, so hits must alternate, and only while the rally is unresolved. The env raises in `__init__` unless the contact sensor `history_length` equals `decimation`, because the detector reduces over exactly one control step of substeps.
- **Rally end comes only from shuttle events:** landing (height ≤ `shuttle_landing_detection_height`), out of bounds, or a net fault. A robot falling is deliberately *not* terminal and does not lose the rally. The net fault is judged analytically by interpolating the shuttle's crossing of x = 0 against the net height (`assets/court.py: is_net_fault`). For that reason the physical net collider filters out the shuttle via USD `FilteredPairsAPI` (`spawn_net_collider`): it blocks robots, but the shuttle passes through.
- **Loser.** On a net or out fault, the last hitter loses. On a landing, the player whose half the shuttle landed on loses.
- **Reset.** `mdp.reset_shuttle_drop_state` picks a random opening hitter, drops the shuttle with zero velocity from a mirrored point above that player's half, and writes `env.initial_hitter`. `_reset_idx` then reads `initial_hitter` *after* `super()._reset_idx()` has run the reset events.

### Reward conventions

- Shaping terms are "zero-at-ideal" costs with negative weights. The main signal is `rally_result` (±1 × weight 10), and the win side is paid only if the winner made at least one valid hit.
- One-shot event rewards multiply by `1/step_dt` (`_event_scale`) to cancel the `RewardManager`'s dt scaling.
- The process rewards (`interval_approach`, `outgoing_quality`) are masked once a player's `hit_count` exceeds `hit_cap`, or `env.process_reward_cap` (default 4) if `hit_cap` is unset.
- The env reads `min_height`/`max_height` straight from the `interval_approach` term's params (`cfg.rewards.interval_approach.params`) to track approaches. The reward function itself ignores them. Renaming or removing that term breaks the env.
- `outgoing_quality` is evaluated one control step after the hit (`outgoing_eval_step`), so it sees the post-impact shuttle velocity.

### Assets

- `assets/robots/booster.py` loads the URDF from the **repo checkout** (`PROJECT_ROOT = Path(__file__).parents[5]` → `robots/T1/T1_23dof.urdf`) and caches the converted USD under `tmp/usd/`. The package does not bundle the robot assets, so it only works as an editable install from a full checkout.
- The URDF attaches `racket_link` and `racket_sweet_spot` to the right hand with fixed joints. The scene sets `merge_fixed_joints=False` so those bodies survive conversion: the env looks up `racket_sweet_spot` by name, and the contact sensors attach to `racket_link`. `spawn_urdf_with_racket_material` binds a high-restitution material to the racket on the source env before cloning.
- Actions are joint-position targets with `use_default_offset=True` and per-joint scale `T1_ACTION_SCALE = 0.5 · effort_limit / stiffness`. Actuators are `BoosterDelayedPDActuator` (`actuator.py`): a 2–8 physics-step command delay and a piecewise-linear torque–speed limit. Gains come from motor models (E4310/E6408/…, armature × natural frequency). The ankles use a parallel-mechanism wrapper.
- The court (`assets/court.py`) is built procedurally from cuboids by `create_badminton_court()`. It is attached to the scene with `setattr` in `DualAgentBadmintonEnvCfg.__post_init__`. `BadmintonCourtCfg` also holds the rule geometry (singles bounds by default, net height profile).

### RSL-RL version compatibility

`scripts/rsl_rl/common.py` enforces `rsl-rl-lib>=3.0.1`. It migrates the runner cfg through `isaaclab_rl`'s `handle_deprecated_rsl_rl_cfg` when available, and `load_weights` adapts to the two `runner.load` signatures (`load_cfg=` vs `load_optimizer=`). Route any new runner or checkpoint API use through these helpers.

### Single-robot skill env (`tasks/direct/t1_skill`, `skill/`)

- **Separate from self-play.** `T1SkillEnv` is a `DirectRLEnv` with one robot on the canonical player-0 half (x < 0) and one shuttle. Task IDs: `T1-Skill-Move-v0` (velocity tracking plus automatic curriculum), `-MoveStop-v0` (cruise-stop and the S1b schedule), `-S1b-v0` (frozen evaluation scene), `-Serve-v0`/`-ServeP2-v0` (Stage 1B phases), `-Debug-v0`. The per-env task id (`TASK_*` in `skill_env_cfg.py`) selects commands, rewards and reset.
- **`skill/` is pure torch by design.** It imports no Isaac modules so `tests/` can run without the simulator: `contract.py` (clock, H frame, a_raw → q_target → a_sent), `obs_layout.py` (fixed 203/222 layout; widths are asserted), `s1b.py` (verbatim port of the original evaluator; do not change its numbers), `swing_reference.py` plus `data/serve_reference_z095.json` (FK-solved keyframes, reward-side only), `ballistics.py` (official drag model), `kinematics.py` (URDF FK), `ppo.py` (`TerminalBootstrapPPO`, `SkillVecEnv`), `network.py`.
- **Action separation.** The env receives `a_raw` and clips internally. `SkillPPORunnerCfg.clip_actions` must stay `None` so PPO ratios use `a_raw`. Observations and history store `a_sent`.
- **Substep latching.** The step runs 20 x 1 ms substeps. When a shuttle is near a racket, it records per-substep racket/ball snapshots, and `_latch_ball_events` freezes the state of the substep *before* the first racket contact (one-shot per `shot_id`). Time-outs carry `extras["terminal_obs"]` (pre-reset obs) and `TerminalBootstrapPPO` bootstraps from it.
- **Rewards.** Rewards are additive. Continuous terms are multiplied by `step_dt`; one-shot events (`events` dict) are not. Stage 0's AST check rejects any product of two `gauss`/`exp` kernels in `skill_env.py`.
- **Per-step overhead.** Each policy step costs about 0.25 s of fixed per-substep overhead (actuator delay buffers sync on `.item()`). Throughput therefore comes from env count: about 15k steps/s at 4096 envs.

