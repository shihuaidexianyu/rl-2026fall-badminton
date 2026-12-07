# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Booster T1 humanoid badminton on Isaac Lab and RSL-RL/PyTorch. The repository contains three training generations:

- Original shared-policy manager-based self-play and the V1 hierarchical BE2E pipeline.
- V2: a clean hierarchical controller (legs, upper body/residuals, tactical self-play).
- V3: the current deployment lineage—distill the V2 teacher into one recurrent end-to-end policy, then fine-tune with PFSP PPO and export TorchScript.

Required simulator stack: **Isaac Lab 2.3.2 + Isaac Sim 5.1.0**, Python 3.11, PyTorch 2.7, `rsl-rl-lib>=3.0.1`.

## Setup and commands

Run commands from this repository root. Scripts rely on their CWD for logs and on sibling-module imports. On this workstation:

```bash
cd /home/hw/badminton
source ./activate.sh                    # Bash script: main venv + WSL CUDA library path
cd BadmintonLab-Game
export PYTHONPATH="$PWD:$PWD/source/badmintonlab_game${PYTHONPATH:+:$PYTHONPATH}"
```

The repository root is needed for `scripts.be2e` imports in tests. The package path prevents imports resolving to another checkout. Training and `../eval-play` both use the module name `badmintonlab_game`; do not mix them in one process.

```bash
# Install into an existing Isaac Lab environment
python -m pip install -e 'source/badmintonlab_game[dev]'
python -m pip install -e 'source/badmintonlab_game[video]'  # video recording
python -m pip install 'swanlab>=0.10.6'                       # logging + all pipeline tests

# Simulator-free unit tests and a single test
python -m pytest -q tests
python -m pytest -q tests/test_be2e_v3.py::test_preprocess_180_symmetry_and_shape

# Lint; scope formatting to changed Python files (doc/blog contains archived code blocks)
ruff check .
ruff format --check <changed-python-files>

# Original manager-based PPO baseline
python scripts/rsl_rl/train.py --headless
python scripts/rsl_rl/train.py --headless --num_envs 4 --max_iterations 2  # smoke
python scripts/rsl_rl/train.py --headless --resume --checkpoint path/to/model_1000.pt
python scripts/rsl_rl/play.py --checkpoint path/to/model_1000.pt --real-time
# Hydra overrides follow normal args, e.g. env.process_reward_cap=10 or agent.* fields.

# V2 individual stages (checkpoint paths are examples of the required handoffs)
python scripts/be2e_v2/train_2a.py --task T1-Be2eV2-Stage2AFast-v0 --headless --num_envs 32768
python scripts/be2e_v2/train_2a.py --task T1-Be2eV2-Stage2A-v0 --headless --init_checkpoint <fast-2a.ckpt>
python scripts/be2e_v2/train_2b.py --headless --stage2a_checkpoint <verified-2a.ckpt>
python scripts/be2e_v2/train_3.py --headless --stage2a_checkpoint <2a.ckpt> --stage2b_checkpoint <2b-or-2c.ckpt>
python scripts/be2e_v2/export_v2.py --stage2a_checkpoint <2a.ckpt> --stage2b_checkpoint <2b-or-2c.ckpt> \
  --stage3_checkpoint <stage3.ckpt> --output_dir outputs/export_v2/<run>

# V3 export: standalone policy.pt + player configs + isolated numeric/TorchScript checks
python scripts/be2e_v3/export_v3.py --checkpoint <v3.ckpt> --out_dir outputs/export_v3/<run> --zip

# Monitoring (reads logs/console/)
python scripts/be2e/plot_curve.py --html
```

The workspace-level `../smoke-local.sh [cuda:0|cpu]` runs one original-PPO iteration with one court. Logs normally go under `logs/`; exports and videos go under `outputs/`.

### Legacy paths in V3 entry points

V3 training entry points are `scripts/be2e_v3/train_dagger.py` (Phase 1) and `train_rl_v3.py` (Phase 2, requires `--init_checkpoint`). Before running them on this workstation, migrate their teacher paths: `V2TeacherGPU.from_default_v2()` defaults `repo_root` to `/personal_fast_storage/BadmintonLab-Game`, which does not exist here. Also pass explicit repo-local `--log_dir`, `--export_dir`, and `--v1_checkpoint` values; the V3 CLI defaults contain the same legacy prefix.

`scripts/be2e_v2/verify_eval_play_v2.py` stages an isolated official evaluation without modifying `eval-play`, but its `OFFICIAL_EVAL_PLAY` constant also has a legacy absolute path. Point it to `../eval-play` before using the verifier or `export_v3.py --eval_opponents`. Older `run_v3_*.sh` launchers are historical examples; newer repo-relative launchers show the current continuation style, not a from-scratch recipe.

## Architecture

### Shared two-player court and original PPO wrapper

- `DualAgentBadmintonEnv` is a `ManagerBasedRLEnv` with N courts, two robots and one shuttle per court. `SharedPolicyVecEnvWrapper` exposes **2N samples stacked by player**, not interleaved: `[0:N]` is player 0 and `[N:2N]` is player 1. It reads `agent_reward_buf (N,2)`; the env mean reward is not the shared-policy learning signal.
- The court frame has x baseline-to-baseline, net at x=0, z up. Original player-1 observations/rewards are mirrored into player 0's canonical frame by negating x/y. `Player0Cfg`/`Player1Cfg` and the two reward configs are hand-written mirrors: preserve term names, order and weights when editing them.
- `step()` now processes drag, landing, contacts and rules through `_fused_dual_substep_events()` on **every physics substep**. The official path is 1 ms × 20 = 50 Hz control. It detects contact edges, wrong-turn/double-hit and >1.15 m serve faults, then net/out/landing outcomes. A robot falling alone does not resolve a rally. Contact sensor history must equal `decimation`.
- After substeps, the normal path updates post-hit/approach/return state, then terminations, both reward managers, resets and observations. V2/V3 wrappers may set `skip_manager_obs_rew` and `defer_reset`; in that path the wrapper owns raw observations, rewards and deferred resets. Do not bypass that bookkeeping or reset recurrent state early.
- One-shot rewards compensate for manager dt scaling with `1/step_dt`; continuous shaping is dt-scaled. `outgoing_quality` reads the post-impact shuttle one control step after contact. The approach tracker still reads `interval_approach.params` directly, so renaming that term breaks the env.

### V1 BE2E (`be2e/`, `tasks/direct/t1_be2e/`, `scripts/be2e/`)

V1 trains a 216D→23D low-level executor and a 76D→6D tactical policy. Stage 2C deliberately disables court-boundary and miss decisions; Stage 3 owns placement and whether to intercept. Its self-play layer combines frozen low-level execution, tactical macro-steps, rule opponents and a PFSP history pool. `doc/be2e_pipeline.md` is the detailed V1 command and reward reference. The `be2e/pipeline.py` DAG automates that V1 lineage, not V2/V3.

### V2 hierarchy (`be2e_v2/`, `tasks/direct/t1_be2e_v2/`)

- Stage 2A is the 12-DoF leg chassis. Stage 2B adds 9 upper-body outputs plus 4 leg offsets; Stage 2C can add a bounded 25D residual while freezing the base actors. Stage 3 trains 5–50 Hz tactical actions over the frozen executor and exact ballistic solver.
- `V2SelfPlayHierarchicalVecEnv` adapts the shared `DualAgentBadmintonEnv`, preserving per-side histories, command latches and PFSP assignments across macro-steps. Resume data includes optimizer, curriculum and opponent-pool state; do not treat an actor-only checkpoint as a full resume.
- `stage4_v2_policy.py` combines tactical, RK4/intercept and low-level actors into a stateful 115D→23D TorchScript policy. It has no Isaac imports, so CPU parity, reset and symmetry tests run without simulator startup.

### V3 recurrent policy (`be2e_v3/`, `scripts/be2e_v3/`)

- Phase 1 (`train_dagger.py`) uses online V2-50Hz teacher labels on the V2 self-play court. Phase 2 (`train_rl_v3.py`) uses an asymmetric privileged critic, BPTT, KL anchors and latest/historical/V2/V1 opponents.
- The actor receives only raw 115D observations. `preprocess_raw_115_to_140()` performs side canonicalization and heading-frame geometry; the last 23D action is internal state. A fast MLP and `GRUCell(256)` fuse into 23D actions. Teacher physics/tactics auxiliary targets and the privileged critic are training-only.
- Export freezes normalization and removes the auxiliary head and exploration state. The exported module contains no RK4, aerodynamic/court constants or rule-based tactical state machine. It owns `h` and `last_a`, resets them per court from raw index 114, and supports dynamic batch sizes; a batch-size change starts fresh state.
- V2/V3 raw observations are intentionally **unmirrored with a side flag**, unlike the original manager-based mirror configs. Keep the 115-field order in the player-config template, GPU raw extractor, preprocessing and TorchScript export exactly aligned.

#### V3 local failure pool and counterfactual specialist

Failure capture is **disabled by default**. Enable it in the normal full-rally PPO process with `--failure_pool_path`; keep the usual latest-self/history/V2/V1 partitions so local repair does not replace overall training:

```bash
python scripts/be2e_v3/train_rl_v3.py --headless --device cuda:0 \
  --init_checkpoint <phase2-init.ckpt> --log_dir logs/be2e_v3/<run> \
  --export_dir outputs/export_v3/<run> --v1_checkpoint <v1-policy.pt> \
  --failure_pool_path logs/be2e_v3/<run>/failure_pool.pt \
  --failure_capture_courts 16 --failure_pool_size 0 \
  --failure_held_out_fraction 0.1 \
  --failure_events_per_iter 8 --failure_max_event_steps 128

python scripts/be2e_v3/train_counterfactual.py --headless --device cuda:0 \
  --checkpoint <phase2.ckpt> --failure_pool logs/be2e_v3/<run>/failure_pool.pt \
  --output_dir logs/be2e_v3/<run>-counterfactual \
  --export_dir outputs/export_v3/<run>-counterfactual \
  --iterations 1 --cases_per_iter 4 --branches 2 --epochs 4

# Return to complete rallies; critic-only warmup is optional but useful after specialization.
python scripts/be2e_v3/train_rl_v3.py --headless --device cuda:0 \
  --init_checkpoint <phase2-init.ckpt> \
  --resume logs/be2e_v3/<run>-counterfactual/model_final.pt \
  --ref_anchor_mode resume --resume_critic_warmup_iters 2 \
  --max_iterations <absolute-final-iteration> \
  --failure_pool_path logs/be2e_v3/<run>/failure_pool.pt \
  --log_dir logs/be2e_v3/<run>-continued --export_dir outputs/export_v3/<run>-continued \
  --v1_checkpoint <v1-policy.pt>
```

For repeated alternating cycles, copy and edit `scripts/be2e_v3/joint_v3.example.json`, then use the resumable driver:

```bash
python scripts/be2e_v3/train_joint.py --config <joint-config.json>
# Continue after an interrupted stage or add more cycles from joint_state.json.
python scripts/be2e_v3/train_joint.py --config <joint-config.json> --resume_joint
```

- `train_joint.py` runs PFSP and the one-court specialist in separate processes. It carries the root failure pool and full optimizer state across cycles (`--resume_optimizer`), resumes the next PFSP cycle from the specialist checkpoint, and feeds recent PFSP/specialist versions back as historical opponents. Empty pools skip specialization. The joint cycle is the specialist's spaced-review `--schedule_step`. `joint_state.json`, per-stage console logs, checkpoints, and cycle summaries make an interrupted run resumable; do not start a new run in a non-empty output directory. Intermediate joint PFSP stages use `--skip_export`; export a selected checkpoint separately after training so isolated CUDA verification cannot compete with a full GPU training scene. A correctly versioned `model_final.pt` is sufficient to resume a completed PFSP stage even if its optional export failed.
- The ring snapshots only a small stratified set of courts. A case contains one court's root/joint state, actuator targets and delay queues, shuttle/contact/referee state, learner `h`/`last_a`, KL-reference `h`, and a `[T,2,A]` original action tape. Positions are court-local so a case can move to the specialist's court 0. Pool entries are CPU-owned and atomically persisted across iterations/processes.
- Normal rollouts are never rewound or hard-reset. Other courts' post-reset `scene.write_data_to_sim()` calls are recorded because they also advance explicit actuator delay queues; validation replays those writes at the same boundaries.
- Incoming-shot cases are **event-anchored, not failure-backward windows**. The first learner decision after opponent contact starts the case; the tape covers movement and swing through learner contact, then continues only to adjudicate the outgoing shot. An untouched in-bounds landing on the learner's side closes a missed-return window. `window_kind` and `learner_contact_offset` record these boundaries. `--failure_max_event_steps` is only a safety cap: incomplete or late suffixes are rejected rather than silently truncated. Opening-serve faults use rally start; falls outside an incoming response retain a bounded stability window.
- Before training a case, the independent single-court process replays both original action streams. Learner contact must match exactly and no new pre-contact fall is allowed. The failure kind must reproduce; only post-contact shot-outcome timing has a small configurable tolerance (`--source_outcome_tolerance`, default four control steps) for cross-court PhysX drift. Misses/falls get no timing tolerance. Rejected cases do not enter the update. New branches resample only the learner while replaying the opponent tape; this is fixed-context counterfactual learning, not live self-play against a reacting opponent.
- `--eval_only` measures fresh-branch recovery without updating the model, advancing review schedules, or changing UCB statistics. `--branch_upper_std_scale` and `--branch_leg_std_scale` control directed exploration. With `--exploration_policy balanced`, each case's branches round-robin `base`/`upper`/`leg`/`both`; four branches give every intervention equal weight without adaptive selection. With `--exploration_policy ucb`, each case independently covers those interventions before UCB allocation; `--exploration_ucb_coef` controls the uncertainty bonus and `--exploration_decay` discounts stale branch outcomes as the policy changes. Every branch stores its own behavior scale/std, and both behavior and new-policy Gaussian log-probabilities use that same scale during PPO, so mixed-arm minibatches do not create a spurious initial KL. Independent baseline/review/post-train/held-out evaluation always uses unscaled current std. Use `--freeze_log_std` for controlled before/after comparisons; full-rally resume restores the actor learning rates.
- The v4 failure library implements spaced repetition: new cases require an independent baseline, due cases are reviewed before PPO selection, and post-update cases receive fresh independent tests. A pass moves active cases to review; strong due-review passes grow intervals (default `1→2→4…`, capped at 32), borderline passes retain the interval, and review failures immediately return to active learning with a lapse. `capacity=0` retains all cases; a bounded pool rejects new admissions instead of evicting old cases. Deterministic source court/iteration held-out splits are audited but never trained or rescheduled. See `doc/counterfactual_spaced_repetition.md` and the summary's `review_events`/`iteration_history`.
- A non-fall branch succeeds only on a clean legal learner hit without a new own failure. A fall case requires the configured consecutive stable steps. Reaching the time boundary is not recovery. Post-contact actions cannot change an outgoing shot: their terminal result is assigned back to contact and those actions are excluded from GAE/PPO/KL/auxiliary losses, while physics continues long enough to adjudicate the ball. Other variable-length padding is masked as well.
- Use specialist recovery metrics together with complete-rally own-error/stability and self/history/V2/V1 evaluation. A low recovery rate is not evidence of improvement, and a high recovery rate alone is not acceptance evidence.
- `scripts/be2e_v3/smoke_failure_rewind.py` checks real PhysX exact replay and a diverging branch. Small V2-scene smokes on the 8 GB workstation also need reduced `env.sim.physx.*` Hydra reservations; the specialist sets small-scene reservations itself. Large-scale capture throughput and long-term training benefit remain empirical checks, not unit-test guarantees.

### Assets and action contracts

- `assets/robots/booster.py` loads `robots/T1/T1_23dof.urdf` from the full checkout and caches USD under `tmp/usd/`; use an editable full-tree install. `merge_fixed_joints=False` preserves `racket_link` and `racket_sweet_spot` for sensors and observations.
- Original manager-based actions use `T1_ACTION_SCALE = 0.5 * effort_limit / stiffness`. V2 has a separate per-joint `V2ActionContract`; do not substitute one scaling/clipping contract for the other.
- `BoosterDelayedPDActuator` uses 10–40 physics-step delays at 1 ms (10–40 ms), 4 Hz/damping-ratio 1.5 motor models and torque-speed limits. Fast delay buffers avoid per-substep CPU synchronization.
- Shuttle gravity is applied explicitly with quadratic drag (`disable_gravity=True`). The physical net blocks robots but filters the shuttle; net faults are judged analytically at the x=0 crossing. Keep this consistent with official `eval-play`.

`AppLauncher` must be constructed before simulator/task/RSL-RL imports in executable scripts. Preserve the existing sibling `sys.path` setup and E402 import pragmas. Route original RSL-RL runner/checkpoint compatibility through `scripts/rsl_rl/common.py` (`rsl-rl-lib>=3.0.1`).

## Documentation map

- `README.md`: installation and original-PPO smoke/training commands.
- `doc/counterfactual_spaced_repetition.md`: v4 failure-library state machine, independent evaluation phases, retention/split rules, and real smoke evidence.
- `doc/be2e_pipeline.md`: detailed V1 architecture and automated pipeline.
- `doc/blog/project_ai_archive/blog_material.md` §§7–8: V2/V3 retrospective and evaluation-result distinctions.
- `doc/goal.md`, `doc/progress.md`, `doc/skill_pipeline.md` and `TODO.md`: the paused November skill lineage; their `scripts/skill/*` and `tasks/direct/t1_skill` references are historical and those entry points no longer exist.
- `../eval-play/README.md`: authoritative submission and official-match contract. A submission is `player_cfg.py` plus a `torch.jit.load()`-compatible model; V2/V3 exports use 115D observations and 23D actions rather than the evaluator's default 120D example.
