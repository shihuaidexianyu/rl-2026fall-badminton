# V2-Pro Strictly-Acyclic Hierarchical Badminton Policy

Clean, modular training pipeline for humanoid badminton on Booster T1 (Isaac Lab 5.1 / PhysX, 50 Hz control, 1 ms hitting physics).

## Architecture Overview (Strictly Acyclic DAG)

```
Raw 115-D Obs -> 180-deg Side Canonicalization
  -> L0-Front (Objective RK4 Physics: landing, OOB/net let-go, reachability envelope; zero Brain dependence)
  -> L2 Brain (5 Hz MLP with explicit 4-frame 0.80 s history -> target_xy, arc, home_xy)
  -> L0-Back  (Continuous 0.35-2.00 m Optimal Intercept + 0.35 s Latch + 5-Frame Local Trajectory Strip)
  -> L1 Body  (Dual-Stream 1D-Conv 2B-Pro Upper + Widened +-0.90m/+-95deg 4D Offset -> Timeless 2A-Pro Legs)
  -> Official 23-D Action (Single-File TorchScript .pt, ~3.3 ms/step @ N=1, 0.0000 180-deg symmetry error)
```

## Module Layout

- `source/badmintonlab_game/badmintonlab_game/be2e_v2pro/`
  - `continuous_intercept.py`: Single-pass RK4 ballistics, objective L0-Front, continuous `0.35-2.00 m` L0-Back router, `0.35 s` final-phase latch, 5-frame SE(2)-invariant trajectory strip (`35-D`), height-linked lunge pelvis target (`0.54-0.70 m`).
  - `networks.py`: 1D-Conv dual-stream `V2ProStage2BActor` / `V2ProStage2BFlatActor`, `V2ProBrainMLP`, and single-file TorchScript `V2ProFullPolicyExport`.
  - `rewards_2a_pro.py`: Physics-limit uncapped sprint rewards (`speed_caps=5.5 m/s`, anti-stall launch, `+45%` lateral boost) + Unified Head-1 Dual Static+Dynamic Homeostasis Attractor (movement-gated counter-lean, braking pitch-whip suppression, context-gated Foot Capture-Point safety belt).
  - `rewards_2b_pro.py`: Active post-hit center recovery progress, height-stratified low-rescue & high-smash bonuses, 10% OOB/net let-go braking discipline, and context-gated Head-1 safety belt.
  - `stage2a_pro_env.py`: Stage 1 (`2A-Pro`) lower-body chassis environment with athletic side-shuffle backward yaw, pure-lateral drills, and emergency-stop retargets.
  - `stage2b_pro_env.py`: Stage 2 (`2B-Pro`) and Stage 3 (`2C-Pro`) strictly-1 ms hitting & whole-body synergy environment.
- `scripts/be2e_v2pro/`
  - `train_2a_pro.py`: Stage 1A (5 ms pretrain) & Stage 1B (exact 1 ms polish) trainer with built-in 1,024-env stress battery.
  - `train_2b_pro.py`: Stage 2 (`2B-Pro`) & Stage 3 (`2C-Pro` dual-residual) trainer.
  - `test_v2pro_prototype.py`: Standalone verification suite (4,096-shot continuous vs 4-height comparison, TorchScript export, 180-deg symmetry, latch stability, latency).

## Training Pipeline (L1)

### 1. Stage 1A — Lower-Body Chassis Pretrain (5 ms, 32,768 envs)
```bash
python -u scripts/be2e_v2pro/train_2a_pro.py \
  --mode fast --num_envs 32768 --max_iterations 1500 --seed 20261209 \
  --log_dir logs/v2pro/s1a_2a_pro_5ms
```

### 2. Stage 1B — Exact 1 ms Lower-Body Polish (1 ms, 16,384 envs)
```bash
python -u scripts/be2e_v2pro/train_2a_pro.py \
  --mode exact --num_envs 16384 --max_iterations 600 --std_profile polish --seed 20261210 \
  --init_checkpoint logs/v2pro/s1a_2a_pro_5ms/model_1499.pt \
  --log_dir logs/v2pro/s1b_2a_pro_1ms
```

### 3. Stage 2 — Continuous-Trajectory Striking (`2B-Pro`, 1 ms, 16,384 envs)
```bash
python -u scripts/be2e_v2pro/train_2b_pro.py \
  --stage2a_checkpoint logs/v2pro/s1b_2a_pro_1ms/model_599.pt \
  --num_envs 16384 --max_iterations 2000 --seed 20261211 \
  --log_dir logs/v2pro/s2_2b_pro_1ms
```

### 4. Stage 3 — Whole-Body Joint Synergy (`2C-Pro`, 1 ms, 16,384 envs)
```bash
python -u scripts/be2e_v2pro/train_2b_pro.py \
  --stage2a_checkpoint logs/v2pro/s1b_2a_pro_1ms/model_599.pt \
  --stage2b_base_checkpoint logs/v2pro/s2_2b_pro_1ms/model_1999.pt \
  --upper_residual_scale 0.25 --offset_residual_scale 0.25 --leg_residual_scale 0.25 \
  --num_envs 16384 --max_iterations 800 --seed 20261212 \
  --log_dir logs/v2pro/s3_2c_pro_1ms
```

## Verification
```bash
python scripts/be2e_v2pro/test_v2pro_prototype.py
```
