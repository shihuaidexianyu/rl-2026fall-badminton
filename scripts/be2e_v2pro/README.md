# V2-Pro Dual-Model Training, Distillation, Export & Evaluation Scripts

Only the scripts directly required to train, distill, export, and evaluate our two final V2-Pro deliverables (`v2pro_ranking` and `v2pro_coop_selfplay`) live here:

- `train_2a_pro.py`: Stage 1 (`2A-Pro`) 12-DoF lower-body locomotion chassis trainer (native `1 ms × 20` physics).
- `train_2b_pro.py`: Stage 2 (`2B-Pro`) dual-stream 1D-Conv upper-body striking + 4D lower-offset synergy trainer.
- `train_l2_pro.py`: Stage 4A Ranking 5 Hz `HL76-LNMLP` tactical brain trainer (PFSP league + upgraded 5-mode Adaptive Memory Coach).
- `distill_coop_brain.py`: Stage 4B 8-Point Cooperative Self-Play `HL76-LNMLP` pure-neural brain BC distillation (~5 s).
- `export_v2pro.py`: Exports any Stage 2A + 2B + L2 brain into a self-contained single-file TorchScript `policy.pt` + official `player_cfg.py`.
- `player_cfg_v2pro.py`: Official `eval-play` compatible player configuration template.
- `eval_coop_selfplay_8pt.py`: Native `1 ms × 20` 8-point self-play rubric evaluator.

See the root [README.md](../../README.md) for the exact end-to-end reproduction commands.
