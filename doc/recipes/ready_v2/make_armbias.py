"""Shift model_3200's right-arm output bias so the mean arm target moves from its side pose to the racket-ready pose.

shift (action units) = (ready_q - mean_q) / train_action_scale, with mean_q from arm_bias_probe.py on model_3200
(S1b scene, overshoot 1.5, non-fallen samples after 0.5 s). The last actor layer is ``actor.9`` in the Nov 20
checkpoint's state dict.
"""

import json
import sys

import torch

SRC = "logs/rsl_rl/t1_be2e/2026-11-20_23-51-05_s1_polish/model_3200.pt"
PROBE = "tmp/diag/armbias/probeobs_model_3200.json"
OUT = sys.argv[1] if len(sys.argv) > 1 else "tmp/diag/armbias/model_3200_armbias.pt"
TRAIN_SCALE = 0.5

probe = json.load(open(PROBE))
ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
bias = ckpt["model_state_dict"]["actor.9.bias"]
shift = {}
for name, idx, q, ready in zip(probe["arm_names"], probe["arm_action_index"], probe["mean_q"], probe["ready_q"]):
    delta = (ready - q) / TRAIN_SCALE
    bias[idx] += delta
    shift[name] = round(delta, 3)
# The archived checkpoint names probe_model_3200.json, an earlier run of the same probe with identical mean_q.
ckpt["arm_bias_shift"] = {"source": SRC, "shift_action_units": shift, "probe": "tmp/diag/armbias/probe_model_3200.json"}
torch.save(ckpt, OUT)
print(json.dumps(shift))
