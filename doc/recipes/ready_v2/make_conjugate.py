"""Fold the lifted-arm observation offset into the first actor layer of the arm-shifted checkpoint, so the network
sees (in the mean) the inputs of the original hanging-arm policy while the arm is physically lifted."""

import json

import torch
from badmintonlab_game.be2e.obs_layout import ACTOR_SLICES

A = json.load(open("tmp/diag/armbias/probeobs_model_3200.json"))
B = json.load(open("tmp/diag/armbias/probeobs_armbias.json"))
dobs = torch.tensor(B["mean_obs"]) - torch.tensor(A["mean_obs"])
arm = A["arm_action_index"]
joint_cols = []
for f in ("q_rel", "last_a_sent", "hist1_q_rel", "hist1_a_sent", "hist2_q_rel", "hist2_a_sent"):
    sl = ACTOR_SLICES[f]
    joint_cols += [sl.start + j for j in arm]
racket_cols = list(range(ACTOR_SLICES["racket_pos_h"].start, ACTOR_SLICES["racket_pos_h"].stop)) + list(
    range(ACTOR_SLICES["racket_normal_h"].start, ACTOR_SLICES["racket_normal_h"].stop)
)
print("joint dobs", [round(float(dobs[c]), 3) for c in joint_cols])
print("racket dobs", [round(float(dobs[c]), 3) for c in racket_cols])
print(
    "A racket obs",
    [round(A["mean_obs"][c], 3) for c in racket_cols],
    "B",
    [round(B["mean_obs"][c], 3) for c in racket_cols],
)
for tag, cols in (("joints", joint_cols), ("joints_racket", joint_cols + racket_cols)):
    p = torch.load("tmp/diag/armbias/model_3200_armbias.pt", map_location="cpu", weights_only=False)
    sd = p["model_state_dict"]
    W0 = sd["actor.0.weight"]
    idx = torch.tensor(cols)
    sd["actor.0.bias"] -= W0[:, idx] @ dobs[idx].to(W0.dtype)
    p["arm_conjugate"] = {"folded_cols": cols, "dobs": [float(dobs[c]) for c in cols]}
    torch.save(p, f"tmp/diag/armbias/model_3200_armconj_{tag}.pt")
