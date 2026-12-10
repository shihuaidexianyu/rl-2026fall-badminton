#!/usr/bin/env python3
"""Matched simulator-free OOD diagnostics for V9 donor BC and student-state DAgger pools."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore
from badmintonlab_game.be2e_v3.failure_rewind import warmup_gru_hidden_batch
from badmintonlab_game.be2e_v3.ood_diagnostics import (
    donor_action_disagreement,
    feature_ood_stats,
    hidden_initialization_sensitivity,
)
from badmintonlab_game.be2e_v3.teacher_trajectory import TeacherTrajectoryPool, sha256_file


def _prepare_output(path: str) -> Path:
    output = Path(path).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _role_summary(records, mean, inv_std, actor, cases, device) -> tuple[dict, list[dict]]:
    if not records:
        return {"records": 0, "cases": 0}, []
    donor_features = torch.cat([record.donor.features for record in records], dim=0)
    student_features = torch.cat([record.student.features for record in records], dim=0)
    donor_mask = torch.cat([record.donor.alive_mask for record in records], dim=0)
    student_mask = torch.cat([record.student.alive_mask for record in records], dim=0)
    per_case = []
    hidden_rms = []
    hidden_max = []
    for pair in records:
        student = pair.student
        features = student.features.to(device=device).unsqueeze(1)
        resets = student.resets.to(device=device).unsqueeze(1)
        h_warm = warmup_gru_hidden_batch(actor, [cases[student.case_id]], device)
        h_zero = torch.zeros_like(h_warm)
        sensitivity = hidden_initialization_sensitivity(
            actor,
            features,
            resets,
            h_warm,
            h_zero,
            mask=student.alive_mask.to(device=device).unsqueeze(1),
        )
        hidden_rms.append(sensitivity["action_rms"])
        hidden_max.append(sensitivity["action_max"])
        per_case.append(
            {
                "case_id": student.case_id,
                "role": student.role,
                "donor": student.donor,
                "donor_sha256": student.donor_sha256,
                "student_sequence_recovered": student.outcome.get("student_sequence_recovered"),
                "donor_feature_ood": feature_ood_stats(pair.donor.features, mean, inv_std, mask=pair.donor.alive_mask),
                "student_feature_ood": feature_ood_stats(student.features, mean, inv_std, mask=student.alive_mask),
                "warmup_vs_zero_hidden": sensitivity,
            }
        )

    disagreement_by_case = []
    grouped = defaultdict(list)
    for pair in records:
        grouped[pair.student.case_id].append(pair.student)
    for case_id, student_records in sorted(grouped.items()):
        if len(student_records) < 2:
            continue
        lengths = {int(record.actions.shape[0]) for record in student_records}
        if len(lengths) != 1:
            raise ValueError(f"Matched student sequences differ in length for {case_id}")
        actions = {record.donor: record.actions for record in student_records}
        if len(actions) != len(student_records):
            raise ValueError(f"Duplicate donor labels for {case_id}")
        stats = donor_action_disagreement(actions, mask=student_records[0].alive_mask)
        disagreement_by_case.append({"case_id": case_id, **stats})
    disagreement_mean = (
        sum(row["rms_mean"] for row in disagreement_by_case) / len(disagreement_by_case)
        if disagreement_by_case
        else 0.0
    )
    summary = {
        "records": len(records),
        "cases": len(grouped),
        "donor_feature_ood": feature_ood_stats(donor_features, mean, inv_std, mask=donor_mask),
        "student_feature_ood": feature_ood_stats(student_features, mean, inv_std, mask=student_mask),
        "warmup_vs_zero_hidden": {
            "action_rms_mean": sum(hidden_rms) / len(hidden_rms),
            "action_rms_max": max(hidden_rms),
            "action_max": max(hidden_max),
            "interpretation": "Same student features/resets; only recurrent initialization differs.",
        },
        "donor_disagreement": {
            "compared_cases": len(disagreement_by_case),
            "rms_mean_of_case_means": disagreement_mean,
            "rms_max": max((row["rms_max"] for row in disagreement_by_case), default=0.0),
            "per_case": disagreement_by_case,
            "interpretation": "Disagreement is not automatically an error; multiple valid shots may exist.",
        },
    }
    return summary, per_case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--donor_pool", required=True)
    parser.add_argument("--dagger_pool", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    output = _prepare_output(args.output_dir)
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    donor_path = Path(args.donor_pool).expanduser().resolve()
    dagger_path = Path(args.dagger_pool).expanduser().resolve()
    donor_pool = TeacherTrajectoryPool.load(donor_path)
    dagger_pool = TeacherTrajectoryPool.load(dagger_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    for pool in (donor_pool, dagger_pool):
        if pool.manifest.get("source_checkpoint_sha256") != checkpoint_sha:
            raise ValueError("OOD pools and recurrent reference must share the V8-best source checkpoint")
        if set(pool.cases) != set(donor_pool.cases):
            raise ValueError("Donor and DAgger pools must contain the same registered source cases")

    donor_by_key = {
        (record.case_id, record.donor, record.role, record.donor_sha256): record for record in donor_pool.records
    }
    matched = []
    for student in dagger_pool.records:
        key = (student.case_id, student.donor, student.role, student.donor_sha256)
        if key not in donor_by_key:
            raise ValueError(f"Missing matched donor-state record: {key}")
        if student.state_source != "student_rollout" or student.supervision_mode != "dagger":
            raise ValueError("DAgger pool contains a non-student-state record")
        donor = donor_by_key[key]
        if student.alive_mask is None or donor.alive_mask is None:
            raise ValueError("Matched OOD analysis requires explicit alive masks")
        matched.append(type("MatchedPair", (), {"donor": donor, "student": student})())
    if len(matched) != len(donor_pool.records):
        raise ValueError("Donor and DAgger pools must have the same admitted record count")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor = V3EndToEndGRUCore(hidden_dim=int(checkpoint.get("hidden_dim", 256)))
    actor.load_state_dict(checkpoint["student_state_dict"], strict=True)
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    mean = actor.obs_norm.mean.detach().cpu()
    inv_std = actor.obs_norm.inv_std().detach().cpu()
    by_role = {}
    per_case = []
    for role in ("repair", "retention"):
        role_records = [pair for pair in matched if pair.student.role == role]
        by_role[role], rows = _role_summary(role_records, mean, inv_std, actor, dagger_pool.cases, torch.device("cpu"))
        per_case.extend(rows)
    with (output / "per_case.jsonl").open("x", encoding="utf-8") as handle:
        for row in sorted(per_case, key=lambda item: (item["case_id"], item["donor"])):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "donor_pool": str(donor_path),
        "donor_pool_sha256": sha256_file(donor_path),
        "dagger_pool": str(dagger_path),
        "dagger_pool_sha256": sha256_file(dagger_path),
        "matched_records": len(matched),
        "by_role": by_role,
        "limitations": [
            "Feature z-scores are diagnostics, not a calibrated OOD classifier.",
            "Short prefix warmup is an approximation; original donor recurrent/V2 state is unavailable.",
            "Student DAgger sequences are actual V8-best visits; donor sequences are separate successful rollouts.",
            "No causal improvement is inferred from these statistics alone.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"matched_records": len(matched), "by_role": by_role}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
