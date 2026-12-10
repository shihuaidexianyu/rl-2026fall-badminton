#!/usr/bin/env python3
"""Simulator-free V9-a smoke: real donor pool, masked BC, retention and frozen-anchor checks."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore
from badmintonlab_game.be2e_v3.teacher_trajectory import (
    TeacherTrajectoryPool,
    deployment_actor_parameters,
    run_teacher_supervision_step,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--teacher_pool", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--anchor_coef", "--kl_coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=153)
    parser.add_argument("--save_model", action="store_true", help="Save the overfit checkpoint for a subsequent real replay check.")
    args = parser.parse_args()
    if args.updates < 1 or args.batch_size < 1 or args.lr <= 0.0 or args.anchor_coef < 0.0:
        parser.error("updates/batch_size must be positive, lr > 0 and anchor_coef >= 0")

    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    pool_path = Path(args.teacher_pool).expanduser().resolve()
    checkpoint_sha = sha256_file(checkpoint)
    pool = TeacherTrajectoryPool.load(pool_path)
    expected = str(pool.manifest.get("source_checkpoint_sha256", ""))
    if checkpoint_sha != expected:
        raise ValueError(f"Teacher/source mismatch: expected {expected}, got {checkpoint_sha}")

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    student = V3EndToEndGRUCore(hidden_dim=int(ckpt.get("hidden_dim", 256)))
    student.load_state_dict(ckpt["student_state_dict"], strict=True)
    student.train()
    ref_actor = copy.deepcopy(student).eval()
    for parameter in ref_actor.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(deployment_actor_parameters(student), lr=args.lr)
    initial = {name: parameter.detach().clone() for name, parameter in student.named_parameters()}
    ref_initial = {name: parameter.detach().clone() for name, parameter in ref_actor.named_parameters()}

    history = []
    for update in range(args.updates):
        metrics = run_teacher_supervision_step(
            pool=pool,
            student=student,
            ref_actor=ref_actor,
            optimizer=optimizer,
            device=torch.device("cpu"),
            batch_size=args.batch_size,
            seed=args.seed + update,
            anchor_coef=args.anchor_coef,
        )
        if metrics["updates"] != 1:
            raise RuntimeError(f"Teacher update {update} did not run: {metrics}")
        history.append(metrics)

    changed = [name for name, parameter in student.named_parameters() if not torch.equal(parameter, initial[name])]
    forbidden = [name for name in changed if name == "log_std" or name.startswith("aux_head.")]
    if forbidden:
        raise AssertionError(f"Teacher-only smoke changed forbidden parameters: {forbidden}")
    if not changed:
        raise AssertionError("Teacher-only smoke produced no actor parameter change")
    if not all(torch.equal(parameter, ref_initial[name]) for name, parameter in ref_actor.named_parameters()):
        raise AssertionError("Frozen reference actor changed")
    delta_l2 = torch.sqrt(
        sum(
            (parameter.detach() - initial[name]).square().sum()
            for name, parameter in student.named_parameters()
            if name != "log_std" and not name.startswith("aux_head.")
        )
    )
    reference_l2 = torch.sqrt(
        sum(initial[name].square().sum() for name in initial if name != "log_std" and not name.startswith("aux_head."))
    )
    model_path = output / "model_final.pt"
    if args.save_model:
        saved = dict(ckpt)
        saved.update(
            {
                "training_stage": "v9_teacher_overfit",
                "student_state_dict": student.state_dict(),
                "ref_actor_state_dict": ref_actor.state_dict(),
                "teacher_objective": "retention_active_mse",
                "teacher_opt_state_dict": optimizer.state_dict(),
                "teacher_source_checkpoint_sha256": checkpoint_sha,
                "metrics": history[-1],
            }
        )
        torch.save(saved, model_path)
    summary = {
        "passed": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "teacher_pool": str(pool_path),
        "teacher_pool_sha256": sha256_file(pool_path),
        "pool_summary": pool.summary(),
        "config": {
            "batch_size": args.batch_size,
            "updates": args.updates,
            "lr": args.lr,
            "anchor_coef": args.anchor_coef,
            "seed": args.seed,
        },
        "updates": history,
        "changed_actor_tensors": changed,
        "actor_delta_l2": float(delta_l2.item()),
        "actor_relative_l2": float((delta_l2 / reference_l2.clamp_min(1e-12)).item()),
        "aux_and_log_std_unchanged": True,
        "reference_unchanged": True,
        "model_saved": bool(args.save_model),
        "model_path": str(model_path) if args.save_model else None,
        "note": "Optimizer/overfit result only; real replay is still required before any recovery or release claim.",
    }
    (output / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
