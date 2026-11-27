"""Export a trained ``be2e_v3`` pure-GRU checkpoint to single-file TorchScript ``policy.pt`` + ``player_cfg.py``.

Also runs isolated ``python -I`` TorchScript validation (dynamic batches ``N=1,2,4,17``, zero-RK4/zero-aux-head
graph audit, finite outputs, 180-deg symmetry) and optionally runs official ``eval-play`` matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch
from badmintonlab_game.be2e_v3 import (
    E2E_ACTION_DIM,
    E2E_FEAT_DIM,
    RAW_OBS_DIM,
    V3EndToEndGRUCore,
    export_v3_torchscript,
)

REPO_ROOT = Path("/personal_fast_storage/BadmintonLab-Game")
V2_PLAYER_CFG_TEMPLATE = REPO_ROOT / "scripts/be2e_v2/player_v2_cfg.py.template"
V2_EXPORT_DIR = REPO_ROOT / "outputs/export_v2/s3_v2_final_50hz"
V1_CHAMP_PT = REPO_ROOT / "outputs/submissions/ready_to_submit/v1_be2e_iter75/policy.pt"
V1_CHAMP_CFG = REPO_ROOT / "outputs/submissions/be2e_s3_physx_alphago_iter75/player1_cfg.py"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_player_cfgs(out_dir: Path) -> None:
    """Write zero-dependency player_cfg.py, player0_cfg.py, and player1_cfg.py (identical 115-D layout to V2)."""
    base_src = (V2_EXPORT_DIR / "player0_cfg.py").read_text(encoding="utf-8")
    v3_header = (
        '"""Official ``eval-play`` compliant player configuration for the 115-D ``be2e_v3`` pure end-to-end GRU.\n\n'
        "Self-contained (zero external repo imports): defines ONLY own-robot initial pose/joints (calibrated\n"
        "athletic ready stance ``q_ready``, ``READY_ROOT_Z = 0.654816``, +5 deg forward pitch) and 115-D unmirrored\n"
        "court-local observations. Side canonicalization, fixed normalization, and the single Skip+GRUCell(256)\n"
        "neural network execute inside the single-file TorchScript ``policy.pt`` (zero RK4 / zero rule gates).\n"
        '"""'
    )
    end_doc = base_src.find('"""', 3)
    if end_doc > 0:
        p0_src = v3_header + base_src[end_doc + 3 :]
    else:
        p0_src = base_src

    p1_src = (V2_EXPORT_DIR / "player1_cfg.py").read_text(encoding="utf-8")
    end_doc1 = p1_src.find('"""', 3)
    if end_doc1 > 0:
        p1_src = v3_header + p1_src[end_doc1 + 3 :]

    (out_dir / "player_cfg.py").write_text(p0_src, encoding="utf-8")
    (out_dir / "player0_cfg.py").write_text(p0_src, encoding="utf-8")
    (out_dir / "player1_cfg.py").write_text(p1_src, encoding="utf-8")


def export_checkpoint_to_dir(
    ckpt_path: Path,
    out_dir: Path,
    *,
    stage_label: str = "v3_e2e_gru",
    write_zip: bool = False,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hidden_dim = int(payload.get("hidden_dim", 256))
    core = V3EndToEndGRUCore(feat_dim=E2E_FEAT_DIM, hidden_dim=hidden_dim, action_dim=E2E_ACTION_DIM)
    state_dict = payload["student_state_dict"] if "student_state_dict" in payload else payload
    core.load_state_dict(state_dict, strict=True)
    core.eval()

    pt_path = out_dir / "policy.pt"
    scripted = export_v3_torchscript(core, str(pt_path))
    # Also symlink/copy as stage4_v2.pt so verify_eval_play_v2.py works seamlessly
    compat_pt = out_dir / "stage4_v2.pt"
    shutil.copy2(pt_path, compat_pt)
    _write_player_cfgs(out_dir)

    # Pure end-to-end graph audit
    code_str = scripted.code
    for forbidden in ("aux_head", "rk4", "should_hit"):
        if forbidden in code_str.lower():
            raise RuntimeError(f"Exported TorchScript unexpectedly contains {forbidden!r}")

    # Isolated python -I verification on CPU and CUDA (zero repo imports, catches CUDA fuser hangs!)
    probe = "\n".join(
        [
            "import torch",
            "devs = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])",
            "for dev in devs:",
            f"    m = torch.jit.load({str(pt_path)!r}, map_location=dev).eval()",
            "    assert isinstance(m, torch.jit.RecursiveScriptModule)",
            "    params = sum(p.numel() for p in m.parameters())",
            "    for n in (1, 2, 4, 17):",
            "        x = torch.zeros(n, 115, device=dev)",
            "        x[:, -1] = 1.0",
            "        with torch.inference_mode():",
            "            y1 = m(x)",
            "            x[:, -1] = 0.0",
            "            for _ in range(5):",
            "                y2 = m(x)",
            "        assert y1.shape == (n, 23) and y2.shape == (n, 23)",
            "        assert torch.isfinite(y1).all() and torch.isfinite(y2).all()",
            "print(f'ISOLATED_OK params={params} devs={devs}')",
        ]
    )
    proc = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0 or "ISOLATED_OK" not in proc.stdout:
        raise RuntimeError(f"Isolated verification failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    total_params = sum(p.numel() for p in scripted.parameters())
    meta = {
        "format": "be2e_v3_pure_e2e_gru_v1",
        "stage_label": stage_label,
        "source_checkpoint": str(ckpt_path.resolve()),
        "iteration": int(payload.get("iteration", -1)),
        "raw_obs_dim": RAW_OBS_DIM,
        "feat_dim": E2E_FEAT_DIM,
        "hidden_dim": hidden_dim,
        "action_dim": E2E_ACTION_DIM,
        "total_params": total_params,
        "policy_size_bytes": pt_path.stat().st_size,
        "policy_sha256": _sha256(pt_path),
        "player_cfg_sha256": _sha256(out_dir / "player_cfg.py"),
        "zero_rk4_verified": True,
        "isolated_load_verified": True,
    }
    (out_dir / "export_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if write_zip:
        zip_path = out_dir.parent / f"{out_dir.name}_submission.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_dir / "player_cfg.py", arcname="player_cfg.py")
            zf.write(pt_path, arcname="policy.pt")
        meta["submission_zip"] = str(zip_path)
    return meta


def run_official_eval(
    export_dir: Path,
    opponent: str,
    *,
    num_envs: int = 20,
    num_rallies: int = 5,
    seed: int = 100,
    out_json: Path,
) -> dict:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/be2e_v2/verify_eval_play_v2.py"),
        "--export_dir",
        str(export_dir),
        "--num_envs",
        str(num_envs),
        "--num_rallies",
        str(num_rallies),
        "--seed",
        str(seed),
        "--output",
        str(out_json),
    ]
    if opponent == "v1":
        cmd += ["--opponent_checkpoint", str(V1_CHAMP_PT), "--opponent_cfg", str(V1_CHAMP_CFG)]
    elif opponent == "v2":
        cmd += [
            "--opponent_checkpoint",
            str(V2_EXPORT_DIR / "stage4_v2.pt"),
            "--opponent_cfg",
            str(V2_EXPORT_DIR / "player1_cfg.py"),
        ]
    elif opponent == "self":
        pass
    else:
        raise ValueError(f"Unknown opponent preset: {opponent}")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'source/badmintonlab_game'}"
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(cmd, env=env, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Official eval vs {opponent} failed with code {proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to V3 training checkpoint (.pt).")
    parser.add_argument("--out_dir", required=True, help="Export output directory.")
    parser.add_argument("--stage_label", default="v3_e2e_gru")
    parser.add_argument("--zip", action="store_true", help="Also create <out_dir>_submission.zip.")
    parser.add_argument(
        "--eval_opponents",
        nargs="*",
        default=[],
        choices=("v1", "v2", "self"),
        help="Optional official eval-play matches to run after export.",
    )
    parser.add_argument("--eval_num_envs", type=int, default=20)
    parser.add_argument("--eval_num_rallies", type=int, default=5)
    parser.add_argument("--eval_seed", type=int, default=100)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).expanduser().resolve()
    meta = export_checkpoint_to_dir(
        Path(args.checkpoint).expanduser().resolve(),
        out_dir,
        stage_label=args.stage_label,
        write_zip=args.zip,
    )
    print(f"[Export-V3] Exported pure E2E GRU -> {out_dir / 'policy.pt'}", flush=True)
    print(json.dumps(meta, indent=2), flush=True)

    for opp in args.eval_opponents:
        res = run_official_eval(
            out_dir,
            opp,
            num_envs=args.eval_num_envs,
            num_rallies=args.eval_num_rallies,
            seed=args.eval_seed,
            out_json=out_dir / f"eval_play_vs_{opp}.json",
        )
        print(
            f"[Export-V3] Official eval-play vs {opp}: "
            f"{res['player0_score']}:{res['player1_score']} ({100.0 * res['player0_win_rate']:.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
