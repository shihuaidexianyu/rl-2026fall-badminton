"""Verify exported ``be2e_v2`` TorchScript ``.pt`` + ``player_cfg.py`` in an isolated copy of official ``eval-play``.

Never modifies ``/personal_fast_storage/badminton/eval-play``: copies it into a temporary staging directory,
installs only the submitted ``player0_cfg.py`` (and ``player1_cfg.py`` when opponent is also a ``be2e_v2`` export),
runs the unmodified official ``scripts/rsl_rl/play.py`` (and optionally ``scripts/rsl_rl/render.py``), and writes
a structured JSON summary.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

OFFICIAL_EVAL_PLAY = Path("/personal_fast_storage/badminton/eval-play")
_CFG_SUBDIR = Path("source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game")


def _stage_eval_play(
    stage_dir: Path,
    p0_cfg: Path,
    p1_cfg: Path | None,
) -> Path:
    shutil.copytree(
        OFFICIAL_EVAL_PLAY,
        stage_dir,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "outputs", "tmp"),
    )
    cfg_dir = stage_dir / _CFG_SUBDIR
    shutil.copy2(p0_cfg, cfg_dir / "player0_cfg.py")
    if p1_cfg is not None:
        shutil.copy2(p1_cfg, cfg_dir / "player1_cfg.py")
    return stage_dir


def _parse_play_output(stdout: str) -> dict:
    # play.py prints [RESULT] Court i once on completion and again in score.summary(); deduplicate by court id.
    raw_results = re.findall(r"\[RESULT\] Court (\d+): ([^()]+) \((\d+):(\d+)\)", stdout)
    by_court: dict[int, tuple[str, int, int]] = {}
    for c, res, s0, s1 in raw_results:
        by_court[int(c)] = (res.strip(), int(s0), int(s1))
    ordered = sorted(by_court.items())
    score_lines = re.findall(r"\[SCORE\] Court (\d+), rally (\d+)/(\d+): player_(\d+) wins", stdout)
    p0_total = sum(v[1] for _, v in ordered)
    p1_total = sum(v[2] for _, v in ordered)
    total = p0_total + p1_total
    return {
        "courts_completed": len(ordered),
        "rallies_logged": len(score_lines),
        "player0_score": p0_total,
        "player1_score": p1_total,
        "total_rallies": total,
        "player0_win_rate": (float(p0_total) / float(total)) if total > 0 else 0.0,
        "per_court": [{"court": c, "result": v[0], "p0": v[1], "p1": v[2]} for c, v in ordered],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export_dir", required=True, help="Directory created by scripts/be2e_v2/export_v2.py.")
    parser.add_argument(
        "--opponent_checkpoint",
        default=None,
        help="Optional opponent TorchScript .pt (defaults to self-vs-self using stage4_v2.pt).",
    )
    parser.add_argument(
        "--opponent_cfg",
        default=None,
        help="Optional opponent player1_cfg.py; omit when using official model_test.pt (keeps official player1_cfg.py).",
    )
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--num_rallies", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout_s", type=int, default=600, help="Safety timeout for official play.py (seconds).")
    parser.add_argument("--output", required=True, help="JSON summary output path.")
    parser.add_argument("--render_output", default=None, help="Optional MP4 path to render via official render.py.")
    parser.add_argument("--video_length", type=int, default=1200)
    args = parser.parse_args()

    export_dir = Path(args.export_dir).expanduser().resolve()
    p0_ckpt = export_dir / "stage4_v2.pt"
    p0_cfg = export_dir / "player0_cfg.py"
    if not p0_ckpt.is_file() or not p0_cfg.is_file():
        raise FileNotFoundError(f"Missing stage4_v2.pt or player0_cfg.py in {export_dir}")

    if args.opponent_checkpoint is None:
        p1_ckpt = p0_ckpt
        p1_cfg: Path | None = export_dir / "player1_cfg.py"
    else:
        p1_ckpt = Path(args.opponent_checkpoint).expanduser().resolve()
        p1_cfg = Path(args.opponent_cfg).expanduser().resolve() if args.opponent_cfg else None

    with tempfile.TemporaryDirectory(prefix="eval_play_v2_") as tmp_root:
        stage = _stage_eval_play(Path(tmp_root) / "eval-play", p0_cfg, p1_cfg)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(stage / "source/badmintonlab_game")
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            "python",
            str(stage / "scripts/rsl_rl/play.py"),
            "--player0_checkpoint",
            str(p0_ckpt),
            "--player1_checkpoint",
            str(p1_ckpt),
            "--num_envs",
            str(args.num_envs),
            "--num_rallies",
            str(args.num_rallies),
            "--seed",
            str(args.seed),
            "--headless",
        ]
        print(f"[Verify-EvalPlay] Running: {' '.join(cmd)} (timeout={args.timeout_s}s)", flush=True)
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(stage),
                env=env,
                text=True,
                capture_output=True,
                check=False,
                timeout=args.timeout_s if args.timeout_s > 0 else None,
            )
            stdout_text = proc.stdout
            if proc.returncode != 0:
                print(proc.stdout[-4000:], flush=True)
                print(proc.stderr[-4000:], flush=True)
                raise RuntimeError(f"Official eval-play failed with exit code {proc.returncode}")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            print(f"[Verify-EvalPlay] WARNING: play.py timed out after {args.timeout_s}s; parsing completed rallies.", flush=True)

        summary = _parse_play_output(stdout_text)
        summary["timed_out"] = timed_out
        if timed_out and summary["total_rallies"] == 0:
            # Fallback: sum individual [SCORE] lines across all courts even if no court hit num_rallies
            score_lines = re.findall(r"\[SCORE\] Court (\d+), rally (\d+)/(\d+): player_(\d+) wins", stdout_text)
            p0_s = sum(1 for _, _, _, w in score_lines if w == "0")
            p1_s = sum(1 for _, _, _, w in score_lines if w == "1")
            tot_s = p0_s + p1_s
            summary["player0_score"] = p0_s
            summary["player1_score"] = p1_s
            summary["total_rallies"] = tot_s
            summary["player0_win_rate"] = (float(p0_s) / float(tot_s)) if tot_s > 0 else 0.0
        summary["export_dir"] = str(export_dir)
        summary["player0_checkpoint"] = str(p0_ckpt)
        summary["player1_checkpoint"] = str(p1_ckpt)
        summary["num_envs"] = args.num_envs
        summary["num_rallies_per_court"] = args.num_rallies
        summary["seed"] = args.seed

        if args.render_output:
            render_out = Path(args.render_output).expanduser().resolve()
            render_out.parent.mkdir(parents=True, exist_ok=True)
            rcmd = [
                "python",
                str(stage / "scripts/rsl_rl/render.py"),
                "--player0_checkpoint",
                str(p0_ckpt),
                "--player1_checkpoint",
                str(p1_ckpt),
                "--num_rallies",
                str(max(10, args.num_rallies)),
                "--video_length",
                str(args.video_length),
                "--seed",
                str(args.seed),
                "--output",
                str(render_out),
            ]
            print(f"[Verify-EvalPlay] Rendering video: {' '.join(rcmd)}", flush=True)
            rproc = subprocess.run(rcmd, cwd=str(stage), env=env, text=True, capture_output=True, check=False)
            if rproc.returncode != 0:
                print(rproc.stdout[-3000:], flush=True)
                print(rproc.stderr[-3000:], flush=True)
                raise RuntimeError(f"Official render.py failed with exit code {rproc.returncode}")
            summary["render_output"] = str(render_out)

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== OFFICIAL EVAL-PLAY VERIFICATION ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
