"""Train V8 descendants in blocks and qualify block checkpoints in paired, unassisted matches."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts/be2e_v3"
BASE = REPO / "logs/be2e_v3/v8_polish_v7/model_final.pt"
READY = REPO / "outputs/submissions/ready_to_submit/v8_be2e_v3_iter1559"
COURTS = 32
POOL_LIMIT = 4


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def run_process(script, args, log):
    with log.open("w") as handle:
        subprocess.run(
            [sys.executable, "-u", str(SCRIPTS / script), *map(str, args)],
            stdout=handle,
            stderr=subprocess.STDOUT,
            cwd=REPO,
            check=True,
        )


def member(checkpoint, policy):
    meta = json.loads((policy.parent / "export_metadata.json").read_text())
    checkpoint = checkpoint.resolve()
    if Path(meta["source_checkpoint"]).resolve() != checkpoint or meta["policy_sha256"] != digest(policy):
        raise ValueError(f"Export provenance mismatch for {checkpoint}")
    return {
        "checkpoint": str(checkpoint),
        "policy": str(policy.resolve()),
        "policy_sha256": meta["policy_sha256"],
        "iteration": meta["iteration"],
    }


def initial_state():
    key = digest(BASE)
    return {
        "base": key,
        "champion": key,
        "latest": key,
        "active": [key],
        "members": {key: member(BASE, READY / "policy.pt")},
        "matches": [],
        "standings": {},
    }


def leg_result(folder, policies, seed):
    summary = json.loads((folder / "all_summaries.json").read_text())["selfplay"]
    if (
        [summary["p0_pt"], summary["p1_pt"]] != policies
        or summary["seed"] != seed
        or summary["spawn_profile"] != "cfg"
        or Path(summary["player_cfg"]) != READY / "player_cfg.py"
        or summary["episode_length_s"] != 120
    ):
        raise ValueError(f"Qualification settings differ in {folder}")
    rows = [json.loads(line) for line in (folder / "selfplay/rally_metrics.jsonl").read_text().splitlines()]
    if len(rows) != COURTS:
        raise ValueError(f"Incomplete qualification in {folder}")
    wins = Counter()
    poses = []
    for row in rows:
        winner = row["winner"]
        if winner not in (-1, 0, 1) or (winner == -1) != row["ended_by_timeout"]:
            raise ValueError(f"Invalid winner in {folder}")
        wins[winner] += 1
        poses.append(
            (
                row["server"],
                row["server_physical"],
                *(row[role][axis] for role in ("server_spawn", "receiver_spawn") for axis in ("x", "y", "yaw")),
            )
        )
    if summary["p0_score"] != wins[0] or summary["p1_score"] != wins[1]:
        raise ValueError(f"Inconsistent summary in {folder}")
    return wins, sorted(poses)


def qualify(folder, challenger, opponent, seed):
    folder.mkdir(parents=True, exist_ok=True)
    match_config = {
        "policies": [challenger["policy_sha256"], opponent["policy_sha256"]],
        "player_cfg_sha256": digest(READY / "player_cfg.py"),
        "seed": seed,
        "courts_per_leg": COURTS,
    }
    config_path = folder / "match.json"
    if config_path.exists() and json.loads(config_path.read_text()) != match_config:
        raise ValueError(f"Qualification inputs changed: {folder}")
    write_json(config_path, match_config)
    legs = []
    for i, policies in enumerate(
        ([challenger["policy"], opponent["policy"]], [opponent["policy"], challenger["policy"]])
    ):
        out = folder / f"leg{i}"
        if not (out / "all_summaries.json").exists():
            run_process(
                "record_selfplay_cfg_showcase.py",
                [
                    "--headless",
                    "--skip_video",
                    "--num_courts",
                    COURTS,
                    "--seed",
                    seed,
                    "--episode_length_s",
                    120,
                    "--max_steps",
                    6000,
                    "--player_cfg",
                    READY / "player_cfg.py",
                    "--p0_pt",
                    policies[0],
                    "--p1_pt",
                    policies[1],
                    "--out_dir",
                    out,
                ],
                folder / f"leg{i}.log",
            )
        legs.append(leg_result(out, policies, seed))
    (first, poses), (reverse, reverse_poses) = legs
    if poses != reverse_poses:
        raise ValueError(f"Unpaired spawn poses in {folder}")
    return {
        "wins": first[0] + reverse[1],
        "losses": first[1] + reverse[0],
        "draws": first[-1] + reverse[-1],
        "seed": seed,
        "evidence": str(folder.resolve()),
    }


def standings(roster, matches, incumbent):
    totals = {key: Counter(wins=0, losses=0, draws=0) for key in roster}
    pairs = set()
    for match in matches:
        a, b = match["challenger"], match["opponent"]
        if a not in totals or b not in totals:
            continue
        pair = frozenset((a, b))
        if len(pair) != 2 or pair in pairs:
            raise ValueError("Duplicate league pairing")
        pairs.add(pair)
        wins, losses, draws = (match[k] for k in ("wins", "losses", "draws"))
        totals[a].update(wins=wins, losses=losses, draws=draws)
        totals[b].update(wins=losses, losses=wins, draws=draws)
    if len(pairs) != len(roster) * (len(roster) - 1) // 2:
        raise ValueError("League standings require a complete round robin")
    scores = {}
    for key, count in totals.items():
        games = sum(count.values())
        scores[key] = {**count, "games": games, "score": (count["wins"] + count["draws"] * 0.5) / games}
    order = sorted(roster, key=lambda key: (scores[key]["score"], key == incumbent), reverse=True)
    return order, scores


def admit(root, state, candidate, evidence=None):
    key = digest(candidate["checkpoint"])
    if key in state["members"]:
        return
    new_matches = []
    seed = 5710 + len(state["members"])
    for opponent in state["active"]:
        folder = root / "matches" / key / opponent
        if evidence is not None and opponent == state["base"]:
            folder = evidence
        result = qualify(folder, candidate, state["members"][opponent], seed)
        new_matches.append({"challenger": key, "opponent": opponent, **result})
    matches = state["matches"] + new_matches
    order, scores = standings([*state["active"], key], matches, state["champion"])
    if len(order) > POOL_LIMIT:
        drop = next(item for item in reversed(order) if item != state["base"] and item != order[0])
        order.remove(drop)
        order, scores = standings(order, matches, state["champion"])
    # Block checkpoints already live inside the league. Retain imported candidates independently of their run.
    candidate = dict(candidate)
    for field, filename in (("checkpoint", "model.pt"), ("policy", "policy.pt")):
        source = Path(candidate[field])
        if not source.is_relative_to(root):
            stored = root / "members" / key / filename
            stored.parent.mkdir(parents=True, exist_ok=True)
            tmp = stored.with_suffix(".tmp")
            shutil.copyfile(source, tmp)
            if digest(tmp) != (key if field == "checkpoint" else candidate["policy_sha256"]):
                raise ValueError(f"Imported {field} changed during admission")
            os.replace(tmp, stored)
            candidate[f"source_{field}"] = str(source)
            candidate[field] = str(stored)
    state["members"][key] = candidate
    state.update(active=order, champion=order[0], standings=scores, matches=matches, latest=key)
    write_json(root / "league.json", state)


def train(root, state, stop, block_size, training_args):
    while state["members"][state["latest"]]["iteration"] + 1 < stop:
        current = state["members"][state["latest"]]
        end = min(stop, current["iteration"] + 1 + block_size)
        folder = root / "blocks" / f"{end - 1}_{state['latest'][:12]}"
        folder.mkdir(parents=True, exist_ok=True)
        coach = state["members"][state["champion"]]
        plan = {
            "start": state["latest"],
            "coach": state["champion"],
            "opponents": state["active"],
            "end_exclusive": end,
            "training_args": training_args,
            "kl_schedule_range": [state["members"][state["base"]]["iteration"] + 1, stop],
        }
        plan_path = folder / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"Block configuration changed: {plan_path}")
        write_json(plan_path, plan)
        # An interrupted PPO attempt has partially written metrics and selection checkpoints.
        # Keep it as evidence and retry from the same qualified parent in a clean directory.
        output = folder
        for attempt in sorted(folder.glob("retry_*")):
            if (attempt / "phase2_summary.json").exists():
                output = attempt
                break
        if not (output / "phase2_summary.json").exists():
            if (folder / "train.log").exists():
                output = Path(tempfile.mkdtemp(prefix="retry_", dir=folder))
            history = []
            for key in state["active"]:
                if key != state["base"]:
                    history.extend(["--history_checkpoint", state["members"][key]["checkpoint"]])
            run_process(
                "train_rl_v3.py",
                [
                    *training_args,
                    "--kl_schedule_range",
                    *plan["kl_schedule_range"],
                    "--seed",
                    153 + current["iteration"] - state["members"][state["base"]]["iteration"],
                    "--init_checkpoint",
                    BASE,
                    "--resume",
                    current["checkpoint"],
                    "--rated_coach_checkpoint",
                    coach["checkpoint"],
                    *history,
                    "--max_iterations",
                    end,
                    "--log_dir",
                    output,
                    "--export_dir",
                    output / "export",
                    "--metrics_jsonl",
                    output / "metrics.jsonl",
                ],
                output / "train.log",
            )
        checkpoint = output / "model_final.pt"
        policy = output / "export/policy.pt"
        if not (policy.parent / "export_metadata.json").exists():
            run_process("export_v3.py", ["--checkpoint", checkpoint, "--out_dir", policy.parent], folder / "export.log")
        new = member(checkpoint, policy)
        if new["iteration"] != end - 1:
            raise ValueError("Unexpected training block iteration")
        admit(root, state, new)
        print(
            f"Rated iteration {end - 1}. Coach is now iteration {state['members'][state['champion']]['iteration']}.",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--start-checkpoint", type=Path, help="V8-descendant checkpoint for a fresh league")
    parser.add_argument("--block-size", type=int, default=10)
    args, training_args = parser.parse_known_args()
    if args.block_size < 1:
        parser.error("block size must be positive")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "league.json"
        if not path.exists() and (root / "train.log").exists():
            raise FileExistsError(f"Existing standalone training run: {root}")
        state = json.loads(path.read_text()) if path.exists() else initial_state()
        for key in set(state["active"]) | {state["latest"]}:
            entry = state["members"][key]
            if digest(entry["checkpoint"]) != key or digest(entry["policy"]) != entry["policy_sha256"]:
                raise ValueError(f"League member changed: {entry['checkpoint']}")
        if args.start_checkpoint:
            source = args.start_checkpoint.resolve()
            key = digest(source)
            if key != state["latest"] and key != state.get("start_checkpoint"):
                if len(state["members"]) != 1:
                    parser.error("An existing league resumes its latest rated checkpoint. Use a new league to branch.")
                out = root / "exports" / key
                out.mkdir(parents=True, exist_ok=True)
                if not (out / "export_metadata.json").exists():
                    run_process("export_v3.py", ["--checkpoint", source, "--out_dir", out], out / "export.log")
                state["start_checkpoint"] = key
                admit(root, state, member(source, out / "policy.pt"))
        write_json(path, state)
        train(root, state, args.end, args.block_size, training_args)


if __name__ == "__main__":
    main()
