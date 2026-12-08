"""Train a single V8 GRU on complete match results.

Example (in the project environment):
    python scripts/be2e_v3/train_outcome_selfplay.py --init MODEL_1561 --baseline MODEL_1559 \
        --spawn-dir V8_SUBMISSION_DIRECTORY --out NEW_DIRECTORY --evaluate

Restart with the same arguments to reuse completed atomic captures/checkpoints.
The original weights are the KL anchor; updates use a fixed Gaussian std and
unclipped latent actions for likelihoods. Final evaluation never admits a policy to the league.
"""

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from badmintonlab_game.be2e_v3.e2e_gru_policy import export_v3_torchscript
from outcome_training import incoming_starts, load_arrays, load_core, policy_update, prepare, results, select_cases


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rollout(path, args, policy, opponent, seed, extra=()):
    if path.is_file():
        return load_arrays(path)
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("outcome_rollout.py")),
        "--policy",
        str(policy),
        "--opponent",
        str(opponent),
        "--spawn-dir",
        str(args.spawn_dir),
        "--seed",
        str(seed),
        "--courts",
        str(args.courts),
        "--out",
        str(path),
        *extra,
    ]
    print("collect", path.relative_to(args.out), flush=True)
    # A Kit process can exit Python during shutdown. Its parent owns the temporary log.
    with TemporaryDirectory(prefix="outcome-kit-", dir="/tmp") as kit_dir, path.with_suffix(".log").open("a") as log:
        kit_log = Path(kit_dir) / "kit.log"
        try:
            subprocess.run([*command, "--kit-log", str(kit_log)], stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            if kit_log.is_file() and not path.is_file():
                shutil.copyfile(kit_log, path.with_suffix(".kit.log"))
    return load_arrays(path)


def collect_retries(step, args, source, opponent, seed, natural, cases):
    step.mkdir(exist_ok=True)
    full, _, _ = prepare(natural, [], None, [])
    retry = []
    rows = []
    pending = [cases] if cases else []
    attempts = []
    while pending:
        group = pending.pop(0)
        directory = step / f"group_{len(attempts):02}"
        directory.mkdir(exist_ok=True)
        casefile = directory / "cases.json"
        if casefile.exists() and json.loads(casefile.read_text()) != group:
            raise ValueError("Case selection changed on resume")
        write_json(casefile, group)

        def record(b):
            return rollout(
                directory / ("control.npz" if b < 0 else f"branch_{b}.npz"),
                args,
                source,
                opponent,
                seed,
                ["--cases", str(casefile), "--branch", str(b), "--target-only"],
            )

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            recordings = list(pool.map(record, range(-1, args.branches)))
        _, accepted, checks = prepare(natural, group, recordings[0], recordings[1:])
        retry.extend(accepted)
        failed = [case for case, row in zip(group, checks, strict=True) if not row["paired"]]
        regroup = failed and len({c["start"] for c in group}) > 1
        attempts.append(dict(folder=str(directory), assigned=len(group), exact=len(group) - len(failed)))
        for row in checks:
            if row["paired"] or not regroup:
                rows.append(dict(row, source=str(directory)))
        if regroup:
            # Inter-court GPU contact batching may change late prefixes by a few ULPs.
            # Delay earlier interventions on the next attempt; narrow again if necessary.
            width = 16 if max(c["start"] for c in group) - min(c["start"] for c in group) > 16 else 0
            while failed:
                limit = min(c["start"] for c in failed) + width
                pending.append([c for c in failed if c["start"] <= limit])
                failed = [c for c in failed if c["start"] > limit]
    if cases and not any(r["paired"] for r in rows):
        raise RuntimeError("No exact physical replay; refusing to update")
    return full, retry, rows, attempts


def match_report(run, scores):
    end, _ = results(run)
    courts = np.arange(len(end))
    falls = [run["fell"][: t + 1, i].any(0) for i, t in enumerate(end)]
    hits = np.array([run["hit"][: t + 1, i].sum() for i, t in enumerate(end)])
    stable = (hits >= 50) & ~np.asarray(falls).any(1) & ~run["flags"][end, courts, 3:5].any(1)
    candidate_sides = 1 - run["frozen_side"]
    served = serve_playable = received = returned = touches = own_faults = 0
    for c, t in enumerate(end):
        s = int(candidate_sides[c])
        receiver_starts = incoming_starts(run, c, s, t)
        received += len(receiver_starts)
        events = run["hit"][: t + 1, c]
        hits_by_player = np.flatnonzero(events[:, s])
        other_can_play = set(incoming_starts(run, c, 1 - s, t))
        # Include an immediate winning terminal landing on a later frame.
        for j, start in enumerate(receiver_starts):
            stop = receiver_starts[j + 1] - 1 if j + 1 < len(receiver_starts) else t + 1
            hits_after = hits_by_player[(hits_by_player >= start) & (hits_by_player < stop)]
            if len(hits_after):
                touches += 1
                returned += int(int(hits_after[0]) + 1 in other_can_play)
        if run["flags"][0, c, 5] == s:
            served += 1
            serve_playable += int(bool(len(hits_by_player) and int(hits_by_player[0]) + 1 in other_can_play))
        own_faults += int(scores[c] < 0 and run["flags"][t, c, 1:5].any())
    return dict(
        wins=int((scores == 1).sum()),
        losses=int((scores == -1).sum()),
        draws=int((scores == 0).sum()),
        mean_hits=float(hits.mean()),
        stable_50=int(stable.sum()),
        candidate_falls=int(np.asarray(falls)[courts, candidate_sides].sum()),
        serves=served,
        playable_serves=serve_playable,
        receive_opportunities=received,
        receive_contacts=touches,
        playable_returns=returned,
        own_called_faults=own_faults,
        falls_by_side=np.sum(falls, 0).astype(int).tolist(),
    )


def evaluate(args, candidate):
    directory = args.out / "validation"
    directory.mkdir(exist_ok=True)

    def evaluate_seed(seed):
        entries = {}
        first = None
        for label, model, opponent in [
            ("candidate_vs_1561", candidate, args.init),
            ("candidate_vs_baseline", candidate, args.baseline),
            ("1561_vs_baseline", args.init, args.baseline),
            ("candidate_mirror", candidate, candidate),
            ("1561_mirror", args.init, args.init),
        ]:
            legs = []
            for leg in range(1 if label.endswith("mirror") else 2):
                data = rollout(
                    directory / f"{seed}_{label}_{leg}.npz", args, model, opponent, seed, ["--eval-leg", str(leg)]
                )
                spawn = (data["raw"][0], data["flags"][0, :, 5])
                if first is None:
                    first = tuple(x.copy() for x in spawn)
                if not all(np.array_equal(a, b) for a, b in zip(first, spawn, strict=True)):
                    raise ValueError("Evaluation spawns or servers differ")
                _, scores = results(data)
                s = 1 - data["frozen_side"]
                individual = scores[np.arange(args.courts), s]
                legs.append(dict(match_report(data, individual), outcomes=individual.tolist()))
            entries[label] = legs
        return seed, entries

    report = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seed, entries in pool.map(evaluate_seed, (args.eval_seed, args.eval_seed + 1)):
            report[seed] = entries
            write_json(directory / "results.json", report)

    # Pair both legs and both candidates by source court. Resample whole courts within seed.
    rng = np.random.default_rng(5019)
    head_to_head = []
    delta = []
    for entries in report.values():

        def points(label):
            outcomes = np.array([leg["outcomes"] for leg in entries[label]])
            return ((outcomes + 1) / 2).mean(axis=0)

        head_to_head.append(points("candidate_vs_1561"))
        delta.append(points("candidate_vs_baseline") - points("1561_vs_baseline"))
    comparisons = {}
    for label, strata in (("score_vs_1561", head_to_head), ("score_gain_vs_1559", delta)):
        samples = np.concatenate([rng.choice(v, (10000, len(v))) for v in strata], axis=1).mean(1)
        comparisons[label] = dict(
            mean=float(np.concatenate(strata).mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist()
        )
    write_json(directory / "paired_summary.json", comparisons)


def train(args):
    if args.workers < 1:
        raise ValueError("Workers must be positive")
    if min(args.courts, args.rounds, args.cases) < 1 or args.branches < 2:
        raise ValueError("Courts, cases, rounds must be positive; GRPO needs at least two branches")
    if {args.eval_seed, args.eval_seed + 1}.intersection(range(args.seed, args.seed + args.rounds)):
        raise ValueError("Training and evaluation seeds overlap")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        manifest["inputs"] = {
            str(p): digest(p)
            for p in (args.init, args.baseline, args.spawn_dir / "player0_cfg.py", args.spawn_dir / "player1_cfg.py")
        }
        manifest["code"] = {
            name: digest(Path(__file__).with_name(name))
            for name in ("train_outcome_selfplay.py", "outcome_training.py", "outcome_rollout.py")
        }
        config = args.out / "config.json"
        if config.exists() and json.loads(config.read_text()) != manifest:
            raise ValueError("Existing run has different inputs/configuration")
        write_json(config, manifest)
        complete = args.out / "complete.json"
        if complete.is_file():
            summary = json.loads(complete.read_text())
            if digest(args.out / "policy.pt") != summary["policy_sha256"]:
                raise ValueError("Completed export digest changed")
            print("Already complete", args.out, flush=True)
            return
        torch.set_num_threads(3)
        model = load_core(args.init)
        reference = load_core(args.init).requires_grad_(False)
        model.log_std.requires_grad_(False)
        model.aux_head.requires_grad_(False)
        opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=5e-6)
        source = args.init
        earlier = set()
        history = {}
        for i in range(args.rounds):
            step = args.out / f"round_{i + 1:02}"
            step.mkdir(exist_ok=True)
            saved = step / "checkpoint.pt"
            if not saved.exists():
                # One frozen external anchor and a lagged snapshot, alternating by round.
                opponent = (
                    args.baseline
                    if i % 2 == 0
                    else (args.init if i < 2 else args.out / f"round_{i - 1:02}/checkpoint.pt")
                )
                seed = args.seed + i
                natural = rollout(step / "natural.npz", args, source, opponent, seed)
                cases, observed = select_cases(natural, args.cases, earlier, history)
                full, retry, rows, attempts = collect_retries(step, args, source, opponent, seed, natural, cases)
                # Try one earlier decision on up to two unresolved rallies in this block.
                # This is the very same source episode, before the preceding own shot.
                unresolved = [
                    r
                    for r in rows
                    if r["paired"]
                    and max(r["outcomes"]) < 0
                    and r["baseline"] <= 0
                    and r["previous_start"] < r["start"]
                ]
                previous_cases = [
                    dict(c, start=c["previous_start"], kind="preceding_shot")
                    for c in cases
                    if any(r["court"] == c["court"] for r in unresolved[:2])
                ]
                if previous_cases:
                    _, more, earlier_rows, extra_attempts = collect_retries(
                        step / "earlier", args, source, opponent, seed, natural, previous_cases
                    )
                    retry.extend(more)
                    rows.extend(earlier_rows)
                    attempts.extend(extra_attempts)
                info = dict(
                    seed=seed,
                    source=str(source),
                    opponent=str(opponent),
                    cases=rows,
                    attempts=attempts,
                    exact_groups=sum(r["paired"] for r in rows),
                    mixed_groups=sum(r.get("mixed", False) for r in rows),
                    opportunities=observed,
                    natural_trajectories=len(full),
                    replay_trajectories=len(retry),
                )
                updates = [policy_update(model, reference, opt, full, retry) for _ in range(2)]
                info["updates"] = updates
                tmp = saved.with_suffix(".tmp")
                torch.save(
                    dict(
                        hidden_dim=model.hidden_dim,
                        student_state_dict=model.state_dict(),
                        optimizer=opt.state_dict(),
                        metrics=info,
                        iteration=i + 1,
                    ),
                    tmp,
                )
                tmp.replace(saved)
            ckpt = torch.load(saved, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["student_state_dict"])
            opt.load_state_dict(ckpt["optimizer"])
            metrics = ckpt["metrics"]
            write_json(step / "metrics.json", metrics)
            print(
                "finished",
                step.name,
                "exact",
                metrics["exact_groups"],
                "mixed",
                metrics["mixed_groups"],
                "grad_norm",
                metrics["updates"][-1]["grad_norm"],
                flush=True,
            )
            for key, current in metrics["opportunities"].items():
                total = history.setdefault(key, dict(opportunities=0, losses=0, games=0, role=current["role"]))
                for field in ("opportunities", "losses", "games"):
                    total[field] += current[field]
            tested = [r for r in metrics["cases"] if r["paired"]]
            earlier = {r["bucket"] for r in tested if max(r["outcomes"]) < 0}
            earlier.difference_update(r["bucket"] for r in tested if r["baseline"] > 0 or max(r["outcomes"]) >= 0)
            source = saved
        export = args.out / "policy.pt"
        tmp = export.with_suffix(".tmp")
        export_v3_torchscript(model, str(tmp))
        tmp.replace(export)
        if args.evaluate:
            evaluate(args, source)
        write_json(
            args.out / "complete.json",
            dict(checkpoint=str(source), policy_sha256=digest(export), rounds=args.rounds, evaluated=args.evaluate),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("init", "baseline", "spawn-dir", "out"):
        parser.add_argument("--" + name, required=True, type=lambda text: Path(text).resolve())
    parser.add_argument("--courts", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--branches", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent replay branches or validation seeds")
    parser.add_argument("--seed", type=int, default=634300)
    parser.add_argument("--eval-seed", type=int, default=635400)
    parser.add_argument("--evaluate", action="store_true", help="After export run seeded side-swapped matches.")
    train(parser.parse_args())
