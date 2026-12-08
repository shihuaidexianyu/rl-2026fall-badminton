"""Full-rally returns, event-anchored case selection and shared recurrent policy updates."""

from collections import Counter, defaultdict

import numpy as np
import torch
from badmintonlab_game.be2e_v2.ready_anchor import HEAD_JOINT_INDICES
from badmintonlab_game.be2e_v3.e2e_gru_policy import ACTION_CLIP_ABS, V3EndToEndGRUCore, preprocess_raw_115_to_140
from badmintonlab_game.be2e_v3.failure_rewind import gaussian_log_prob


def active_joints():
    return [i for i in range(23) if i not in HEAD_JOINT_INDICES]


def load_core(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = V3EndToEndGRUCore(hidden_dim=ckpt["hidden_dim"])
    model.load_state_dict(ckpt["student_state_dict"])
    return model.eval()


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def results(run, courts=None):
    completed = run["done"].any(0)
    if not completed.all() and (courts is None or not completed[courts].all()):
        raise ValueError("Missing terminal")
    end = run["done"].argmax(0)
    idx = np.arange(len(end))
    losers = run["loser"][end, idx]
    timed = run["timeout"][end, idx]
    if not np.isin(losers[completed & ~timed], [0, 1]).all():
        raise ValueError("Invalid referee result")
    scores = np.where(losers[:, None] == np.arange(2), -1.0, 1.0)
    scores[timed] = 0.0
    scores[~completed] = np.nan
    return end, scores


def group_advantages(outcomes):
    outcomes = np.asarray(outcomes, dtype=float)
    deviation = outcomes.std()
    return (outcomes - outcomes.mean()) / deviation if deviation else np.zeros_like(outcomes)


def receive_bucket(run, t, c, s, opening):
    if opening:
        return "serve"
    raw = run["raw"][t, c, s]
    # Both receiver depth and incoming lateral velocity are observable at the fork.
    lateral = float(raw[112]) * (1 - 2 * s)
    direction = "left" if lateral < -0.5 else ("right" if lateral > 0.5 else "middle")
    role = "receive_serve" if run["hit"][:t, c].sum() == 1 else "rally"
    depth = "back" if float(raw[1]) * (1 - 2 * s) < -3.35 else "front"
    return f"{role}_{depth}_{direction}"


def incoming_starts(run, court, side, stop):
    """A next receiver contact or a legal untouched winning landing confirms an opportunity."""
    hits = run["hit"][: stop + 1, court]
    next_hits = np.flatnonzero(hits[:, side])
    opponent_hits = np.flatnonzero(hits[:, 1 - side])
    terminal = run["flags"][stop, court]
    winning_landing = (
        terminal[0]
        and not terminal[1:5].any()
        and not run["timeout"][stop, court]
        and run["loser"][stop, court] == side
    )
    starts = []
    for i, hit in enumerate(opponent_hits):
        start = int(hit) + 1
        limit = opponent_hits[i + 1] if i + 1 < len(opponent_hits) else stop + 1
        if start <= stop and (
            np.any((next_hits >= start) & (next_hits < limit)) or (winning_landing and i == len(opponent_hits) - 1)
        ):
            starts.append(start)
    return starts


def select_cases(run, count, earlier=(), history=None):
    end, scores = results(run)
    counts, losses, role_counts, role_losses = (Counter() for _ in range(4))
    candidates = []
    source_games = defaultdict(set)
    buckets_role = {}
    for c, stop in enumerate(end):
        server = int(run["flags"][0, c, 5])
        for s in range(2):
            if run["frozen_side"][c] == s:
                continue
            starts = ([0] if server == s else []) + incoming_starts(run, c, s, stop)
            lost = scores[c, s] < 0
            for t in starts:
                key = receive_bucket(run, t, c, s, t == 0)
                role = "serve" if t == 0 else ("receive_serve" if key.startswith("receive_serve") else "rally")
                buckets_role[key] = role
                source_games[key].add(c)
                counts[key] += 1
                losses[key] += int(lost)
                role_counts[role] += 1
                role_losses[role] += int(lost)
            if not lost:
                continue
            falls = np.flatnonzero(run["fell"][: stop + 1, c, s])
            if len(falls):
                at = int(falls[0])
                options = [t for t in starts if t <= at]
                start = max(options) if options else max(0, at - 15)
                kind = "fall"
            elif starts:
                start = starts[-1]
                flags = run["flags"][stop, c]
                if start == 0:
                    kind = "serve"
                elif flags[3] or flags[4]:
                    kind = "foul"
                elif flags[1] or flags[2]:
                    kind = "net" if flags[1] else "out"
                elif run["hit"][start : stop + 1, c, s].any():
                    kind = "own_side"
                else:
                    kind = "missed_return"
            else:
                continue
            key = receive_bucket(run, start, c, s, start == 0) if start in starts else "fall"
            role = "serve" if start == 0 else ("receive_serve" if key.startswith("receive_serve") else "rally")
            older = [t for t in starts if t < start]
            previous_start = older[-1] if older else 0
            if key in earlier and start > 0:
                start = previous_start
                kind = "preceding_shot"
            candidates.append(
                dict(
                    court=c,
                    side=s,
                    start=int(start),
                    previous_start=int(previous_start),
                    kind=kind,
                    bucket=key,
                    role=role,
                )
            )
    observed = {
        k: dict(opportunities=counts[k], losses=losses[k], games=len(source_games[k]), role=buckets_role[k])
        for k in counts
    }
    for key, old in (history or {}).items():
        counts[key] += old["opportunities"]
        losses[key] += old["losses"]
        role_counts[old["role"]] += old["opportunities"]
        role_losses[old["role"]] += old["losses"]
    for case in candidates:
        key, role = case["bucket"], case["role"]
        prior = role_losses[role] / max(1, role_counts[role])
        case["opportunities"] = counts[key]
        case["losses"] = losses[key]
        case["games"] = len(source_games[key]) + (history or {}).get(key, {}).get("games", 0)
        case["priority"] = counts[key] * ((losses[key] + 4 * prior) / (counts[key] + 4) - prior)
    # Round robin across weakness types, beginning with the most frequent excess losses.
    buckets = defaultdict(list)
    for case in sorted(candidates, key=lambda x: (x["games"] < 2, -x["priority"])):
        buckets[case["bucket"]].append(case)
    ordered = []
    while any(buckets.values()):
        for group in buckets.values():
            if group:
                ordered.append(group.pop(0))
    selected = ordered[:count]
    if 4 <= count < len(ordered):
        rng = np.random.default_rng(int(run["seed"]) + 919)
        selected[-1] = ordered[rng.integers(count - 1, len(ordered))]
    return selected, observed


def matched(source, branch, case):
    c, t = case["court"], case["start"]
    if int(source["seed"]) != int(branch["seed"]) or source["frozen_side"][c] != branch["frozen_side"][c]:
        return False
    if len(branch["raw"]) <= t or branch["done"][:t, c].any():
        return False
    if not np.array_equal(source["raw"][: t + 1, c], branch["raw"][: t + 1, c]):
        return False
    return all(
        np.array_equal(source[k][:t, c], branch[k][:t, c])
        for k in ("latent", "mean", "hit", "flags", "fell", "loser", "done", "timeout")
    )


def sequence(run, c, s, start, advantage):
    end = int(np.flatnonzero(run["done"][:, c])[0]) + 1
    return (run, c, s, start, end, float(advantage))


def prepare(natural, cases, baseline, branches):
    end, scores = results(natural)
    full = [
        sequence(natural, c, s, 0, scores[c, s])
        for c in range(len(end))
        for s in range(2)
        if natural["frozen_side"][c] != s
    ]
    retry, report = [], []
    selected = [case["court"] for case in cases]
    branch_scores = [results(x, selected)[1] for x in branches]
    base_scores = results(baseline, selected)[1] if baseline else None
    for case in cases:
        c, s = case["court"], case["side"]
        paired = all(matched(natural, r, case) for r in [baseline, *branches])
        row = dict(case, paired=paired)
        if paired:
            wins = [float(v[c, s]) for v in branch_scores]
            advantages = group_advantages(wins)
            row.update(outcomes=wins, baseline=float(base_scores[c, s]), mixed=bool(advantages.any()))
            # Audit whether the opponent actually changed actions in response to a diverged state.
            reactions = 0
            t = case["start"] + 1
            for branch in branches:
                stop = min(end[c], int(np.flatnonzero(branch["done"][:, c])[0])) + 1
                other = 1 - s
                same_raw = np.all(branch["raw"][t:stop, c, other] == natural["raw"][t:stop, c, other], axis=-1)
                same_mean = np.all(branch["mean"][t:stop, c, other] == natural["mean"][t:stop, c, other], axis=-1)
                reactions += int(np.any(~same_raw & ~same_mean))
            row["branches_with_opponent_response"] = reactions
            row["active"] = bool(advantages.any() and base_scores[c, s] <= 0)
            if row["active"]:
                retry.extend(sequence(r, c, s, case["start"], a) for r, a in zip(branches, advantages, strict=True))
        report.append(row)
    return full, retry, report


def policy_update(model, reference, opt, full, retry, chunk=32):
    """Full-return PPO on natural games; grouped outcome advantages on branched games.

    Re-encode the executed prefix at current weights, truncating BPTT every chunk.
    Each physical action has equal weight within its objective. A complete natural
    rally uses its signed Monte Carlo return with a fixed zero baseline.
    """
    joints = active_joints()
    std = model.action_std().detach()[joints]
    stats = Counter()
    opt.zero_grad(set_to_none=True)
    for records, fraction in ((full, 0.75 if retry else 1.0), (retry, 0.25)):
        frames = sum(item[4] - item[3] for item in records)
        # Process each rollout in a batch; sequences from it share their time axis.
        groups = defaultdict(list)
        for item in records:
            groups[id(item[0])].append(item)
        for group in groups.values():
            run = group[0][0]
            courts = [item[1] for item in group]
            sides = [item[2] for item in group]
            starts = torch.tensor([item[3] for item in group])
            ends = torch.tensor([item[4] for item in group])
            targets = torch.tensor([item[5] for item in group], dtype=torch.float32)
            length = int(ends.max())
            raw = torch.from_numpy(run["raw"][:length, courts, sides])
            latent = torch.from_numpy(run["latent"][:length, courts, sides])
            old = torch.from_numpy(run["mean"][:length, courts, sides])[:, :, joints]
            prior = torch.zeros_like(latent)
            prior[1:] = latent[:-1].clamp(-ACTION_CLIP_ABS, ACTION_CLIP_ABS)
            x, reset = preprocess_raw_115_to_140(raw.flatten(0, 1), prior.flatten(0, 1))
            x = x.reshape(length, len(group), -1)
            reset = reset.reshape(length, len(group))
            h = x.new_zeros((len(group), model.hidden_dim))
            ref_h = h.clone()
            for t in range(0, length, chunk):
                sl = slice(t, min(t + chunk, length))
                mu, _, h, _ = model.forward_sequence(x[sl], h.detach(), reset[sl], return_aux=False)
                with torch.no_grad():
                    anchor, _, ref_h, _ = reference.forward_sequence(x[sl], ref_h, reset[sl], return_aux=False)
                ticks = torch.arange(t, sl.stop)[:, None]
                mask = (ticks >= starts) & (ticks < ends)
                if not mask.any():
                    continue
                weights = mask * (fraction / frames)
                obsact = latent[sl][:, :, joints]
                diff = gaussian_log_prob(obsact, mu[:, :, joints], std) - gaussian_log_prob(obsact, old[sl], std)
                ratio = diff.clamp(-20, 20).exp()
                advantage = targets.expand_as(ratio)
                gain = torch.minimum(ratio * advantage, ratio.clamp(0.88, 1.12) * advantage)
                kl = 0.5 * ((mu[:, :, joints] - anchor[:, :, joints]) / std).square().sum(-1)
                loss = ((-gain + 0.005 * kl) * weights).sum()
                loss.backward()
                stats["loss"] += float(loss.detach())
                stats["anchor_kl"] += float((kl.detach() * weights).sum())
                behavior_kl = 0.5 * ((mu[:, :, joints].detach() - old[sl]) / std).square().sum(-1)
                stats["behavior_kl"] += float((behavior_kl * weights).sum())
                stats["clip_fraction"] += float((((ratio.detach() - 1).abs() > 0.12) * weights).sum())
                stats["frames"] += int(mask.sum())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(stats, grad_norm=float(norm))
