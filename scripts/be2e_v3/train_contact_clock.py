"""Learn the time of actual receiver contact from causal 50 Hz V8 trajectories.

Each data directory contains selfplay/{return_trace,policy_io}.npz from the same
recorder run. Trace events are post-step, policy inputs are pre-step. Only the
first completed rally per court is used. Inference requires no event input.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from badmintonlab_game.be2e_v3.e2e_gru_policy import (
    V3EndToEndGRUCore, export_v3_torchscript, preprocess_raw_115_to_140,
)


def receive_labels(frames, sides, dt):
    """Assign 1..N control ticks to hit, missed legal opportunities get only a class label."""
    t, n = frames.shape[:2]
    hit = np.full((t, n), -1, np.float32)
    seconds = np.zeros_like(hit)
    first = np.zeros_like(hit, dtype=bool)
    active = np.zeros_like(first)
    for c, side in enumerate(sides):
        s = frames[:, c]
        ends = np.flatnonzero(s[:, 22])
        if not len(ends):
            raise ValueError(f"Incomplete court {c}")
        end = int(ends[0])
        active[:end + 1, c] = True
        start = None
        for i in range(end + 1):
            if s[i, 18] and s[i, 19]:
                start = None
                continue
            if s[i, 18 + side] and start is not None:
                hit[start:i + 1, c] = 1
                seconds[start:i + 1, c] = np.arange(i - start + 1, 0, -1) * dt
                first[start, c] = True
                start = None
            if s[i, 19 - side]:
                start = i + 1
        if (start is not None and start <= end and s[end, 24] and s[end, 23] == side
                and not s[end, 25:29].any()):
            hit[start:end + 1, c] = 0
            first[start, c] = True
    return hit, seconds, first, active


def load_run(path, device):
    folder = path / "selfplay"
    with np.load(folder / "policy_io.npz") as io, np.load(folder / "return_trace.npz") as tr:
        raw = torch.from_numpy(io["raw"]).float()
        actions = torch.from_numpy(io["action"]).float()
        frames, dt, side = tr["frames"], float(tr["dt"]), io["side"]
    if (raw.shape[:2] != frames.shape[:2] or raw.shape[:2] != actions.shape[:2]
            or not np.isclose(dt, .02) or not np.isin(side, [0, 1]).all()):
        raise ValueError("Invalid recording dimensions, side or control rate")
    labels = receive_labels(frames, side, dt)
    prev = torch.zeros_like(actions)
    prev[1:] = actions[:-1]
    prev[raw[:, :, 114] > .5] = 0
    x, reset = preprocess_raw_115_to_140(raw.flatten(0, 1), prev.flatten(0, 1))
    t, n = actions.shape[:2]
    if not reset.reshape(t, n)[0].all():
        raise ValueError("Recording must start from a fresh rally")
    data = [x.reshape(t, n, -1), reset.reshape(t, n), actions]
    data.extend(torch.from_numpy(a) for a in labels)
    return tuple(a.to(device) for a in data)


def make_head(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.ELU(), nn.Linear(64, 2))


def predict(core, head, mode, x, h, reset):
    # Match the number of trainable readout parameters in the two frozen controls.
    if mode == "frame":
        return head(core.fast_encoder(core.obs_norm(x))), h, None
    actions, hidden, h, _ = core.forward_sequence(x, h, reset, return_aux=False)
    return head(hidden), h, actions


@torch.no_grad()
def evaluate(core, head, mode, run, prior, median_s, court_totals=None):
    x, reset, act, hit, seconds, first, active = run
    h = x.new_zeros((x.shape[1], core.hidden_dim))
    preds = []
    action_sse = 0.
    if court_totals is not None and mode != "frame":
        court_action_sse = x.new_zeros(x.shape[1])
    for st in range(0, len(x), 64):
        sl = slice(st, st + 64)
        pred, h, out = predict(core, head, mode, x[sl], h, reset[sl])
        preds.append(pred)
        if out is not None:
            action_sse += (out-act[sl])[active[sl]].square().sum().item()
            if court_totals is not None:
                court_action_sse += ((out-act[sl]).square().sum(-1)*active[sl]).sum(0)
    pred = torch.cat(preds)
    received, labelled = hit == 1, hit >= 0
    error = (pred[..., 1] - seconds).abs()
    probability = pred[..., 0].sigmoid()
    def avg(vector):
        return float(vector.mean()) if vector.numel() else None
    if court_totals is not None:
        court_totals["abs_sum"] = (error*received).sum(0).cpu().numpy()
        court_totals["frames"] = received.sum(0).cpu().numpy()
        final_window = received & (seconds <= .201)
        court_totals["final_abs_sum"] = (error*final_window).sum(0).cpu().numpy()
        court_totals["final_frames"] = final_window.sum(0).cpu().numpy()
        court_totals["brier_sum"] = ((probability-hit).square()*first).sum(0).cpu().numpy()
        court_totals["shots"] = first.sum(0).cpu().numpy()
        if mode != "frame":
            court_totals["action_sse"] = court_action_sse.cpu().numpy()
            court_totals["action_count"] = (active.sum(0)*act.shape[-1]).cpu().numpy()
    return dict(
        opportunities=int(first.sum()), contacts=int((first & received).sum()),
        hit_frames=int(received.sum()), labelled_frames=int(labelled.sum()),
        mae_s=avg(error[received]), last_200ms_mae_s=avg(error[received & (seconds <= .201)]),
        first_hit_mae_s=avg(error[first & received]), onset_brier=avg((probability[first]-hit[first]).square()),
        constant_mae_s=avg((seconds[received]-median_s).abs()),
        onset_prior_brier=avg((prior-hit[first]).square()),
        action_rmse=math.sqrt(action_sse / (int(active.sum())*act.shape[-1])) if mode != "frame" else None,
    )


def fit(mode, original, train, val, args, prior, mean_s):
    torch.manual_seed(args.seed)
    core = copy.deepcopy(original)
    core.requires_grad_(False)
    head = make_head(core.hidden_dim).to(args.device)
    groups = [dict(params=head.parameters(), lr=1e-3)]
    if mode == "tuned_gru":
        trunk = list(core.temp_encoder.parameters()) + list(core.gru_cell.parameters()) + list(core.gru_ln.parameters())
        for p in trunk:
            p.requires_grad_(True)
        groups.append(dict(params=trunk, lr=1e-5))
    opt = torch.optim.Adam(groups)
    best_score = math.inf
    history = []
    gen = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        for run_id in torch.randperm(len(train), generator=gen).tolist():
            x, reset, act, hit, seconds, _, active = train[run_id]
            for courts in torch.randperm(x.shape[1], generator=gen).split(16):
                h = x.new_zeros((len(courts), core.hidden_dim))
                # Preserve every court's causal history across TBPTT chunks.
                total = int(active[:, courts].sum(0).max())
                for start in range(0, total, 48):
                    sl = slice(start, min(start+48, total))
                    flag = hit[sl, courts]
                    pred, h, action = predict(core, head, mode, x[sl, courts], h, reset[sl, courts])
                    h = h.detach()
                    known, positive = flag >= 0, flag == 1
                    if not known.any():
                        continue
                    loss = F.binary_cross_entropy_with_logits(pred[..., 0][known], flag[known])
                    if positive.any():
                        loss = loss + F.smooth_l1_loss(pred[..., 1][positive], seconds[sl, courts][positive], beta=.1)
                    if mode == "tuned_gru":
                        valid = active[sl, courts]
                        loss = loss + 50. * F.mse_loss(action[valid], act[sl, courts][valid])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.)
                    opt.step()
        metrics = evaluate(core, head, mode, val, prior, mean_s)
        score = metrics["mae_s"] + metrics["onset_brier"]
        history.append(metrics)
        if score < best_score:
            best_score = score
            best = (copy.deepcopy(core.state_dict()), copy.deepcopy(head.state_dict()), epoch+1)
    core.load_state_dict(best[0])
    head.load_state_dict(best[1])
    return core, head, best[2], history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--train', type=Path, required=True, nargs='+')
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    paths = [*args.train, args.validation, args.test]
    if len(set(path.resolve() for path in paths)) != len(paths) or args.epochs < 1:
        raise ValueError('Use distinct train/validation/test runs and positive epochs')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    data = [load_run(path, args.device) for path in paths]
    train, val, test = data[:-2], data[-2], data[-1]
    all_times = torch.cat([r[4][r[3] == 1] for r in train])
    prior = torch.cat([r[3][r[5]] for r in train]).mean().item()
    # Median minimizes absolute error for a constant predictor.
    median_s = all_times.median().item()
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    original = V3EndToEndGRUCore(hidden_dim=ckpt['hidden_dim']).to(args.device).eval()
    original.load_state_dict(ckpt['student_state_dict'])
    result = dict(checkpoint=str(args.checkpoint), train=list(map(str,args.train)), validation=str(args.validation),
                  test=str(args.test), seed=args.seed, train_median_s=median_s, train_onset_prior=prior, modes={})
    court_totals = {}
    for mode in ('frame','frozen_gru','tuned_gru'):
        core, head, epoch, history = fit(mode, original, train, val, args, prior, median_s)
        court_totals[mode] = {}
        test_metrics = evaluate(core, head, mode, test, prior, median_s, court_totals[mode])
        result['modes'][mode] = dict(best_epoch=epoch, validation_history=history, held_out=test_metrics)
        print(mode, test_metrics, flush=True)
        if mode == 'tuned_gru':
            torch.save(dict(hidden_dim=core.hidden_dim, student_state_dict=core.cpu().state_dict(),
                            timing_readout=head.cpu().state_dict(), source_checkpoint=str(args.checkpoint)),
                       args.out/'clock_student.pt')
            export_v3_torchscript(core, str(args.out/'policy.pt'))
    # Resample whole held-out courts, keeping the same draws for all models.
    n = test[0].shape[1]
    draws = np.random.default_rng(args.seed).integers(n, size=(2000, n))
    contrasts = {}
    for mode, reference in [('frozen_gru', 'frame'), ('tuned_gru', 'frozen_gru')]:
        for num, den in [('abs_sum', 'frames'), ('brier_sum', 'shots')]:
            a, b = court_totals[mode], court_totals[reference]
            diff = (a[num] - b[num])[draws].sum(1) / a[den][draws].sum(1)
            contrasts[f'{mode}_minus_{reference}_{num}'] = np.quantile(diff, [.025, .975]).tolist()
    result['paired_court_ci95'] = contrasts
    np.savez(args.out/'held_out_courts.npz', **{
        f'{mode}_{metric}': values
        for mode, totals in court_totals.items() for metric, values in totals.items()
    })
    (args.out/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
