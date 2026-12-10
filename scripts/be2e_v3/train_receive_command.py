"""Train the single timing-input column of a frozen V8 fusion head by parameter-space policy gradient.

Each sampled column is tested on one actual incoming shot. Identical starts and
pre-command observations are verified against the unmodified checkpoint rollout.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore
from badmintonlab_game.be2e_v3.rewards import outgoing_shot_quality_reward
from receive_command_head import ReceiveCommandPolicy
from train_contact_clock import load_run, receive_labels


def read_run(path):
    with np.load(path / 'selfplay/policy_io.npz') as io, np.load(path / 'selfplay/return_trace.npz') as tr:
        return io['raw'], io['side'], tr['frames'], float(tr['dt'])


def select_cues(side, frames, dt):
    _, _, first, _ = receive_labels(frames, side, dt)
    cues = np.full(len(side), 100000, dtype=int)
    for court, receiver in enumerate(side):
        choices = np.flatnonzero(first[:, court])
        if len(choices):
            # Prefer the first non-serve incoming shot. Fall back to receive of serve.
            rally = [t for t in choices if frames[t-1, court, 20:22].sum() > 1]
            cues[court] = rally[0] if rally else choices[0]
    return cues


@torch.no_grad()
def build_basis(core, train_paths):
    changes = []
    for path in train_paths:
        x, reset, _, label, seconds, *_ = load_run(path, 'cpu')
        h = torch.zeros(x.shape[1], core.hidden_dim)
        pre = []
        for t in range(len(x)):
            norm = core.obs_norm(x[t])
            h = core.gru_cell(core.temp_encoder(norm), h.masked_fill(reset[t, :, None], 0))
            fused = torch.cat((core.fast_encoder(norm), core.gru_ln(h)), -1)
            pre.append(core.fusion_head[0](fused))
        pre = torch.stack(pre)
        # Typical three-frame changes in execution state on the approach. These
        # only define the exploration subspace, not the desired joint action.
        mask = (label[:-3] == 1) & (seconds[:-3] > .061) & (seconds[:-3] < .65)
        changes.append((pre[3:] - pre[:-3])[mask])
    delta = torch.cat(changes)
    avg = delta.mean(0)
    centered = delta-avg
    _, scales, vectors = torch.linalg.svd(centered, full_matrices=False)
    return torch.cat([avg[None], vectors[:7] * (scales[:7, None]/np.sqrt(len(delta)-1))])


def score_courts(reference, measured, cues):
    ref_raw, ref_side, _, _ = reference
    raw, side, frames, dt = measured
    assert np.array_equal(ref_side, side)
    rows, trajectories, hit_rows = [], [], []
    for c, cue in enumerate(cues):
        if cue == 100000:
            continue
        s = int(side[c])
        end = int(np.flatnonzero(frames[:,c,22])[0])
        pair_ok = cue <= end and bool(frames[cue-1,c,19-s]) and np.allclose(
            raw[:cue+1,c], ref_raw[:cue+1,c], rtol=0, atol=1e-5)
        row = dict(court=c, paired=pair_ok, cue=int(cue), contact=False, legal=False, time=None, xy=None)
        rows.append(row)
        if not pair_ok:
            continue
        hits = np.flatnonzero(frames[cue:end+1,c,18+s])
        if not len(hits):
            continue
        t = cue + int(hits[0])
        row['contact'] = True
        row['time'] = (t-cue+1)*dt
        playable = bool(frames[t+1:end+1,c,19-s].any() or (
            frames[end,c,24] and frames[end,c,23] == 1-s and not frames[end,c,25:29].any()))
        state = frames[t,c,:6].copy()
        state[[0,1,3,4]] *= 1-2*s
        row['playable'] = playable
        trajectories.append(state)
        hit_rows.append(row)
    if trajectories:
        pv = torch.tensor(np.stack(trajectories))
        _, q = outgoing_shot_quality_reward(pv[:,:3], pv[:,3:])
        for i,r in enumerate(hit_rows):
            r['legal'] = bool(q['clean_legal'][i] and q['landed'][i] and r['playable'])
            if q['landed'][i]:
                r['xy'] = q['land_xy'][i].tolist()
    return rows


def utility(ref, obs):
    # The reference is a baseline for the SAME shot. A premature fault never
    # earns a time bonus. Target location is the original legal return's landing.
    value = 0.25*(int(obs['contact'])-int(ref['contact'])) + int(obs['legal'])-int(ref['legal'])
    if obs['legal'] and ref['legal']:
        gain = np.clip((ref['time']-obs['time'])/.06, -1, 1)
        error = min(2., np.linalg.norm(np.subtract(ref['xy'], obs['xy'])))
        value += 0.45*gain - 0.12*error
    return float(value)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--opponent',type=Path,required=True,help="1559 submission directory")
    args=p.parse_args()
    root, bank = args.out.resolve(), args.bank.resolve()
    torch.set_num_threads(3)
    ckpt=torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    core=V3EndToEndGRUCore(hidden_dim=ckpt['hidden_dim']).eval().requires_grad_(False)
    core.load_state_dict(ckpt['student_state_dict'])
    paths={s:bank/str(s) for s in (3811,3812,3813,3814)}
    paths[3815]=bank/'eval_original'
    basis=build_basis(core,[paths[3811],paths[3812]])
    torch.save(basis, root/'basis.pt')
    mean=np.zeros(len(basis))
    means={}
    rng=np.random.default_rng(45396)

    def simulate(tag, seed, weights):
        dest=root/tag
        dest.mkdir(exist_ok=True)
        ref=read_run(paths[seed])
        cues=select_cues(ref[1],ref[2],ref[3])
        (dest/'cues.json').write_text(json.dumps(cues.tolist()))
        offsets=torch.tensor(weights,dtype=torch.float32) @ basis
        model=torch.jit.script(ReceiveCommandPolicy(core,offsets).eval())
        model.save(str(dest/'policy.pt'))
        cmd=[sys.executable,str(root/'collect.py'),'--num_courts','64','--max_steps','6000','--episode_length_s','120',
             '--seed',str(seed),'--out_dir',str(dest),'--p0_pt',str(dest/'policy.pt'),
             '--p1_pt',str(args.opponent/'policy.pt'),'--player_cfg',str(args.opponent/'player_cfg.py'),'--skip_video']
        if not (dest/'all_summaries.json').exists():
            with (dest/'run.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,env={**os.environ,'RECEIVE_CUE':str(dest/'cues.json')})
        actual=score_courts(ref,read_run(dest),cues)
        baseline=score_courts(ref,ref,cues)
        data=[]
        for a,b in zip(actual,baseline,strict=True):
            a['natural']=b
            if a['paired']:
                a['utility']=utility(b,a)
                data.append(a)
        (dest/'scores.json').write_text(json.dumps(actual,indent=2))
        if len(data)<len(baseline)*.85 or len(data)<24:
            raise RuntimeError(f'{tag}: only {len(data)}/{len(baseline)} verifiably matched opportunities')
        print(tag,'paired',len(data),'legal',sum(r['legal'] for r in data),'utility',np.mean([r['utility'] for r in data]),flush=True)
        return data

    # Learn the mean of an eight-dimensional Gaussian over command columns.
    # Reward minus paired native utility is a per-court control variate.
    for i in range(6):
        seed=3811+i%2
        sigma=.50 if i<3 else .35
        noise=rng.normal(size=(64,len(mean)))
        weights=mean+sigma*noise
        data=simulate(f'train_{i}',seed,weights)
        gradient=np.mean([r['utility']*noise[r['court']]/sigma for r in data],axis=0)
        mean=np.clip(mean+0.45*gradient/max(np.linalg.norm(gradient),.25),-1.5,1.5)
        means[i+1]=mean.copy()
        (root/'updates.json').write_text(json.dumps({k:v.tolist() for k,v in means.items()},indent=2))
    scores={}
    for i in (3,6):
        data=simulate(f'valid_{i}',3813,means[i][None])
        scores[i]=float(np.mean([r['utility'] for r in data]))
    best=max(scores,key=scores.get)
    for seed in (3814,3815):
        simulate(f'test_{seed}',seed,means[best][None])
    (root/'selection.json').write_text(json.dumps(dict(validation=scores,selected=best,
          beats_native_on_validation=scores[best]>0,weights=means[best].tolist()),indent=2))


if __name__=='__main__':
    main()
