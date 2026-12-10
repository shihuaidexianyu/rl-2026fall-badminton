"""Fit a command-gated residual from paired receive interventions, then update it with clipped policy gradients."""
import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore, preprocess_raw_115_to_140
from state_receive_head import ReceiveResidual, StateReceivePolicy


@torch.no_grad()
def demonstration(core, row):
    """Compute frozen V8 features with the *executed* previous action throughout the prefix."""
    court, start = row['court'], row['cue']
    end = start + round(row['time'] / .02)
    with np.load(Path(row['source'])/'selfplay/policy_io.npz') as io:
        raw = torch.from_numpy(io['raw'][:end, court].copy())
        actions = torch.from_numpy(io['action'][:end, court].copy())
    prev = torch.zeros_like(actions)
    prev[1:] = actions[:-1]
    prev[raw[:,114] > .5] = 0
    x, reset = preprocess_raw_115_to_140(raw, prev)
    x = core.obs_norm(x)
    temp = core.temp_encoder(x)
    h = torch.zeros(1, core.hidden_dim)
    states = []
    for t in range(end):
        h = core.gru_cell(temp[t:t+1], h * (~reset[t]))
        states.append(h)
    f = torch.cat((core.fast_encoder(x), core.gru_ln(torch.cat(states))), dim=-1)[start:end]
    residual = actions[start:end] - core.fusion_head(f)
    return f, residual


def initialize(core, branch, previous, root):
    states, targets, weights, ids = [], [], [], []
    for tag in sorted(previous.glob('train_*/scores.json')):
        for row in json.loads(tag.read_text()):
            ref = row['natural']
            if not (row['paired'] and row['legal'] and ref['legal'] and ref['time']-row['time'] >= .0199):
                continue
            x, y = demonstration(core, row)
            displacement = float(np.linalg.norm(np.subtract(ref['xy'], row['xy'])))
            # Equal total weight per shot; prefer demonstrations retaining the natural landing.
            states.append(x)
            targets.append(y.clamp(-branch.scale, branch.scale))
            weights.append(torch.full((len(x),), 1/(len(x)*(1+displacement))))
            ids.append([tag.parent.name, row['court'], len(x), ref['time']-row['time'], displacement])
    if not states:
        raise ValueError('No verified early-and-legal training demonstrations')
    x, y, w = torch.cat(states), torch.cat(targets), torch.cat(weights)
    active = branch.scale > 0
    opt = torch.optim.Adam(branch.parameters(), lr=.001)
    for _ in range(100):
        error = ((branch(x)[:,active] - y[:,active]) / branch.scale[active]).square().mean(1)
        loss = (error*w).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    (root/'demonstrations.json').write_text(json.dumps(dict(shots=ids,frames=len(x),final_loss=loss.item()),indent=2))


def update(branch, rows, opt):
    groups = defaultdict(list)
    for r in rows:
        groups[r['source']].append(r)
    x, old, eps, advantage = [], [], [], []
    for source, shots in groups.items():
        with np.load(Path(source)/'exploration.npz') as a:
            for r in shots:
                mask = a['court'] == r['court']
                count = int(mask.sum())
                if count == 0 or int(a['step'][mask].min()) != r['cue']:
                    raise ValueError('Missing sampled actions on a matched shot')
                if r['contact'] and count != round(r['time']/.02):
                    raise ValueError('Exploration window and reported contact time disagree')
                for dest, k in [(x,'state'),(old,'mean'),(eps,'eps')]:
                    dest.append(torch.from_numpy(a[k][mask].copy()))
                advantage.append(torch.full((count,),r['utility']))
    x, old, eps, advantage = map(torch.cat, (x,old,eps,advantage))
    active = branch.scale>0
    sigma = .2*branch.scale[active]
    if (branch(x).detach()-old).abs().max() > 1e-4:
        raise ValueError('Policy did not reproduce its recorded exploration mean')
    # Paired native return is the action-independent baseline for each shot.
    # Likelihood is of the Gaussian latent before the simulator's action clamp.
    for _ in range(3):
        for ids in torch.randperm(len(x)).split(512):
            delta = (branch(x[ids])[:,active]-old[ids][:,active])/sigma
            ratio = ((eps[ids][:,active]*delta-.5*delta.square()).sum(1)).clamp(-12,12).exp()
            adv = advantage[ids]
            loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            loss = loss + .05*delta.square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(branch.parameters(),.5)
            opt.step()


def report(rows):
    legal_pairs=[r for r in rows if r['legal'] and r['natural']['legal']]
    gains=[r['natural']['time']-r['time'] for r in legal_pairs]
    offsets=[np.linalg.norm(np.subtract(r['xy'],r['natural']['xy'])) for r in legal_pairs]
    return dict(pairs=len(rows), natural_legal=sum(r['natural']['legal'] for r in rows), early_legal=sum(r['legal'] for r in rows),
                common_legal=len(gains), mean_advance_ms=float(np.mean(gains)*1000) if gains else None,
                early_by_tick=sum(1 for v in gains if v>=.0199), late_by_tick=sum(1 for v in gains if v<=-.0199),
                landing_shift_m=float(np.mean(offsets)) if offsets else None, mean_utility=float(np.mean([r['utility'] for r in rows])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','checkpoint','previous','bank','opponent'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    root=args.out.resolve()
    sys.path.insert(0,str(root))
    from paired_runs import run_condition
    torch.set_num_threads(3)
    torch.manual_seed(9731)
    core=V3EndToEndGRUCore().requires_grad_(False).eval()
    core.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['student_state_dict'])
    branch=ReceiveResidual(2*core.hidden_dim)
    initialize(core,branch,args.previous,root)
    print('Initialized state-dependent residual',flush=True)
    opt=torch.optim.Adam(branch.parameters(),lr=1e-4)
    checkpoints={0:copy.deepcopy(branch.state_dict())}
    torch.save(checkpoints[0],root/'residual_0.pt')
    # The natural-reference collector uses the same GPU on this workstation.
    ref_unit='badminton-state-ref-'+root.name.split('_')[-1]
    import subprocess
    while subprocess.run(['systemctl','--user','is-active','--quiet',ref_unit]).returncode==0:
        time.sleep(10)
    for seed in (4901,4902):
        if not (root/'references'/str(seed)/'all_summaries.json').is_file():
            raise RuntimeError(f'Missing completed held-out reference {seed}')
    def simulate(tag,seed,noise=None):
        path=(args.bank if seed<4900 else root/'references')/str(seed)
        scripted=torch.jit.script(StateReceivePolicy(core,copy.deepcopy(branch)).eval())
        rows=run_condition(root,tag,seed,scripted,path,args.opponent,noise)
        info=report(rows)
        print(tag,info,flush=True)
        (root/tag/'metrics.json').write_text(json.dumps(info,indent=2))
        return rows
    for i in range(6):
        rows=simulate(f'train_{i}',3811+i%2,noise=90001+i)
        update(branch,rows,opt)
        if i+1 in (3,6):
            checkpoints[i+1]=copy.deepcopy(branch.state_dict())
            torch.save(checkpoints[i+1],root/f'residual_{i+1}.pt')
    validation={}
    for i,state in checkpoints.items():
        branch.load_state_dict(state)
        validation[i]=report(simulate(f'valid_{i}',3813))
    best=max(validation,key=lambda i:validation[i]['mean_utility'])
    branch.load_state_dict(checkpoints[best])
    # Lock before reading held-out trajectories or opening their scoring results.
    (root/'selection.json').write_text(json.dumps(dict(selected=best,validation=validation),indent=2))
    test=[]
    for seed in (4901,4902):
        test.extend(simulate(f'test_{seed}',seed))
    (root/'summary.json').write_text(json.dumps(report(test),indent=2))


if __name__=='__main__':
    main()
