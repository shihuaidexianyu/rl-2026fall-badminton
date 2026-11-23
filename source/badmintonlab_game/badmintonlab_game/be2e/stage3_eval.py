"""Pure-torch Stage 3 evaluation core (no Isaac Sim), shared by ``scripts/be2e/eval_stage3.py`` and tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .pfsp_pool import MATCH_BASE, MATCH_SELF

if TYPE_CHECKING:
    from .selfplay_env import SelfPlayHierarchicalVecEnv


class DeterministicPolicyShim:
    """Adapter exposing ``act(TensorDict)`` as deterministic inference for self-play evaluation."""

    def __init__(self, actor: torch.nn.Module):
        self.actor = actor

    @torch.no_grad()
    def act(self, obs_td) -> torch.Tensor:
        return self.actor(obs_td["policy"])


@torch.no_grad()
def eval_matchup(
    vec_env: SelfPlayHierarchicalVecEnv,
    hl_actor: torch.nn.Module,
    *,
    mode: str,
    style_id: int,
    macro_steps: int,
    target_rallies: int,
    max_macro_steps: int = 800,
) -> dict[str, float]:
    n = vec_env.court_count
    base = vec_env.unwrapped
    balanced_side = torch.arange(n, device=vec_env.device) % 2
    vec_env.set_macro_steps_range(macro_steps, macro_steps)
    vec_env.pool.auto_promote = False
    vec_env.pool.in_selfplay = mode == "mirror"
    vec_env.set_live_policy(DeterministicPolicyShim(hl_actor))

    # Unbiased full-cohort waves: wait for 100% of wave courts to finish 1 rally and index by env_id
    outcomes_win: list[bool] = []
    outcomes_finished: list[bool] = []
    outcomes_decided: list[bool] = []
    outcomes_timeout: list[bool] = []
    outcomes_hits: list[float] = []
    outcomes_srv_flt: list[bool] = []
    outcomes_srv_contact: list[bool] = []
    outcomes_srv_legal: list[bool] = []
    outcomes_server: list[int] = []
    outcomes_learner_side: list[int] = []
    outcomes_dbl: list[bool] = []
    outcomes_fall: list[bool] = []
    outcomes_learner_fall: list[bool] = []

    while len(outcomes_hits) < target_rallies:
        vec_env.reset()
        vec_env.pool.match_type.fill_(MATCH_SELF if mode == "mirror" else MATCH_BASE)
        vec_env.pool.baseline_style.fill_(style_id)
        vec_env.pool.learner_side.copy_(balanced_side)
        # reset() builds observations from the randomized assignment made by assign_on_reset().
        # The action loop below rebuilds them after these deterministic overrides, including after
        # every automatic mid-wave reset performed by step().
        wave_done = torch.zeros(n, dtype=torch.bool, device=vec_env.device)
        wave_win = [False] * n
        wave_dec = [False] * n
        wave_tout = [False] * n
        wave_hits = [0.0] * n
        wave_srv = [False] * n
        wave_srv_contact = [False] * n
        wave_srv_legal = [False] * n
        wave_server = base.initial_hitter.cpu().tolist()
        wave_learner = balanced_side.cpu().tolist()
        wave_dbl = [False] * n
        wave_fall = [False] * n
        wave_learner_fall = [False] * n

        for _ in range(max_macro_steps):
            vec_env.pool.match_type.fill_(MATCH_SELF if mode == "mirror" else MATCH_BASE)
            vec_env.pool.baseline_style.fill_(style_id)
            vec_env.pool.learner_side.copy_(balanced_side)
            # step() can reset finished courts and randomize their assignment before returning obs_td.
            # Recompute after restoring the deterministic assignment so observation extraction, action
            # routing, and outcome bookkeeping all refer to the same learner side on EVERY macro-step.
            obs_td = vec_env._refresh_hl_obs()
            action = hl_actor(obs_td["policy"])
            obs_td, _, done, extras = vec_env.step(action)
            newly = done.bool() & (~wave_done)
            if newly.any():
                ds = vec_env.last_done_stats
                ds_ids = ds["done_ids"].tolist() if ds else []
                id_to_pos = {cid: pos for pos, cid in enumerate(ds_ids)}
                ids = newly.nonzero(as_tuple=False).squeeze(-1).tolist()
                tout = extras["time_outs"].bool()
                for i in ids:
                    wave_done[i] = True
                    is_dec = not bool(tout[i].item())
                    wave_dec[i] = is_dec
                    wave_tout[i] = not is_dec
                    pos = id_to_pos.get(i, -1)
                    if pos < 0:
                        raise RuntimeError(f"Stage 3: done court {i} is missing from last_done_stats")
                    winner = int(ds["winner"][pos].item())
                    learner_side = int(ds["learner_side"][pos].item())
                    # Rewards also contain shaping and are not a source of match truth. Use the
                    # latched pre-reset winner and opening learner side; timeouts/invalid winners
                    # remain non-wins and are counted in the all-trial denominator below.
                    wave_win[i] = is_dec and winner in (0, 1) and winner == learner_side
                    wave_hits[i] = float(ds["hits"][pos].item())
                    wave_server[i] = int(ds["server"][pos].item())
                    wave_srv_contact[i] = bool(ds["serve_contact"][pos].item())
                    wave_srv_legal[i] = bool(ds["serve_legal"][pos].item())
                    wave_srv[i] = bool(ds["serve_fault"][pos].item())
                    wave_dbl[i] = bool(ds["double_hit"][pos].item())
                    wave_fall[i] = bool(ds["fall"][pos].item())
                    wave_learner_fall[i] = bool(ds["learner_fall"][pos].item())
            if wave_done.all():
                break

        # Courts still active at the budget boundary have not been reset, so their sticky opening-serve
        # and fall events (and current hit count) are exact first-episode facts. Preserve those facts
        # instead of treating every unfinished trial as if nothing had happened.
        for i in (~wave_done).nonzero(as_tuple=False).squeeze(-1).tolist():
            server = wave_server[i]
            learner = wave_learner[i]
            wave_hits[i] = float(base.hit_count[i].sum().item())
            wave_srv_contact[i] = bool(base.serve_contact[i, server].item())
            wave_srv_legal[i] = bool(base.serve_legal[i, server].item())
            wave_srv[i] = bool(base.serve_height_fault[i].item())
            wave_dbl[i] = bool(base.double_hit_fault[i].item())
            wave_fall[i] = bool(vec_env._fall_penalized[i].any().item())
            wave_learner_fall[i] = bool(vec_env._fall_penalized[i, learner].item())

        # Every scheduled first episode contributes exactly one trial, including courts that exhaust
        # max_macro_steps without finishing. Previously only done courts were appended, so an unfinished
        # or early-failed slot disappeared and a later wave could replace it in the acceptance sample.
        done_mask = wave_done.cpu().tolist()
        for i in range(n):
            outcomes_win.append(wave_win[i])
            outcomes_finished.append(done_mask[i])
            outcomes_decided.append(wave_dec[i])
            outcomes_timeout.append(wave_tout[i])
            outcomes_hits.append(wave_hits[i])
            outcomes_srv_flt.append(wave_srv[i])
            outcomes_srv_contact.append(wave_srv_contact[i])
            outcomes_srv_legal.append(wave_srv_legal[i])
            outcomes_server.append(wave_server[i])
            outcomes_learner_side.append(wave_learner[i])
            outcomes_dbl.append(wave_dbl[i])
            outcomes_fall.append(wave_fall[i])
            outcomes_learner_fall.append(wave_learner_fall[i])

    k = min(len(outcomes_hits), target_rallies)
    finished = sum(outcomes_finished[:k])
    decided = sum(outcomes_decided[:k])
    timeouts = sum(outcomes_timeout[:k])
    unfinished = k - finished
    wins = sum(outcomes_win[:k])
    denom = max(k, 1)
    legal_serves = sum(outcomes_srv_legal[:k])
    serve_contacts = sum(outcomes_srv_contact[:k])
    learner_serve_ids = [i for i in range(k) if outcomes_server[i] == outcomes_learner_side[i]]
    learner_serve_n = len(learner_serve_ids)
    learner_legal_serves = sum(outcomes_srv_legal[i] for i in learner_serve_ids)
    return {
        "rallies": k,
        "finished": finished,
        "decided": decided,
        "timeouts": timeouts,
        "unfinished": unfinished,
        "win_rate": wins / denom,
        "decided_win_rate": wins / max(decided, 1),
        "timeout_rate": timeouts / denom,
        "mean_rally_hits": sum(outcomes_hits[:k]) / denom,
        # Both players use the same policy in mirror mode, so the gated metric covers ALL opening
        # serve opportunities. The learner-side-only breakdown is reported separately for baseline
        # matchups, where the opponent is not the learned policy.
        "serve_opportunities": k,
        "serve_contacts": serve_contacts,
        "legal_serves": legal_serves,
        "serve_contact_rate": serve_contacts / denom,
        "serve_legal_rate": legal_serves / denom,
        "serve_high_fault_rate": sum(outcomes_srv_flt[:k]) / denom,
        "learner_serve_opportunities": learner_serve_n,
        "learner_serve_legal_rate": learner_legal_serves / max(learner_serve_n, 1),
        "double_hit_rate": sum(outcomes_dbl[:k]) / denom,
        "any_fall_rate": sum(outcomes_fall[:k]) / denom,
        "learner_fall_rate": sum(outcomes_learner_fall[:k]) / denom,
        "macro_steps": macro_steps,
    }
