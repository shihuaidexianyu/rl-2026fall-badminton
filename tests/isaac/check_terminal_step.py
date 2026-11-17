"""Terminal-step reward and truncation observation of the single-learner environment (doc/21 R1, R2).

Needs the simulator and a GPU, so it is not collected by pytest. Run it by hand:

    python tests/isaac/check_terminal_step.py truncation   # every court times out on its first step
    python tests/isaac/check_terminal_step.py rules        # rallies end by the rules (serves nobody returns)
    python tests/isaac/check_terminal_step.py components   # full reward: its parts add up, ends pay what the rules say
    python tests/isaac/check_terminal_step.py plans        # planner verdicts and walking slack on the feed bank

Exit code 0 only if every check ran and passed; a failed check or any exception gives 1 (with the traceback).
The environment is closed before the process ends (an open environment hangs the shutdown). The script never calls
``app.close()``: that call ends the process with status 0 and drops any exception still in flight.
"""

import sys
import traceback

from isaaclab.app import AppLauncher

SCENARIOS = ("truncation", "rules", "components", "plans")
if len(sys.argv) != 2 or sys.argv[1] not in SCENARIOS:
    sys.exit(f"usage: check_terminal_step.py {'|'.join(SCENARIOS)}")
scenario = sys.argv[1]
sys.argv = sys.argv[:1]
AppLauncher(headless=True)

import torch  # noqa: E402

failures: list[str] = []
checks_run = 0


def check(name, ok, detail=""):
    global checks_run
    checks_run += 1
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


staged = {"ids": [], "paid": 0}


def stage_wins(base):
    """Courts 0-7: the learner has just hit (counter set by hand) and the shuttle drops onto the opponent's half."""
    ids = torch.arange(8, device=base.device)
    state = torch.zeros((8, 13), device=base.device)
    state[:, :3] = torch.tensor((3.0, 0.0, 0.2), device=base.device) + base.scene.env_origins[ids]
    state[:, 3] = 1.0
    state[:, 9] = -3.0
    base._shuttle.write_root_state_to_sim(state, env_ids=ids)
    base.idle_left[ids] = 0
    base.hits_by[ids, 0] = 1
    base.last_hitter[ids] = 0
    base.next_hitter[ids] = 1
    base.prev_shuttle_pos_w[ids] = state[:, :3]
    base.curr_shuttle_pos_w[ids] = state[:, :3]
    staged["ids"] = ids.tolist()


def check_components(base, env, cfg):
    """Every step: the reward is the sum of its parts, and each part is what the rules and the contacts say."""
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.training_env import REWARD_TERMS

    column = {name: i for i, name in enumerate(REWARD_TERMS)}
    gen = torch.Generator(device=base.device).manual_seed(5)
    seen = {name: 0 for name in REWARD_TERMS}
    worst_sum = worst_loss = worst_win = worst_touch = worst_penalty = 0.0
    ends = timeouts = steps_with_log = falls = 0
    log_ok = True
    history = []  # (reward, parts, the log of that step), kept to the end like the runner keeps them for a rollout
    for step_index in range(400):
        if step_index == 200:
            stage_wins(base)
        before_hits = base.hits_by[:, 0].clone()
        action = 0.8 * torch.randn((base.num_envs, 23), device=base.device, generator=gen)
        obs, reward, done, extras = env.step(action)
        terms = base.reward_terms
        worst_sum = max(worst_sum, float((reward - terms.sum(-1)).abs().max()))
        for name in REWARD_TERMS:
            seen[name] += int((terms[:, column[name]] != 0).sum())
        resolved, timeout = extras["rally_resolved"], extras["time_out"]
        ends += int(resolved.sum())
        timeouts += int(timeout.sum())
        falls += int((resolved & base.end_fall).sum())
        # Hits of the learner in this step: the counter was cleared by the reset on courts that ended.
        hits = torch.where(base.end_mask, base.end_hits[:, 0], base.hits_by[:, 0])
        worst_touch = max(
            worst_touch, float((terms[:, column["touch"]] - cfg.hit_reward * (hits - before_hits)).abs().max())
        )
        # Loss: the opponent won by the rules, or a severe fall terminated the rally. Win: a scored learner shot.
        learner_won = base.end_won & resolved
        learner_hit = base.end_hits[:, 0] > 0
        lost = resolved & ~base.end_won
        want_win = cfg.win_reward * (learner_won & learner_hit).float()
        if staged["ids"] and step_index >= 200:
            staged["paid"] += int((terms[staged["ids"], column["win"]] == cfg.win_reward).sum())
        worst_win = max(worst_win, float((terms[:, column["win"]] - want_win).abs().max()))
        lost_with_failure_penalty = lost & ((extras["rally_winner"] == 1) | base.end_fall)
        worst_loss = max(
            worst_loss,
            float((terms[:, column["loss"]] + cfg.loss_reward * lost_with_failure_penalty.float()).abs().max()),
        )
        # Timeouts pay no win or loss and no penalty is skipped: the regularisation parts are never positive.
        worst_penalty = max(worst_penalty, float(terms[:, [column["action_rate"], column["stability"]]].max()))
        log = base.extras["log"]
        steps_with_log += 1
        log_ok &= all(f"Reward/{name}" in log for name in REWARD_TERMS) and "Reward/total" in log
        log_ok &= bool(torch.allclose(log["Reward/total"], reward))
        log_ok &= bool(log["Reward/residual_abs"].max() < 1e-6)
        log_ok &= all(f"Plan/{kind}_plan_ok" in log for kind in ("serve", "feed"))
        history.append((reward.clone(), terms.clone(), dict(log)))
    # The runner holds the log tensors of all 24 steps of a rollout before it averages them: each must still be its own
    # step's value, not the buffer the next step overwrote.
    stale = 0
    for reward_then, terms_then, log_then in history:
        stale += not torch.equal(log_then["Reward/total"], reward_then)
        stale += sum(not torch.equal(log_then[f"Reward/{name}"], terms_then[:, column[name]]) for name in REWARD_TERMS)
    distinct = len({float(reward_then.sum()) for reward_then, _, _ in history})
    check("logged rewards still equal their own step's values after later steps", stale == 0, f"{stale} stale tensors")
    check(
        "the steps differ from one another (the check above is not vacuous)", distinct > 10, f"{distinct} distinct sums"
    )
    check(
        "the mean over all logged steps equals the mean reward of the run",
        abs(
            float(torch.cat([h[2]["Reward/total"] for h in history]).mean())
            - float(torch.cat([h[0] for h in history]).mean())
        )
        < 1e-6,
    )
    check(
        "every staged win (learner hit, shuttle lands on the opponent's half) was paid once",
        staged["paid"] == len(staged["ids"]) == 8,
        f"{staged['paid']} payments for {len(staged['ids'])} staged courts",
    )
    check("reward == sum of its parts on every step", worst_sum < 1e-5, f"max difference {worst_sum:.2e}")
    check("the log carries every part, the total and a zero residual", log_ok and steps_with_log == 400)
    check("touch part == hit_reward x new learner hits", worst_touch < 1e-5, f"max difference {worst_touch:.2e}")
    check("win part is paid exactly when the learner hit and won", worst_win < 1e-5, f"{worst_win:.2e}")
    check(
        "loss part is paid exactly once for a rule loss or a severe fall",
        worst_loss < 1e-5,
        f"{worst_loss:.2e}",
    )
    check("severe-fall endings were inspected", falls > 0, f"{falls} falls")
    check("regularisation parts are never positive", worst_penalty <= 0.0, f"{worst_penalty:.2e}")
    check(
        "rule endings and timeouts both occurred", ends > 0 and timeouts > 0, f"{ends} rule ends, {timeouts} timeouts"
    )
    print("COVERAGE (court-steps with a non-zero part):", seen, flush=True)
    for name in ("touch", "quality"):
        if seen[name] == 0:
            print(f"NOTE no {name} payment happened in this run; that part is checked only against zero", flush=True)


def check_plans(base):
    """Planner verdicts on the feed bank: the reason code explains ``ok``, and the slack is finite where there is a plan."""
    import badmintonlab_game.tasks.manager_based.badmintonlab_game.command_player_cfg as planner

    count = 2000
    position, velocity = base.feed_position[:count], base.feed_velocity[:count]
    drag = float(base.cfg.shuttle_drag_k) / float(base.cfg.shuttle_mass)
    spawn = torch.tensor(planner._SPAWN, device=base.device).expand(count, -1)
    # The learner is side 0, whose canonical frame is the court-local frame the bank is in (feeds come from +x).
    ok, strike, flight, incoming, dv, slack, reason = planner.plan_return(
        position, velocity, spawn, drag, float(base.cfg.gravity_z), False
    )
    codes = {
        name: int((reason == code).sum())
        for name, code in (
            ("ok", planner.PLAN_OK),
            ("unreachable", planner.PLAN_UNREACHABLE),
            ("leaves_court", planner.PLAN_LEAVES),
            ("no_legal_return", planner.PLAN_NO_LEGAL),
            ("speed_outside_course", planner.PLAN_SPEED),
        )
    }
    check("reason is one of the five verdicts for every feed", sum(codes.values()) == count, str(codes))
    check("ok <=> reason == PLAN_OK", bool(((reason == planner.PLAN_OK) == ok).all()))
    check("slack is finite wherever there is a plan", bool(torch.isfinite(slack[ok]).all()))
    negative = float((slack[ok] < 0).float().mean()) if bool(ok.any()) else float("nan")
    print(f"PLANS from the spawn point: {codes}, plans with negative slack: {negative:.1%}", flush=True)
    serve_ok, _, _, serve_incoming, serve_dv, serve_slack, serve_reason = planner.plan_return(
        base._serve_position.expand(count, -1) * 1.0,
        torch.zeros(count, 3, device=base.device),
        spawn,
        drag,
        float(base.cfg.gravity_z),
        True,
    )
    _, serve_speed = planner.command_vector(serve_dv, serve_incoming, "racket")
    check(
        "the official serve drop is plannable from the spawn point",
        bool(serve_ok.all()),
        f"slack {float(serve_slack[0]):.2f} s",
    )
    check(
        "every official serve plan has an executable racket speed",
        bool(((serve_speed >= 1.0) & (serve_speed <= 4.0)).all()),
        f"w={float(serve_speed[0, 0]):.6f} m/s",
    )


def run(wrapper_holder):
    import badmintonlab_game.tasks  # noqa: F401
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.learner_vec_env import LearnerVecEnvWrapper
    from badmintonlab_game.tasks.manager_based.badmintonlab_game.training_env import (
        DualAgentBadmintonTrainEnv,
        DualAgentBadmintonTrainEnvCfg,
    )

    cfg = DualAgentBadmintonTrainEnvCfg()
    cfg.scene.num_envs = 8
    cfg.feed_bank_size = 256
    cfg.seed = 11
    cfg.max_rally_steps = {"truncation": 1, "components": 60}.get(scenario, 1500)
    if scenario == "rules":
        # Leave only the regularisation in the reward, so reward == penalty of the step.
        cfg.win_reward = cfg.loss_reward = cfg.hit_reward = cfg.progress_weight = cfg.quality_weight = (
            cfg.net_reward
        ) = 0.0
    if scenario == "truncation":
        cfg.progress_weight = 0.0
    if scenario in ("components", "plans"):
        cfg.scene.num_envs = 64 if scenario == "components" else 8
        cfg.feed_bank_size = 4000 if scenario == "plans" else 2000
    base = DualAgentBadmintonTrainEnv(cfg)
    wrapper_holder.append(base)
    env = LearnerVecEnvWrapper(base)
    wrapper_holder[0] = env

    seen = []  # (ids, penalty read from the raw buffers at the moment the reset starts)
    original = base._reset_idx

    def tapped(ids):
        idx = torch.as_tensor(ids, dtype=torch.long, device=base.device)
        penalty = base._regularization().clone()
        seen.append((idx.clone(), penalty[idx].clone()))
        return original(ids)

    env.reset()
    base._reset_idx = tapped

    if scenario == "plans":
        check_plans(base)
    elif scenario == "components":
        check_components(base, env, cfg)
    elif scenario == "truncation":
        action = torch.full((8, 23), 0.4, device=base.device)
        obs, reward, done, extras = env.step(action)
        check("a reset was captured", len(seen) > 0)
        ids, penalty = seen[-1]
        check("every court was truncated and reset", ids.numel() == 8 and bool(extras["time_outs"].all()))
        check(
            "reward is the old rally's penalty",
            bool(torch.allclose(reward, penalty, atol=1e-5)) and bool((reward < 0).all()),
            f"reward={[round(x, 4) for x in reward[:3].tolist()]} captured={[round(x, 4) for x in penalty[:3].tolist()]}",
        )
        check(
            "the reset state alone would have given 0",
            bool(base._regularization().abs().max() < 1e-6),
            f"{base._regularization()[:3].tolist()}",
        )
        final = extras["final_obs"]["policy"]
        privileged = extras["final_obs"]["privileged"]
        check("final actor obs has shape (8, 103)", tuple(final.shape) == (8, 103), str(tuple(final.shape)))
        check("final critic suffix has shape (8, 6)", tuple(privileged.shape) == (8, 6), str(tuple(privileged.shape)))
        check(
            "full critic final obs has shape (8, 109)",
            tuple(torch.cat((final, privileged), dim=-1).shape) == (8, 109),
        )
        check("final actor and critic obs are finite", bool(torch.isfinite(final).all() and torch.isfinite(privileged).all()))
        check("the real final ball suffix is not the ball-free zero suffix", bool(privileged.abs().sum() > 0))
        # Observation layout: own 83 = 2+3+3+3+3+23+23+23, so the last 23 own columns are the last action.
        last_action = slice(60, 83)
        old_action = float(final[:, last_action].abs().max())
        new_action = float(obs["policy"][:, last_action].abs().max())
        check(
            "final_obs carries the old rally's last action, the returned obs the new rally's",
            old_action > 0.1 and new_action < 1e-6,
            f"final={old_action:.3f} returned={new_action:.3f}",
        )
    else:
        gen = torch.Generator(device=base.device).manual_seed(0)
        ends, bad, big, post_reset = 0, 0, 0, 0.0
        for _ in range(300):
            action = 0.6 * torch.randn((8, 23), device=base.device, generator=gen)
            before = len(seen)
            obs, reward, done, extras = env.step(action)
            resolved = extras["rally_resolved"]
            if resolved.any():
                post_reset = max(post_reset, float(base._regularization()[resolved].abs().max()))
                captured = len(seen) > before
                ids, penalty = seen[-1] if captured else (None, None)
                for index in resolved.nonzero().flatten().tolist():
                    pos = (ids == index).nonzero().flatten() if captured else []
                    if len(pos) == 0:
                        bad += 1
                        continue
                    ends += 1
                    big += float(penalty[pos[0]]) < -0.05
                    bad += abs(float(reward[index] - penalty[pos[0]])) > 1e-5
            bad += int(not bool(torch.isfinite(reward).all()))
        check("rallies ended by the rules were inspected", ends > 0, f"{ends} ends, {big} with a penalty below -0.05")
        check("reward of every ending step equals the pre-reset penalty", bad == 0, f"mismatches={bad}")
        check("on those courts the post-reset penalty would have been ~0", post_reset < 1e-3, f"max={post_reset:.2e}")


holder: list = []
crashed = False
try:
    run(holder)
except BaseException:  # noqa: BLE001 - report every kind of failure, including KeyboardInterrupt
    crashed = True
    traceback.print_exc()
try:
    if holder:
        holder[0].close()  # the environment goes first: closing the application with it still open hangs
except BaseException:  # noqa: BLE001
    crashed = True
    traceback.print_exc()

ok = not crashed and not failures and checks_run > 0
print(f"RESULT {'OK' if ok else 'FAILED'}: {checks_run} checks, failures={failures}, crashed={crashed}", flush=True)
# No app.close(): it ends the process with status 0 whatever happened before. The interpreter shuts Kit down on exit.
sys.exit(0 if ok else 1)
