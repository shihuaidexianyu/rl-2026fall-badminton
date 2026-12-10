"""Compare the native, earliest or latest intercept anchor on recorded receive shots.

Use eval_2b.py's checkpoint, device and Hydra flags plus --timing and --feeds.
Each invocation runs one condition. Reuse seed and feed order in separate processes.
"""
import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--timing", choices=("native", "early", "late"), required=True)
parser.add_argument("--feeds", type=Path, required=True)
probe, remaining = parser.parse_known_args()
sys.argv[1:] = remaining

import eval_2b as bench
import torch
from badmintonlab_game.be2e_v2.ballistic_solver import predict_multi_height_intercepts
from badmintonlab_game.be2e_v2.obs_2b import INTERCEPT_HEIGHTS_2B


def candidate_windows(ball, velocity, court):
    predictions = predict_multi_height_intercepts(ball, velocity, heights=INTERCEPT_HEIGHTS_2B, steps=125)
    times = torch.stack([p["t_imp"] for p in predictions.values()], dim=1)
    points = torch.stack([p["p_imp"] for p in predictions.values()], dim=1)
    valid = torch.stack([p["reached_target"] for p in predictions.values()], dim=1)
    valid &= (times > 0) & (points[:, :, 0] < 0) & (points[:, :, 0] >= -court.half_length)
    valid &= points[:, :, 1].abs() <= court.singles_half_width
    first = times.masked_fill(~valid, math.inf).argmin(dim=1)
    last = times.masked_fill(~valid, -math.inf).argmax(dim=1)
    return times, points, valid, first, last


def use_locked_anchor(env, choice_mask, xy, deadline):
    refresh = env._refresh_ball_predictions

    def refresh_with_anchor():
        refresh()
        active = choice_mask & env.ball_active & ~env.has_contact & ~env.has_landed & ~env.i_non_strike
        env.intercept_anchor_xy[active] = xy[active]
        env.intercept_t_imp[active] = (deadline[active] - env.clock[active]).clamp_min(0)

    env._refresh_ball_predictions = refresh_with_anchor


def replay(env, actor, feeds):
    n = len(feeds)
    ids = torch.arange(n, device=env.device)

    def feature(name):
        return torch.tensor([f[name] for f in feeds], device=env.device, dtype=torch.float32)

    ball, velocity = feature("ball"), feature("velocity")
    bench._reset_robot_clean(env, feature("receiver_xy"), torch.zeros(n, device=env.device), bench.SUBTASK_2B_RECEIVE)
    env._clear_shot(ids)
    env._launch_shuttle(ids, ball, velocity)
    env.target_landing_court[:] = ball.new_tensor([3.5, 0.0])
    env.shot_arc.zero_()
    env.home_xy[:] = ball.new_tensor([-3.35, 0.0])
    env.required_face[:] = torch.where(feature("delta105_xy")[:, 1] <= 0, bench.RW.FOREHAND, bench.RW.BACKHAND)
    times, points, valid, first, last = candidate_windows(ball, velocity, env.cfg.court)
    index = last if probe.timing == "late" else first
    has_candidate = valid.any(dim=1)
    if probe.timing != "native":
        use_locked_anchor(env, has_candidate, points[ids, index, :2], times[ids, index])
    env._refresh_ball_predictions()
    initial_anchor_t = env.intercept_t_imp.clone()
    env._last_obs_cache = env._compute_obs_idx(None)

    contact_time = ball.new_full((n,), math.nan)
    landing = ball.new_full((n, 2), math.nan)
    fell = torch.zeros(n, dtype=torch.bool, device=env.device)
    steps = torch.arange(env.cfg.decimation, device=env.device)[:, None]
    for _ in range(200):
        already_landed = env.has_landed.clone()
        fell |= bench._step_frozen(env, actor)
        # Mirror Stage 2B's contact adjudication, including the first valid substep.
        path = env._rec["ball_pos"] - env.scene.env_origins.unsqueeze(0)
        before_fall = steps < env.fall_substep
        ground = before_fall & (path[1:, :, 2] <= bench.BS.LANDING_Z)
        first_ground = torch.where(ground, steps, env.cfg.decimation).amin(0)
        if env.contact_new.any():
            force = env.racket_contact.data.force_matrix_w_history.norm(dim=-1).amax(dim=(-1, -2))
            touching = (force.flip(1).T > env.cfg.hit_contact_threshold) & before_fall & (steps <= first_ground)
            first_touch = torch.where(touching, steps, env.cfg.decimation).amin(0)
            mask = env.contact_new
            assert (first_touch[mask] < env.cfg.decimation).all()
            contact_time[mask] = (env.contact_step[mask]-1)*env.step_dt + (first_touch[mask]+1)*env.physics_dt
        landed = ~already_landed & env.has_landed & env.has_contact
        landing[landed] = path[first_ground[landed]+1, ids[landed], :2]

    cols = torch.stack((valid.sum(1), has_candidate, times[ids, first], times[ids, last], initial_anchor_t,
                        contact_time, env.has_contact, env.has_landed_in & ~env.fault, fell,
                        landing[:, 0], landing[:, 1], (landing-env.target_landing_court).norm(dim=1)), dim=1)
    rows = []
    for feed, values in zip(feeds, cols.tolist()):
        count, any_valid, early, late, anchor, hit, contact, legal, fall, x, y, error = values
        row = dict(seed=feed["seed"], court=feed["court"], shot=feed["shot"], reach=feed["reach"],
                   candidates=int(count), earliest_s=early if any_valid else None, latest_s=late if any_valid else None,
                   initial_anchor_s=anchor, hit_s=hit if contact else None, contact=bool(contact), legal=bool(legal),
                   fell=bool(fall), landing_x=x if math.isfinite(x) else None, landing_y=y if math.isfinite(y) else None,
                   landing_error_m=error if math.isfinite(error) else None)
        rows.append(row)
    return rows


@bench.hydra_task_config("T1-Be2eV2-Stage2B-v0", "rsl_rl_cfg_entry_point")
def main(cfg, _agent_cfg):
    args = bench.args_cli
    feeds = json.loads(probe.feeds.read_text())
    if len(feeds) != args.num_envs:
        raise ValueError("Pass one environment per feed")
    actor, dim, meta = bench._load_deterministic_actor_2b(args.checkpoint, torch.device("cpu"))
    cfg.scene.num_envs = len(feeds)
    cfg.seed = args.seed
    cfg.episode_length_s = 20.0
    cfg.stage2a_checkpoint = os.path.abspath(args.stage2a_checkpoint)
    cfg.stage2b_base_checkpoint = meta["stage2b_base_checkpoint"]
    cfg.action_space = dim
    for name in ("upper_residual_scale", "offset_residual_scale", "leg_residual_scale"):
        setattr(cfg, name, meta[name])
    if args.device:
        cfg.sim.device = args.device
    env = bench.gym.make("T1-Be2eV2-Stage2B-v0", cfg=cfg)
    try:
        env.reset()
        rows = replay(env.unwrapped, actor.to(env.unwrapped.device), feeds)
        result = dict(timing=probe.timing, checkpoint=args.checkpoint, feed_bank=str(probe.feeds), seed=args.seed,
                      step_dt=env.unwrapped.step_dt, physics_dt=env.unwrapped.physics_dt, rows=rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, allow_nan=False, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
