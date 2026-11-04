"""在评测环境里检查自定义 player_cfg：维数、出生点、回合状态、轨迹预测精度、计算耗时。

我方用零动作（站着不动），对手用一个 120 维观测的基线模型负责开球，制造真实的来球。
设计与结果见 doc/09-提交配置设计.md §6。

准备：复制一份 play 分支（不含 .git），把任务目录/player_cfg.py 放到副本的 player0_cfg.py；
测 player 1 一侧时，另复制一份，把 robot_0→robot_1、player_0→player_1、"side": 0→"side": 1
替换后放到 player1_cfg.py。然后让 PYTHONPATH 指向副本：

    export OMNI_KIT_ACCEPT_EULA=YES
    PYTHONPATH=<副本>/source/badmintonlab_game:<副本>/scripts/rsl_rl \\
        .venv/bin/python scripts/rsl_rl/check_player_cfg.py --ours 0 \\
        --opponent logs/rsl_rl/badmintonlab_game/<基线>/exported/policy_7500.pt --out result.json
"""

import argparse
import json
import math
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ours", type=int, choices=(0, 1), required=True)
parser.add_argument("--opponent", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import badmintonlab_game.tasks  # noqa: E402,F401

OURS = args.ours
OPP = 1 - OURS
cfg_mod = importlib.import_module(f"badmintonlab_game.tasks.manager_based.badmintonlab_game.player{OURS}_cfg")
H = cfg_mod._HIT_REF_HEIGHT
LEADS = (0.1, 0.3, 0.5, 1.0)
RING = 200


def quantiles(values):
    if not values:
        return None
    t = torch.tensor(values)
    return {
        "n": len(values),
        "median": round(float(t.median()), 4),
        "p90": round(float(t.quantile(0.9)), 4),
        "max": round(float(t.max()), 4),
    }


@hydra_task_config("BadmintonLab-Game-Play", "")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env = gym.make("BadmintonLab-Game-Play", cfg=env_cfg)
    base = env.unwrapped
    n, dev, pdt = base.num_envs, base.device, base.physics_dt
    ours_key, opp_key = f"player_{OURS}", f"player_{OPP}"

    om = base.observation_manager
    names = om.active_terms[ours_key]
    dims = [d[0] for d in om.group_obs_term_dim[ours_key]]
    offs, o = {}, 0
    for name, d in zip(names, dims):
        offs[name] = (o, o + d)
        o += d
    report = {"ours": OURS, "obs_terms": dict(zip(names, dims)), "obs_dim": o}

    # ---- 每个物理步记录真实的落地点、真实的下降过 1.0 m 处 ----
    events = []
    prev_z = torch.zeros(n, device=dev)
    orig_detect = base._detect_landing

    def detect():
        before = base.shuttle_landed.clone()
        orig_detect()
        local = base._shuttle.data.root_pos_w - base.scene.env_origins
        t = base._sim_step_counter * pdt
        z = local[:, 2]
        newly = base.shuttle_landed & ~before
        crossed = (prev_z > H) & (z <= H)
        for kind, mask in (("land", newly), ("cross", crossed)):
            if bool(mask.any()):
                for e in mask.nonzero().flatten().tolist():
                    events.append((e, kind, t, float(local[e, 0]), float(local[e, 1])))
        prev_z.copy_(z)

    base._detect_landing = detect

    opp_policy = torch.jit.load(args.opponent, map_location=dev).eval()
    obs, _ = env.reset()
    prev_z.copy_((base._shuttle.data.root_pos_w - base.scene.env_origins)[:, 2])

    pred_land = torch.zeros((RING, n, 3), device=dev)  # x, y, 剩余时间（球场局部坐标）
    pred_hit = torch.zeros((RING, n, 3), device=dev)
    rally_start = torch.zeros(n, device=dev)
    last_hit = torch.full((n,), -1.0, device=dev)
    # drop：本回合还没有人击球，球从静止竖直下落；flight：击球之后的飞行
    err = {(k, ph): {L: {"xy": [], "t": []} for L in LEADS} for k in ("land", "cross") for ph in ("drop", "flight")}
    spawn, spawn_world, serve_obs = [], [], []
    flag_mismatch = flag_checks = 0
    after_opp_hit_bad = after_opp_hit_n = 0
    nonfinite = 0
    step_times = []

    def record_reset(ids):
        """回合刚重置后的观测：出生点、开球时的预测值、回合状态是否符合预期。"""
        nonlocal flag_mismatch, flag_checks
        if ids.numel() == 0:
            return
        ob = obs[ours_key][ids]
        a, b = offs["robot_pos_court"]
        spawn.extend(ob[:, a : a + 2].tolist())
        world = base.scene[f"robot_{OURS}"].data.root_pos_w[ids] - base.scene.env_origins[ids]
        spawn_world.extend(world[:, :2].tolist())
        shuttle_x = (base._shuttle.data.root_pos_w[ids, 0] - base.scene.env_origins[ids, 0])
        server = (shuttle_x >= 0).long()  # 球放在 x 负半场就是 player 0 开球
        a, b = offs["turn"]
        flags = ob[:, a:b]
        expect = torch.stack(((server == OURS).float(), torch.ones_like(flags[:, 0])), dim=-1)
        flag_checks += ids.numel()
        flag_mismatch += int((flags != expect).any(dim=-1).sum())
        a, b = offs["shuttle_forecast"]
        mine = server == OURS
        serve_obs.extend(ob[mine, a:b].tolist())

    record_reset(torch.arange(n, device=dev))
    t0 = base._sim_step_counter * pdt

    # 隔帧历史的独立核对：只用观测里“当前帧”那一段，自己记下各步的值，推算 1 步前、5 步前应当是多少
    hist_terms = [t for t in ("joint_pos", "last_action") if t in offs]
    hist_offsets = cfg_mod._HISTORY_OFFSETS
    hist_len = max(hist_offsets) + 1
    ring = {}
    for t in hist_terms:
        a, b = offs[t]
        d = (b - a) // len(hist_offsets)
        ring[t] = (a, d, obs[ours_key][:, a : a + d].unsqueeze(0).repeat(hist_len, 1, 1))
    hist_checks = hist_bad = 0
    hist_max_err = 0.0
    cdt = base.step_dt

    for j in range(1, args.steps + 1):
        t_wall = time.time()
        with torch.inference_mode():
            act_opp = opp_policy(obs[opp_key]).to(device=dev, dtype=torch.float32)
            act_ours = torch.zeros_like(act_opp)
            actions = torch.cat((act_ours, act_opp) if OURS == 0 else (act_opp, act_ours), dim=-1)
            obs, info = env.step(actions)
        torch.cuda.synchronize()
        step_times.append(time.time() - t_wall)
        t_now = base._sim_step_counter * pdt

        ob = obs[ours_key]
        nonfinite += int((~torch.isfinite(ob)).any(dim=-1).sum())
        # 回合状态观测与环境内部状态逐步核对
        a, b = offs["turn"]
        expect = torch.stack(((base.next_hitter == OURS).float(), (base.last_hitter < 0).float()), dim=-1)
        flag_checks += n
        flag_mismatch += int((ob[:, a:b] != expect).any(dim=-1).sum())
        opp_hit = base.just_hit[:, OPP]
        if bool(opp_hit.any()):
            after_opp_hit_n += int(opp_hit.sum())
            after_opp_hit_bad += int(((ob[opp_hit, a] != 1.0) | (ob[opp_hit, a + 1] != 0.0)).sum())

        # 本步的预测（直接调用配置里的预测函数，取球场局部坐标）
        with torch.inference_mode():
            P, VZ = cfg_mod._forecast_trajectory(base)
            hp, ht = cfg_mod._first_crossing(P, VZ, H, True)
            lp, lt = cfg_mod._first_crossing(P, VZ, float(base.cfg.shuttle_landing_detection_height), False)
        r = j % RING
        pred_hit[r] = torch.cat((hp[:, :2], ht.unsqueeze(-1)), dim=-1)
        pred_land[r] = torch.cat((lp[:, :2], lt.unsqueeze(-1)), dim=-1)

        hit_any = base.just_hit.any(dim=1)
        last_hit[hit_any] = t_now

        # 用较早时刻的预测去对照本步发生的真实事件
        for e, kind, T, x, y in events:
            valid_from = max(float(rally_start[e]), float(last_hit[e]))
            phase = "flight" if float(last_hit[e]) >= 0 else "drop"
            for L in LEADS:
                jp = int(math.floor((T - L - t0) / cdt + 1e-6))
                tp = t0 + jp * cdt
                if jp < 1 or jp <= j - RING or tp < valid_from - 1e-9:
                    continue
                src = pred_land if kind == "land" else pred_hit
                px, py, pt = src[jp % RING, e].tolist()
                err[(kind, phase)][L]["xy"].append(math.hypot(px - x, py - y))
                err[(kind, phase)][L]["t"].append(abs(tp + pt - T))
        events.clear()

        resolved = info["rally_resolved"]
        if bool(resolved.any()):
            ids = resolved.nonzero().flatten()
            rally_start[ids] = t_now
            last_hit[ids] = -1.0
            record_reset(ids)

        for t in hist_terms:
            a, d, buf = ring[t]
            cur = ob[:, a : a + d].unsqueeze(0)
            buf = torch.cat((cur, buf[:-1]), dim=0)
            buf = torch.where(resolved.view(1, -1, 1), cur, buf)
            ring[t] = (a, d, buf)
            expect = torch.cat([buf[k] for k in hist_offsets], dim=-1)
            hist_err = (ob[:, a : a + d * len(hist_offsets)] - expect).abs().amax(dim=-1)
            hist_checks += n
            hist_bad += int((hist_err > 1e-5).sum())
            hist_max_err = max(hist_max_err, float(hist_err.max()))

    # 计算耗时：只算预测函数本身
    robot_cfg = SceneEntityCfg(f"robot_{OURS}")
    with torch.inference_mode():
        for _ in range(5):
            cfg_mod.shuttle_forecast(base, robot_cfg, OURS)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            cfg_mod.shuttle_forecast(base, robot_cfg, OURS)
        torch.cuda.synchronize()
    report["forecast_ms_per_call"] = round((time.time() - t0) / 50 * 1000, 2)
    report["env_step_ms_median"] = round(sorted(step_times)[len(step_times) // 2] * 1000, 2)

    st = torch.tensor(spawn)
    sw = torch.tensor(spawn_world)
    report["spawn_canonical_xy"] = {
        "n": len(spawn),
        "x": [round(float(st[:, 0].min()), 3), round(float(st[:, 0].max()), 3)],
        "y": [round(float(st[:, 1].min()), 3), round(float(st[:, 1].max()), 3)],
    }
    report["spawn_world_xy_mean"] = [round(float(sw[:, 0].mean()), 3), round(float(sw[:, 1].mean()), 3)]
    so = torch.tensor(serve_obs)
    report["serve_forecast_mean"] = dict(
        zip(
            ("hit_forward", "hit_left", "hit_time", "land_x", "land_y", "land_time"),
            [round(float(v), 3) for v in so.mean(dim=0)],
        )
    ) | {"n": len(serve_obs)}
    report["turn_flag_mismatch"] = f"{flag_mismatch}/{flag_checks}"
    report["after_opponent_hit_bad"] = f"{after_opp_hit_bad}/{after_opp_hit_n}"
    report["nonfinite_rows"] = nonfinite
    report["history_mismatch"] = f"{hist_bad}/{hist_checks}（最大误差 {hist_max_err:.2e}）"
    report["forecast_error"] = {
        f"{kind}_{phase}": {f"lead_{L}s": {"xy_m": quantiles(v["xy"]), "time_s": quantiles(v["t"])} for L, v in d.items()}
        for (kind, phase), d in err.items()
    }
    text = json.dumps(report, ensure_ascii=False, indent=1)
    print("[check] " + text.replace("\n", "\n[check] "), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
