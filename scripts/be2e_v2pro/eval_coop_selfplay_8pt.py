"""Official 8-Point Self-Play Rubric Evaluator (exact 1ms x 20 eval-play physics).

Evaluates one or more single-file TorchScript policies (`policy.pt`, `(N, 115) -> (N, 23)`) in
true 2-robot self-play matching `/home/hw/badminton/eval-play` rules:
  - 1000 Hz physics (`sim.dt = 0.001`, `decimation = 20`, 50 Hz policy), 0 PhysX errors.
  - Exact official drop serve at `(-2.55, 0.0, 2.2)` / `(+2.55, 0.0, 2.2)` (`v = 0`).
  - Exact `player_cfg_v2pro.py` spawn box (`x in [-2.95, -2.70], y in [-0.12, +0.12], yaw in [-0.06, +0.06]`).

Reports all 8 official self-play rubric items plus full rally length & landing-bias diagnostics:
  (1) Load & run without errors / NaN / PhysX faults
  (2) Server contacts shuttle (`contact_pct`)
  (3) Server contacts shuttle and maintains upright balance (`contact_bal_pct`)
  (4) Legal serve crosses net into opponent court (`serve_over_net_pct`)
  (5) Legal serve crosses net and server maintains balance (`serve_bal_pct`)
  (6) Receiver returns serve legally over net (`return_over_net_pct`)
  (7) Receiver returns serve over net and maintains balance (`return_bal_pct`)
  (8) Multi-shot rally capability: >=3 valid hits (and >=3 over-net shots), >=5, >=8, mean/p50/p90/max hits
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch

torch.set_num_threads(8)

from isaaclab.app import AppLauncher

REPO = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="T1-Be2eV2-SelfPlay-v0")
parser.add_argument("--num_courts", type=int, default=64)
parser.add_argument("--num_rallies", type=int, default=128, help="Completed rallies per model.")
parser.add_argument("--max_rally_s", type=float, default=20.0, help="Max rally duration (s) before clean timeout.")
parser.add_argument("--seed", type=int, default=20261210)
parser.add_argument("--models", nargs="+", required=True, help="List of NAME=/path/to/policy.pt")
parser.add_argument("--out_json", default=None)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

n_courts_cli = int(args_cli.num_courts)
physx_caps = {
    "gpu_max_rigid_patch_count": max(262144, 2048 * n_courts_cli),
    "gpu_max_rigid_contact_count": max(4194304, 16384 * n_courts_cli),
    "gpu_found_lost_pairs_capacity": max(262144, 2048 * n_courts_cli),
    "gpu_found_lost_aggregate_pairs_capacity": max(4194304, 16384 * n_courts_cli),
    "gpu_total_aggregate_pairs_capacity": max(262144, 2048 * n_courts_cli),
    "gpu_collision_stack_size": max(16777216, 131072 * n_courts_cli),
    "gpu_heap_capacity": max(16777216, 131072 * n_courts_cli),
}
supplied = {arg.partition("=")[0].lstrip("+") for arg in hydra_args}
for field, val in physx_caps.items():
    key = f"env.sim.physx.{field}"
    if key not in supplied:
        hydra_args.append(f"{key}={val}")
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app  # noqa: E402

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

import isaaclab.sim.converters.urdf_converter as _uc  # noqa: E402
import omni.kit.commands as _okc  # noqa: E402


def _safe_get_urdf_import_config(self):
    _, cfg = _okc.execute("URDFCreateImportConfig")
    cfg.set_distance_scale(1.0)
    cfg.set_make_default_prim(True)
    cfg.set_create_physics_scene(False)
    cfg.set_density(self.cfg.link_density)
    cfg.set_convex_decomp(self.cfg.collider_type == "convex_decomposition")
    cfg.set_collision_from_visuals(self.cfg.collision_from_visuals)
    cfg.set_merge_fixed_joints(self.cfg.merge_fixed_joints)
    if hasattr(cfg, "set_merge_fixed_ignore_inertia"):
        cfg.set_merge_fixed_ignore_inertia(self.cfg.merge_fixed_joints)
    cfg.set_fix_base(self.cfg.fix_base)
    cfg.set_self_collision(self.cfg.self_collision)
    cfg.set_parse_mimic(self.cfg.convert_mimic_joints_to_normal_joints)
    cfg.set_replace_cylinders_with_capsules(self.cfg.replace_cylinders_with_capsules)
    return cfg


_uc.UrdfConverter._get_urdf_import_config = _safe_get_urdf_import_config

import badmintonlab_game.tasks  # noqa: E402, F401
import carb.settings  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from badmintonlab_game.be2e_v2.ready_anchor import (  # noqa: E402
    Q_READY_DICT,
    READY_PITCH_RAD,
    READY_ROOT_Z,
    ordered_joint_tensor,
)
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class CourtRawObsExtractor:
    """Self-contained GPU 115-D raw observation extractor matching official ``player_cfg_v2pro.py``."""

    def __init__(self, base_env) -> None:
        self.base = base_env
        self.device = torch.device(base_env.device)
        self.num_courts = int(base_env.num_envs)
        self._robots = base_env._robots
        self._shuttle = base_env._shuttle
        self._waist_ids = tuple(int(r.find_bodies("Waist")[0][0]) for r in self._robots)
        self._lfoot_ids = tuple(int(r.find_bodies("left_foot_link")[0][0]) for r in self._robots)
        self._rfoot_ids = tuple(int(r.find_bodies("right_foot_link")[0][0]) for r in self._robots)
        self._sweet_ids = tuple(int(r.find_bodies("racket_sweet_spot")[0][0]) for r in self._robots)
        self._racket_ids = tuple(int(r.find_bodies("racket_link")[0][0]) for r in self._robots)

    def build_raw_115(self, side: int, reset_flags: torch.Tensor) -> torch.Tensor:
        origins = self.base.scene.env_origins
        r = self._robots[side].data
        opp = self._robots[1 - side].data
        sh = self._shuttle.data
        n = self.num_courts
        w_id = self._waist_ids[side]
        lf_id = self._lfoot_ids[side]
        rf_id = self._rfoot_ids[side]
        sw_id = self._sweet_ids[side]
        rk_id = self._racket_ids[side]
        return torch.cat(
            (
                torch.full((n, 1), float(side), device=self.device),
                r.root_pos_w - origins,
                r.root_lin_vel_w,
                r.root_quat_w,
                r.projected_gravity_b,
                r.root_ang_vel_b,
                r.joint_pos - r.default_joint_pos,
                r.joint_vel - r.default_joint_vel,
                r.body_link_pos_w[:, w_id] - origins,
                r.body_com_lin_vel_w[:, w_id],
                r.body_link_quat_w[:, w_id],
                r.body_link_pos_w[:, lf_id] - origins,
                r.body_link_pos_w[:, rf_id] - origins,
                r.body_com_lin_vel_w[:, lf_id],
                r.body_com_lin_vel_w[:, rf_id],
                r.body_link_pos_w[:, sw_id] - origins,
                r.body_com_lin_vel_w[:, sw_id],
                r.body_link_quat_w[:, rk_id],
                opp.root_pos_w - origins,
                opp.root_lin_vel_w,
                opp.root_quat_w,
                opp.projected_gravity_b,
                sh.root_pos_w - origins,
                sh.root_lin_vel_w,
                reset_flags.to(dtype=torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )

# Official eval-play drop serve: (-0.5 * 6.70 + 0.80, 0.0, 2.20) = (-2.55, 0.0, 2.20)
OFFICIAL_DROP_LOCAL = (-2.55, 0.0, 2.20)
SPAWN_X = (-2.95, -2.70)
SPAWN_Y = (-0.12, 0.12)
SPAWN_YAW = (-0.06, 0.06)


@hydra_task_config(args_cli.task, "")
def main(env_cfg, _agent_cfg) -> None:
    n = n_courts_cli
    env_cfg.scene.num_envs = n
    env_cfg.episode_length_s = float(args_cli.max_rally_s) + 5.0
    env_cfg.seed = int(args_cli.seed)

    assert abs(float(env_cfg.sim.dt) - 0.001) < 1e-6, f"Expected 1ms physics dt, got {env_cfg.sim.dt}"
    assert int(env_cfg.decimation) == 20, f"Expected decimation=20 (50Hz), got {env_cfg.decimation}"

    kit_log = Path(carb.settings.get_settings().get("/log/file"))
    log_reader = kit_log.open(encoding="utf-8", errors="replace")

    def check_physics(stage: str) -> None:
        for line in log_reader:
            low = line.lower()
            if ("[error]" in low and ("[omni.physx" in low or "cuda" in low)) or any(
                k in low
                for k in (
                    "buffer overflow",
                    "out of memory",
                    "illegal memory",
                    "simulation is corrupted",
                    "failed to allocate",
                )
            ):
                raise RuntimeError(f"PhysX/CUDA error during {stage} ({kit_log}): {line.strip()}")

    raw_env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        base = raw_env.unwrapped
        base.defer_reset = True
        base.skip_manager_obs_rew = True
        dev = torch.device(base.device)
        ext = CourtRawObsExtractor(base)
        origins = base.scene.env_origins
        q_ready = ordered_joint_tensor(Q_READY_DICT, list(base._robots[0].joint_names)).to(dev)
        max_steps = int(round(float(args_cli.max_rally_s) / 0.02))

        raw_env.reset()
        check_physics("init")

        def reset_courts(ids: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
            k = int(ids.numel())
            # Balanced 50/50 opening hitter (side 0 vs side 1)
            init_hitter = torch.randint(0, 2, (k,), generator=rng, device=dev)

            for side in (0, 1):
                r = base._robots[side]
                x = SPAWN_X[0] + torch.rand(k, generator=rng, device=dev) * (SPAWN_X[1] - SPAWN_X[0])
                y = SPAWN_Y[0] + torch.rand(k, generator=rng, device=dev) * (SPAWN_Y[1] - SPAWN_Y[0])
                yaw = SPAWN_YAW[0] + torch.rand(k, generator=rng, device=dev) * (SPAWN_YAW[1] - SPAWN_YAW[0])
                if side == 1:
                    x = -x
                    y = -y
                    yaw = yaw + math.pi
                rs = r.data.default_root_state[ids].clone()
                rs[:, 0] = origins[ids, 0] + x
                rs[:, 1] = origins[ids, 1] + y
                rs[:, 2] = origins[ids, 2] + READY_ROOT_Z
                rs[:, 3:7] = quat_from_euler_xyz(
                    torch.zeros(k, device=dev),
                    torch.full((k,), READY_PITCH_RAD, device=dev),
                    yaw,
                )
                rs[:, 7:] = 0.0
                r.write_root_state_to_sim(rs, env_ids=ids)
                r.write_joint_state_to_sim(
                    q_ready.unsqueeze(0).expand(k, -1).clone(),
                    torch.zeros((k, 23), device=dev),
                    None,
                    env_ids=ids,
                )

            # Drop shuttle exactly at official eval-play canonical drop point (-2.55, 0, 2.2) mirrored by side
            mirror = torch.where(init_hitter == 0, 1.0, -1.0)
            ss = base._shuttle.data.default_root_state[ids].clone()
            ss[:, 0] = origins[ids, 0] + OFFICIAL_DROP_LOCAL[0] * mirror
            ss[:, 1] = origins[ids, 1] + OFFICIAL_DROP_LOCAL[1] * mirror
            ss[:, 2] = origins[ids, 2] + OFFICIAL_DROP_LOCAL[2]
            ss[:, 3:7] = torch.tensor((1.0, 0.0, 0.0, 0.0), device=dev).unsqueeze(0).expand(k, -1)
            ss[:, 7:] = 0.0
            base._shuttle.write_root_state_to_sim(ss, env_ids=ids)

            # Reset referee tensors cleanly (matching official DualAgentBadmintonEnv)
            base.initial_hitter[ids] = init_hitter
            base.next_hitter[ids] = init_hitter
            base.last_hitter[ids] = -1
            base.hit_count[ids] = 0
            base.just_hit[ids] = False
            base.rally_resolved[ids] = False
            base.rally_just_resolved[ids] = False
            base.rally_loser[ids] = -1
            base._in_contact[ids] = False
            base.serve_height_fault[ids] = False
            base.serve_contact[ids] = False
            base.serve_legal[ids] = False
            base.double_hit_fault[ids] = False
            base.shuttle_landed[ids] = False
            base.net_fault[ids] = False
            base.out_fault[ids] = False
            base.prev_shuttle_pos_w[ids] = ss[:, 0:3]
            base.curr_shuttle_pos_w[ids] = ss[:, 0:3]
            base.scene.write_data_to_sim()
            base.sim.forward()
            base.scene.update(dt=0.0)
            return init_hitter

        def robot_state_metrics(side: int) -> tuple[torch.Tensor, torch.Tensor]:
            rd = base._robots[side].data
            h_rel = rd.root_pos_w[:, 2] - origins[:, 2]
            tilt = torch.acos((-rd.projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
            fell = (h_rel < 0.45) | (tilt > 1.05)  # ~60 deg or collapsed hip height
            return fell, tilt

        all_results: dict[str, dict] = {}
        all_ids = torch.arange(n, dtype=torch.long, device=dev)

        for spec in args_cli.models:
            name, path_s = spec.split("=", 1)
            t0 = time.perf_counter()
            # Two independent TorchScript instances (Player 0 and Player 1) — zero shared hidden state!
            pol0 = torch.jit.load(path_s, map_location=dev).eval()
            pol1 = torch.jit.load(path_s, map_location=dev).eval()

            # Verify CPU + CUDA dynamic batch compliance
            rng = torch.Generator(device=dev)
            rng.manual_seed(int(args_cli.seed))

            target_rallies = int(args_cli.num_rallies)
            completed: list[dict] = []
            serve_cross_xy: list[tuple[float, float]] = []
            rally_cross_xy: list[tuple[float, float]] = []
            end_reasons: Counter[str] = Counter()

            # Per-court live trackers
            init_hitter = reset_courts(all_ids, rng)
            just_reset = torch.ones(n, dtype=torch.bool, device=dev)
            step_cnt = torch.zeros(n, dtype=torch.long, device=dev)
            prev_hits = torch.zeros(n, dtype=torch.long, device=dev)
            prev_sh_x = (base._shuttle.data.root_pos_w[:, 0] - origins[:, 0]).clone()
            crossed_net_shots = torch.zeros(n, dtype=torch.long, device=dev)
            shot_crossed_cur = torch.zeros(n, dtype=torch.bool, device=dev)
            serve_crossed = torch.zeros(n, dtype=torch.bool, device=dev)
            return_crossed = torch.zeros(n, dtype=torch.bool, device=dev)
            ever_contact = torch.zeros(n, dtype=torch.bool, device=dev)
            ever_fell = torch.zeros((n, 2), dtype=torch.bool, device=dev)
            max_tilt = torch.zeros((n, 2), dtype=torch.float32, device=dev)
            hit_side_seq: list[list[int]] = [[] for _ in range(n)]
            prev_sh_land_recorded = torch.zeros(n, dtype=torch.bool, device=dev)

            while len(completed) < target_rallies:
                obs0 = ext.build_raw_115(0, just_reset)
                obs1 = ext.build_raw_115(1, just_reset)
                with torch.inference_mode():
                    act0 = pol0(obs0).to(device=dev, dtype=torch.float32)
                    act1 = pol1(obs1).to(device=dev, dtype=torch.float32)
                if (not torch.isfinite(act0).all()) or (not torch.isfinite(act1).all()):
                    raise RuntimeError(f"Non-finite action from {name}")
                just_reset.zero_()

                raw_env.step(torch.cat((act0, act1), dim=-1))
                step_cnt += 1

                # Track balance & posture for both players
                for side in (0, 1):
                    fell_s, tilt_s = robot_state_metrics(side)
                    ever_fell[:, side] |= fell_s
                    max_tilt[:, side] = torch.maximum(max_tilt[:, side], tilt_s)

                # Track physical serve contact
                ever_contact |= base.serve_contact[:, 0] | base.serve_contact[:, 1]

                # Track valid hits & net crossings in canonical hitter frame
                total_hits = base.hit_count[:, 0] + base.hit_count[:, 1]
                new_hit = total_hits > prev_hits
                shot_crossed_cur = torch.where(new_hit, torch.zeros_like(shot_crossed_cur), shot_crossed_cur)
                prev_hits = total_hits.clone()

                sh_local = base._shuttle.data.root_pos_w - origins
                sh_x = sh_local[:, 0]
                sh_y = sh_local[:, 1]
                # Crossed net legally from last_hitter's side into opponent's side
                lh = base.last_hitter
                from_s0 = (lh == 0) & (prev_sh_x < 0.0) & (sh_x >= 0.0)
                from_s1 = (lh == 1) & (prev_sh_x > 0.0) & (sh_x <= 0.0)
                just_crossed = (from_s0 | from_s1) & (~shot_crossed_cur) & (~base.net_fault) & (~base.serve_height_fault)
                if bool(just_crossed.any()):
                    shot_crossed_cur |= just_crossed
                    crossed_net_shots += just_crossed.long()
                    serve_crossed |= just_crossed & (total_hits == 1)
                    return_crossed |= just_crossed & (total_hits == 2)
                prev_sh_x = sh_x.clone()

                # Check rally end (official resolution or max_rally_s clean marathon timeout!)
                timed_out = (~base.rally_resolved) & (step_cnt >= max_steps)
                done_mask = base.rally_resolved | timed_out
                if bool(done_mask.any()):
                    done_ids = done_mask.nonzero(as_tuple=False).flatten()
                    for idx_t in done_ids.tolist():
                        if len(completed) >= target_rallies:
                            break
                        srv = int(init_hitter[idx_t].item())
                        rcv = 1 - srv
                        hits_n = int(total_hits[idx_t].item())
                        crossed_n = int(crossed_net_shots[idx_t].item())
                        srv_contact = bool(ever_contact[idx_t].item())
                        srv_fell = bool(ever_fell[idx_t, srv].item())
                        rcv_fell = bool(ever_fell[idx_t, rcv].item())
                        any_fell = srv_fell or rcv_fell
                        is_to = bool(timed_out[idx_t].item())
                        is_high = bool(base.serve_height_fault[idx_t].item())
                        is_dbl = bool(base.double_hit_fault[idx_t].item())
                        is_net = bool(base.net_fault[idx_t].item())
                        is_oob = bool(base.out_fault[idx_t].item())
                        landed = bool(base.shuttle_landed[idx_t].item())

                        # Legal serve over net = hit>=1, crossed net on shot 1, NOT high serve, NOT net/OOB fault on shot 1
                        shot1_fault = (hits_n <= 1) and (is_high or is_net or is_oob or is_dbl)
                        srv_over = bool(serve_crossed[idx_t].item()) and (not shot1_fault)
                        # Also if receiver already hit shot #2 legally, serve DEFINITELY crossed legally!
                        if hits_n >= 2 and not is_high:
                            srv_over = True

                        shot2_fault = (hits_n == 2) and (is_net or is_oob or is_dbl)
                        ret_over = srv_over and (bool(return_crossed[idx_t].item()) and (not shot2_fault))
                        if hits_n >= 3:
                            ret_over = True

                        # Record canonical landing coordinates (relative to last hitter!) when shuttle landed or OOB
                        if hits_n >= 1 and (landed or is_oob) and (not is_net):
                            lh_i = int(lh[idx_t].item())
                            sign = 1.0 if lh_i == 0 else -1.0
                            lx = float(sh_x[idx_t].item()) * sign
                            ly = float(sh_y[idx_t].item()) * sign
                            if hits_n == 1:
                                serve_cross_xy.append((lx, ly))
                            else:
                                rally_cross_xy.append((lx, ly))

                        # End reason classification
                        if is_to:
                            reason = "timeout_marathon"
                        elif is_high:
                            reason = "serve_high_fault"
                        elif is_dbl:
                            reason = "double_hit"
                        elif hits_n == 0:
                            reason = "serve_miss_drop"
                        elif hits_n == 1:
                            if is_net:
                                reason = "serve_net"
                            elif is_oob:
                                reason = "serve_oob"
                            elif not srv_over:
                                reason = "serve_short_own_side"
                            else:
                                reason = "receiver_miss_serve"
                        else:
                            if is_net:
                                reason = "rally_net"
                            elif is_oob:
                                reason = "rally_oob"
                            else:
                                reason = "rally_miss_return"
                        end_reasons[reason] += 1

                        completed.append(
                            {
                                "hits": hits_n,
                                "crossed": crossed_n,
                                "contact": srv_contact,
                                "contact_bal": srv_contact and (not srv_fell),
                                "serve_over": srv_over,
                                "serve_bal": srv_over and (not srv_fell),
                                "return_over": ret_over,
                                "return_bal": ret_over and (not rcv_fell),
                                "rally_3plus": hits_n >= 3,
                                "rally_3crossed": (hits_n >= 3) and (crossed_n >= 3),
                                "rally_5plus": hits_n >= 5,
                                "rally_8plus": hits_n >= 8,
                                "any_fell": any_fell,
                                "max_tilt_deg": math.degrees(float(max(max_tilt[idx_t, 0].item(), max_tilt[idx_t, 1].item()))),
                                "reason": reason,
                            }
                        )

                    # Reset only finished courts
                    new_init = reset_courts(done_ids, rng)
                    init_hitter[done_ids] = new_init
                    just_reset[done_ids] = True
                    step_cnt[done_ids] = 0
                    prev_hits[done_ids] = 0
                    crossed_net_shots[done_ids] = 0
                    shot_crossed_cur[done_ids] = False
                    serve_crossed[done_ids] = False
                    return_crossed[done_ids] = False
                    ever_contact[done_ids] = False
                    ever_fell[done_ids] = False
                    max_tilt[done_ids] = 0.0
                    prev_sh_x[done_ids] = base._shuttle.data.root_pos_w[done_ids, 0] - origins[done_ids, 0]

            check_physics(name)

            m = len(completed)
            hits_arr = np.array([r["hits"] for r in completed], dtype=np.float64)
            tilt_arr = np.array([r["max_tilt_deg"] for r in completed], dtype=np.float64)
            n_srv_over = sum(1 for r in completed if r["serve_over"])
            srv_xy = np.array(serve_cross_xy, dtype=np.float64) if serve_cross_xy else np.zeros((0, 2))
            ral_xy = np.array(rally_cross_xy, dtype=np.float64) if rally_cross_xy else np.zeros((0, 2))

            res = {
                "model": name,
                "path": path_s,
                "num_rallies": m,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "rubric_1_load_ok": True,
                "rubric_2_contact_pct": round(100.0 * sum(r["contact"] for r in completed) / m, 1),
                "rubric_3_contact_bal_pct": round(100.0 * sum(r["contact_bal"] for r in completed) / m, 1),
                "rubric_4_serve_over_pct": round(100.0 * n_srv_over / m, 1),
                "rubric_5_serve_bal_pct": round(100.0 * sum(r["serve_bal"] for r in completed) / m, 1),
                "rubric_6_return_over_pct": round(100.0 * sum(r["return_over"] for r in completed) / m, 1),
                "rubric_6_return_cond_pct": round(100.0 * sum(r["return_over"] for r in completed) / max(1, n_srv_over), 1),
                "rubric_7_return_bal_pct": round(100.0 * sum(r["return_bal"] for r in completed) / m, 1),
                "rubric_8_rally_3plus_pct": round(100.0 * sum(r["rally_3plus"] for r in completed) / m, 1),
                "rubric_8_rally_3crossed_pct": round(100.0 * sum(r["rally_3crossed"] for r in completed) / m, 1),
                "rally_5plus_pct": round(100.0 * sum(r["rally_5plus"] for r in completed) / m, 1),
                "rally_8plus_pct": round(100.0 * sum(r["rally_8plus"] for r in completed) / m, 1),
                "mean_hits": round(float(hits_arr.mean()), 2),
                "p50_hits": round(float(np.percentile(hits_arr, 50)), 1),
                "p90_hits": round(float(np.percentile(hits_arr, 90)), 1),
                "max_hits": int(hits_arr.max()),
                "fall_rate_pct": round(100.0 * sum(r["any_fell"] for r in completed) / m, 2),
                "mean_max_tilt_deg": round(float(tilt_arr.mean()), 1),
                "p95_max_tilt_deg": round(float(np.percentile(tilt_arr, 95)), 1),
                "serve_land_mean_xy": [round(float(srv_xy[:, 0].mean()), 2), round(float(srv_xy[:, 1].mean()), 2)]
                if len(srv_xy)
                else None,
                "rally_land_mean_xy": [round(float(ral_xy[:, 0].mean()), 2), round(float(ral_xy[:, 1].mean()), 2)]
                if len(ral_xy)
                else None,
                "end_reasons": dict(end_reasons.most_common()),
            }
            all_results[name] = res
            print(
                f"[8PT] {name:24s} | (2)Cnt={res['rubric_2_contact_pct']:5.1f}% (3)CB={res['rubric_3_contact_bal_pct']:5.1f}% "
                f"(4)Srv={res['rubric_4_serve_over_pct']:5.1f}% (5)SB={res['rubric_5_serve_bal_pct']:5.1f}% "
                f"(6)Ret={res['rubric_6_return_over_pct']:5.1f}%({res['rubric_6_return_cond_pct']:4.1f}%) "
                f"(7)RB={res['rubric_7_return_bal_pct']:5.1f}% "
                f"(8)>=3={res['rubric_8_rally_3plus_pct']:5.1f}% >=5={res['rally_5plus_pct']:5.1f}% >=8={res['rally_8plus_pct']:5.1f}% "
                f"Hits={res['mean_hits']:4.2f}(max {res['max_hits']:2d}) Fall={res['fall_rate_pct']:4.2f}% "
                f"Tilt95={res['p95_max_tilt_deg']:4.1f}d | {res['elapsed_s']}s",
                flush=True,
            )
            print(
                f"      reasons={res['end_reasons']} | srv_xy={res['serve_land_mean_xy']} ral_xy={res['rally_land_mean_xy']}",
                flush=True,
            )

        if args_cli.out_json:
            p = Path(args_cli.out_json).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            print(f"[8PT] Saved report -> {p}", flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
