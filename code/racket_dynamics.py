"""Measure shuttle/racket contact in Isaac Lab, without a learned policy.

The driven rig resets a 1000 kg box's velocity each substep on GPU, providing an
almost infinite-mass reference. The optional kinematic rig uses CPU only. The robot rig
uses the original free-base T1, its real racket, delayed PD and torque limits;
robot gravity is disabled for the short airborne contact experiment. In all rigs,
the shuttle geometry/material/drag are taken from the play configuration.

    python code/racket_dynamics.py --rig driven --output /abs/new_directory
    python code/racket_dynamics.py --rig robot --output /abs/new_directory
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import traceback
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
ARM_POSES = {
    0: (0.2, 1.3, 0.0, 0.5),
    1: (0.2, 1.0, -0.6, 0.5),
    2: (-0.5, 0.8, -1.2, 0.0),
    3: (0.8, 1.3, -0.6, 0.5),
}
ARM_JOINTS = ("Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw")


@dataclass
class Case:
    group: str = "center"
    incoming_n: float = 5.0
    racket_n: float = 3.0
    incoming_y: float = 0.0
    incoming_z: float = 0.0
    racket_y: float = 0.0
    offset_y: float = 0.0
    offset_z: float = 0.0
    face: int = 1
    tilt_deg: float = 0.0
    angular_z: float = 0.0
    spin_z: float = 0.0
    repeat: int = 0
    pose_id: int = 0


def cases(suite="full", repeats=3):
    result = []
    if suite == "extras":
        for face, pose, v, u in itertools.product((1, -1), range(4), (2.0, 5.0, 10.0), (0.0, 3.0, 8.0)):
            result.append(Case(group="pose", face=face, pose_id=pose, incoming_n=v, racket_n=u))
        for face, spin in itertools.product((1, -1), (-17.0, -10.0, -5.0, 0.0, 5.0, 10.0, 17.0)):
            result.append(Case(group="spin_resolved", face=face, incoming_y=3.0, spin_z=spin))
        for face, vt, ut in itertools.product((1, -1), (0.0, 3.0, 8.0), (-5.0, 0.0, 5.0)):
            result.append(Case(group="tangent_motion", face=face, incoming_y=vt, racket_y=ut))
    elif suite == "boundary":
        for face, v in itertools.product((1, -1), (0.1, 0.25, 0.49, 0.5, 0.51, 0.75, 1.0, 1.01, 1.5, 2.0)):
            for u in (-v - 0.5, -v + 0.25, -v + 0.5, 0.0, 1.0, 3.0):
                result.append(Case(group="boundary", face=face, incoming_n=v, racket_n=u))
    elif suite == "pilot":
        for v, u in itertools.product((2.0, 5.0, 10.0), (0.0, 3.0, 8.0)):
            result.append(Case(incoming_n=v, racket_n=u))
        for y in (0.0, 0.05, 0.07, 0.08, 0.09, 0.10):
            result.append(Case(group="position", offset_y=y))
        for t in (2.0, 5.0, 10.0):
            result.append(Case(group="oblique", incoming_y=t))
        result.append(Case(group="miss_control", offset_y=0.3))
    else:
        for face, v, u in itertools.product((1, -1), (1.0, 2.0, 5.0, 10.0, 15.0, 20.0), (-0.5, 0.0, 2.0, 5.0, 10.0)):
            result.append(Case(face=face, incoming_n=v, racket_n=u))
        for face, y, z, setting in itertools.product(
            (1, -1),
            (-0.10, -0.085, -0.07, -0.05, 0.0, 0.05, 0.07, 0.085, 0.10),
            (-0.13, -0.115, -0.10, -0.075, 0.0, 0.075, 0.10, 0.115, 0.13),
            ((3.0, 0.0), (5.0, 3.0), (10.0, 6.0)),
        ):
            result.append(
                Case(group="position", face=face, offset_y=y, offset_z=z, incoming_n=setting[0], racket_n=setting[1])
            )
        for face, v, u, tangent in itertools.product(
            (1, -1),
            (2.0, 5.0, 10.0),
            (0.0, 3.0, 8.0),
            ((-8.0, 0.0), (-3.0, 0.0), (0.0, -8.0), (0.0, 0.0), (0.0, 3.0), (3.0, 0.0), (8.0, 0.0), (3.0, 3.0)),
        ):
            result.append(
                Case(group="oblique", face=face, incoming_n=v, racket_n=u, incoming_y=tangent[0], incoming_z=tangent[1])
            )
        for face, angle, v, u in itertools.product((1, -1), (-40.0, -20.0, 20.0, 40.0), (3.0, 10.0), (0.0, 5.0)):
            result.append(Case(group="tilted", face=face, tilt_deg=angle, incoming_n=v, racket_n=u))
        for face, omega, y in itertools.product((1, -1), (-10.0, 0.0, 10.0), (-0.05, 0.0, 0.05)):
            result.append(Case(group="rotating", face=face, angular_z=omega, offset_y=y))
        for face, spin in itertools.product((1, -1), (-200.0, -100.0, 0.0, 100.0, 200.0)):
            result.append(Case(group="spin", face=face, incoming_y=3.0, spin_z=spin))
        for face, t in itertools.product((1, -1), (0.0, 5.0, 10.0)):
            result.append(Case(group="miss_control", face=face, offset_y=0.3, incoming_y=t))
    return [Case(**{**asdict(case), "repeat": repeat}) for repeat in range(repeats) for case in result]


def flight_step(position, velocity, dt, drag_over_mass, gravity=-9.81):
    """RK4, also usable with negative dt to place a known incoming state upstream."""
    g = torch.zeros_like(velocity)
    g[..., 2] = gravity

    def accel(v):
        return g - drag_over_mass * v.norm(dim=-1, keepdim=True) * v

    a1 = accel(velocity)
    v2 = velocity + 0.5 * dt * a1
    a2 = accel(v2)
    v3 = velocity + 0.5 * dt * a2
    a3 = accel(v3)
    v4 = velocity + dt * a3
    a4 = accel(v4)
    return (position + dt * (velocity + 2 * v2 + 2 * v3 + v4) / 6, velocity + dt * (a1 + 2 * a2 + 2 * a3 + a4) / 6)


def geometry():
    root = ET.parse(REPO / "robots/T1/T1_23dof.urdf").getroot()
    racket = root.find("link[@name='racket_link']")
    collision = racket.find("collision")
    size = [float(x) for x in collision.find("geometry/box").get("size").split()]
    center = [float(x) for x in collision.find("origin").get("xyz").split()]
    sweet = [float(x) for x in root.find("joint[@name='racket_to_sweet_spot']/origin").get("xyz").split()]
    if center != sweet:
        raise ValueError("Experiment expects the sweet marker at the collision-box center")
    return {
        "box_size_m": size,
        "center_in_racket_link_m": center,
        "racket_link_mass_kg": float(racket.find("inertial/mass").get("value")),
    }


class Bench:
    def __init__(self, args):
        import isaaclab.sim as sim_utils
        from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentSceneCfg
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils import configclass

        self.args = args
        self.n = args.batch_size
        self.dt = args.dt
        if args.rig == "robot":
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env import DualAgentBadmintonEnv
            from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import (
                DualAgentBadmintonEnvCfg,
            )

            cfg = DualAgentBadmintonEnvCfg()
            cfg.scene.num_envs = self.n
            cfg.scene.env_spacing = 5.0
            cfg.sim.dt = self.dt
            cfg.sim.device = args.device
            cfg.sim.render_interval = 20
            cfg.scene.robot_0.spawn.rigid_props.disable_gravity = True
            # Keep the configured 10-40 ms delay when checking a different physics dt.
            for actuator_cfg in cfg.scene.robot_0.actuators.values():
                if hasattr(actuator_cfg, "min_delay"):
                    actuator_cfg.min_delay = round(actuator_cfg.min_delay * 0.001 / self.dt)
                    actuator_cfg.max_delay = round(actuator_cfg.max_delay * 0.001 / self.dt)
            cfg.scene.racket_contact_0.track_contact_points = True
            cfg.scene.racket_contact_0.max_contact_data_count_per_prim = 8
            cfg.scene.shuttle.spawn.activate_contact_sensors = True
            self.env = DualAgentBadmintonEnv(cfg)
            self.env.reset(seed=73)
            self.scene, self.sim = self.env.scene, self.env.sim
            self.robot = self.scene["robot_0"]
            self.sweet_id = self.robot.find_bodies("racket_sweet_spot")[0][0]
            self.shuttle = self.scene["shuttle"]
            self.sensor = self.scene["racket_contact_0"]
        else:
            cfg = sim_utils.SimulationCfg(dt=self.dt, device=args.device, render_interval=20)
            self.sim = sim_utils.SimulationContext(cfg)
            dims = tuple(geometry()["box_size_m"])

            @configclass
            class SceneCfg(InteractiveSceneCfg):
                racket = RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/Racket",
                    spawn=sim_utils.CuboidCfg(
                        size=dims,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(
                            kinematic_enabled=args.rig == "kinematic",
                            disable_gravity=True,
                            solver_position_iteration_count=8,
                            solver_velocity_iteration_count=4,
                        ),
                        # Large mass is an effectively prescribed moving wall on GPU.
                        mass_props=sim_utils.MassPropertiesCfg(mass=1000.0 if args.rig == "driven" else 0.09),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        activate_contact_sensors=True,
                        physics_material=sim_utils.RigidBodyMaterialCfg(
                            static_friction=0.2,
                            dynamic_friction=0.15,
                            restitution=0.75,
                            friction_combine_mode="average",
                            restitution_combine_mode="max",
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),
                )
                shuttle = DualAgentSceneCfg().shuttle.replace(prim_path="{ENV_REGEX_NS}/Shuttle")
                contact = ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Racket",
                    update_period=0.0,
                    history_length=0,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Shuttle"],
                    track_contact_points=True,
                    max_contact_data_count_per_prim=8,
                )

            self.scene = InteractiveScene(SceneCfg(num_envs=self.n, env_spacing=5.0))
            self.sim.reset()
            self.racket = self.scene["racket"]
            self.shuttle = self.scene["shuttle"]
            self.sensor = self.scene["contact"]
            self.env = None
        self.device = self.shuttle.device
        self.mass = 0.00519
        self.k = 0.00110
        self.radius = 0.025
        self.half = torch.tensor(geometry()["box_size_m"], device=self.device) * 0.5
        self.all_ids = torch.arange(self.n, device=self.device, dtype=torch.int32)
        self.anchor = self.scene.env_origins + torch.tensor((-3.5, 0.0, 3.0), device=self.device)
        self.actor_material_metadata = self.inspect_materials()

    def inspect_materials(self):
        from pxr import UsdPhysics

        stage = self.sim.stage
        name = "Robot0/racket_link" if self.args.rig == "robot" else "Racket"
        root = stage.GetPrimAtPath("/World/envs/env_0/" + name)
        pending, result = [root], []
        while pending:
            prim = pending.pop()
            pending.extend(prim.GetChildren())
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                result.append(
                    {
                        "prim": str(prim.GetPath()),
                        "type": prim.GetTypeName(),
                        "contact_offset": str(prim.GetAttribute("physxCollision:contactOffset").Get()),
                        "rest_offset": str(prim.GetAttribute("physxCollision:restOffset").Get()),
                    }
                )
        materials = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.MaterialAPI) and "/env_" not in str(prim.GetPath()).replace("/env_0/", "/"):
                mat = UsdPhysics.MaterialAPI(prim)
                materials.append(
                    {
                        "path": str(prim.GetPath()),
                        "static_friction": mat.GetStaticFrictionAttr().Get(),
                        "dynamic_friction": mat.GetDynamicFrictionAttr().Get(),
                        "restitution": mat.GetRestitutionAttr().Get(),
                    }
                )
        return {"colliders": result, "materials": materials}

    def state(self):
        if self.args.rig == "robot":
            r = self.robot.data
            return (
                r.body_pos_w[:, self.sweet_id].clone(),
                r.body_quat_w[:, self.sweet_id].clone(),
                r.body_lin_vel_w[:, self.sweet_id].clone(),
                r.body_ang_vel_w[:, self.sweet_id].clone(),
            )
        r = self.racket.data
        return r.root_pos_w.clone(), r.root_quat_w.clone(), r.root_lin_vel_w.clone(), r.root_ang_vel_w.clone()

    def prepare(self, spec):
        from isaaclab.utils.math import quat_apply, quat_conjugate, quat_from_euler_xyz, quat_mul

        values = {
            key: torch.tensor([getattr(x, key) for x in spec], device=self.device, dtype=torch.float32)
            for key in asdict(spec[0])
            if key not in ("group", "repeat")
        }
        z = torch.zeros(self.n, device=self.device)
        q_hit = quat_from_euler_xyz(z, z, torch.deg2rad(values["tilt_deg"]))
        self.omega = quat_apply(q_hit, torch.stack((z, z, values["angular_z"]), -1))
        self.u = quat_apply(q_hit, torch.stack((values["face"] * values["racket_n"], values["racket_y"], z), -1))
        self.q0 = quat_mul(q_hit, quat_from_euler_xyz(z, z, -values["angular_z"] * self.args.lead_s))
        if self.args.rig == "robot":
            robot = self.robot
            joints = robot.data.default_joint_pos.clone()
            for pose_id, angles in ARM_POSES.items():
                mask = values["pose_id"] == pose_id
                for name, angle in zip(ARM_JOINTS, angles):
                    joints[mask, robot.joint_names.index(name)] = angle
            self.hold_joints = joints
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
            robot.set_joint_position_target(joints)
            robot.set_joint_velocity_target(torch.zeros_like(joints))
            robot.set_joint_effort_target(torch.zeros_like(joints))
            base = robot.data.default_root_state.clone()
            base[:, :3] = self.anchor
            base[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
            base[:, 7:] = 0
            robot.write_root_state_to_sim(base)
            self.scene.write_data_to_sim()
            self.sim.forward()
            self.scene.update(self.dt)
            sweet_p, sweet_q, _, _ = self.state()
            base[:, 3:7] = quat_mul(self.q0, quat_conjugate(sweet_q))
            robot.write_root_state_to_sim(base)
            self.sim.forward()
            self.scene.update(self.dt)
            sweet_p, _, _, _ = self.state()
            base[:, :3] += self.anchor - sweet_p
            robot.write_root_state_to_sim(base)
            self.sim.forward()
            self.scene.update(self.dt)
            sweet_p, _, _, _ = self.state()
            offset = sweet_p - robot.data.root_com_pos_w
            base[:, 7:10] = self.u - torch.linalg.cross(self.omega, offset)
            base[:, 10:13] = self.omega
            robot.write_root_state_to_sim(base)
            other = self.scene["robot_1"].data.default_root_state.clone()
            other[:, :3] = self.anchor + torch.tensor([0.0, 3.0, 0.0], device=self.device)
            self.scene["robot_1"].write_root_state_to_sim(other)
        else:
            state = torch.zeros(self.n, 13, device=self.device)
            state[:, :3] = self.anchor
            state[:, 3:7] = self.q0
            self.racket.write_root_pose_to_sim(state[:, :7])
            if self.args.rig == "driven":
                self.racket.write_root_velocity_to_sim(torch.cat((self.u, self.omega), -1))
        # Backward free flight places the incoming ball at a prescribed future impact point/speed.
        offset = torch.stack(
            (values["face"] * (float(self.half[0]) + self.radius), values["offset_y"], values["offset_z"]), -1
        )
        pos = self.anchor + self.u * self.args.lead_s + quat_apply(q_hit, offset)
        vel = quat_apply(
            q_hit, torch.stack((-values["face"] * values["incoming_n"], values["incoming_y"], values["incoming_z"]), -1)
        )
        for _ in range(12):
            pos, vel = flight_step(pos, vel, -self.args.lead_s / 12, self.k / self.mass)
        separating = values["incoming_n"] + values["racket_n"] <= 0
        pos[separating] += quat_apply(q_hit, torch.stack((0.03 * values["face"], z, z), -1))[separating]
        state = torch.zeros(self.n, 13, device=self.device)
        state[:, :3] = pos
        state[:, 3] = 1.0
        state[:, 7:10] = vel
        state[:, 10:13] = quat_apply(q_hit, torch.stack((z, z, values["spin_z"]), -1))
        self.shuttle.write_root_state_to_sim(state)
        self.scene.reset()
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(self.dt)
        self.values = values

    def run_batch(self, spec):
        from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

        self.prepare(spec)
        device, n = self.device, self.n
        seen = torch.zeros(n, dtype=torch.bool, device=device)
        done = torch.zeros_like(seen)
        prev_contact = torch.zeros_like(seen)
        last = torch.full((n,), -1000, dtype=torch.long, device=device)
        counts = torch.zeros(n, dtype=torch.long, device=device)
        segments = torch.zeros_like(counts)
        first_step = torch.full_like(counts, -1)
        peak = torch.zeros(n, device=device)
        norm_impulse = torch.zeros(n, 3, device=device)
        fields = {
            name: torch.full((n, 3), float("nan"), device=device)
            for name in (
                "v_before",
                "v_after",
                "external_dv",
                "racket_v_before",
                "racket_v_after",
                "face_normal",
                "geometric_normal",
                "ball_local_before",
                "omega_ball_before",
                "omega_ball_after",
                "omega_racket_before",
                "v_contact_after",
                "racket_v_contact_after",
                "contact_external_dv",
            )
        }
        external = torch.zeros(n, 3, device=device)
        total_steps = round(self.args.duration_s / self.dt)
        for step in range(total_steps):
            ball_p = self.shuttle.data.root_pos_w.clone()
            ball_v = self.shuttle.data.root_lin_vel_w.clone()
            ball_w = self.shuttle.data.root_ang_vel_w.clone()
            rp, rq, rv, rw = self.state()
            local = quat_apply_inverse(rq, ball_p - rp)
            closest_local = local.clamp(-self.half, self.half)
            cp = quat_apply(rq, closest_local) + rp
            geom = ball_p - cp
            geom = geom / geom.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            face = quat_apply(
                rq, torch.stack((self.values["face"], torch.zeros(n, device=device), torch.zeros(n, device=device)), -1)
            )
            point_v = rv + torch.linalg.cross(rw, cp - rp)
            accel = -self.k / self.mass * ball_v.norm(dim=-1, keepdim=True) * ball_v
            accel[:, 2] -= 9.81
            force = quat_apply_inverse(self.shuttle.data.root_quat_w, accel * self.mass)
            self.shuttle.permanent_wrench_composer.set_forces_and_torques(
                forces=force[:, None], torques=torch.zeros_like(force)[:, None], is_global=False
            )
            if self.args.rig == "kinematic":
                t = (step + 1) * self.dt
                zeros = torch.zeros(n, device=device)
                q = quat_mul(self.q0, quat_from_euler_xyz(zeros, zeros, self.values["angular_z"] * t))
                target = torch.cat((self.anchor + self.u * t, q[:, [1, 2, 3, 0]]), -1)
                self.racket.root_physx_view.set_kinematic_targets(target, self.all_ids)
            elif self.args.rig == "driven":
                self.racket.write_root_velocity_to_sim(torch.cat((self.u, self.omega), -1))
            else:
                self.robot.set_joint_position_target(self.hold_joints)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            force_normal = self.sensor.data.force_matrix_w.flatten(1, 2).sum(1)
            force_norm = force_normal.norm(dim=-1)
            contact = force_norm > 0.01
            onset = contact & ~seen
            active = (seen | onset) & ~done
            external[active] += accel[active] * self.dt
            for key, value in [
                ("v_before", ball_v),
                ("racket_v_before", point_v),
                ("face_normal", face),
                ("geometric_normal", geom),
                ("ball_local_before", local),
                ("omega_ball_before", ball_w),
                ("omega_racket_before", rw),
            ]:
                fields[key][onset] = value[onset]
            first_step[onset] = step
            seen |= contact
            segments += (contact & ~prev_contact).long()
            counts += contact.long()
            peak = torch.maximum(peak, force_norm)
            norm_impulse += force_normal * self.dt
            last[contact] = step
            finish = seen & ~done & ((step - last) >= 3)
            after_p, after_q, after_v, after_w = self.state()
            after_local = quat_apply_inverse(after_q, self.shuttle.data.root_pos_w - after_p).clamp(
                -self.half, self.half
            )
            after_cp = quat_apply(after_q, after_local) + after_p
            after_point_v = after_v + torch.linalg.cross(after_w, after_cp - after_p)
            fields["v_contact_after"][contact] = self.shuttle.data.root_lin_vel_w[contact]
            fields["racket_v_contact_after"][contact] = after_point_v[contact]
            fields["contact_external_dv"][contact] = external[contact]
            fields["v_after"][finish] = self.shuttle.data.root_lin_vel_w[finish]
            fields["external_dv"][finish] = external[finish]
            fields["racket_v_after"][finish] = after_point_v[finish]
            fields["omega_ball_after"][finish] = self.shuttle.data.root_ang_vel_w[finish]
            done |= finish
            prev_contact = contact
        metrics = {key: value.cpu().numpy() for key, value in fields.items()}
        metrics.update(
            contact=seen.cpu().numpy(),
            complete=done.cpu().numpy(),
            peak_force_N=peak.cpu().numpy(),
            contact_steps=counts.cpu().numpy(),
            contact_segments=segments.cpu().numpy(),
            onset_s=(first_step * self.dt).cpu().numpy(),
            normal_sensor_impulse=norm_impulse.cpu().numpy(),
        )
        records = []
        for i, case in enumerate(spec):
            row = asdict(case)
            row.update({k: v[i].tolist() for k, v in metrics.items()})
            records.append(row)
        return records

    def close(self):
        if self.env is not None:
            self.env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rig", choices=("kinematic", "driven", "robot"), required=True)
    parser.add_argument("--suite", choices=("pilot", "full", "boundary", "extras"), default="full")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--lead-s", type=float, default=0.012)
    parser.add_argument("--duration-s", type=float, default=0.08)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    AppLauncher(headless=True, device=args.device)
    bench = None
    status = 1
    try:
        import importlib.metadata as metadata

        bench = Bench(args)
        spec = cases(args.suite, args.repeats)
        records = []
        with torch.inference_mode():
            for start in range(0, len(spec), args.batch_size):
                chunk = spec[start : start + args.batch_size]
                valid = len(chunk)
                chunk += [chunk[-1]] * (args.batch_size - valid)
                records.extend(bench.run_batch(chunk)[:valid])
                print(
                    f"[measurement] {args.rig} {min(start + valid, len(spec))}/{len(spec)}, "
                    f"contacts {sum(r['contact'] for r in records)}",
                    flush=True,
                )
        meta = {
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "geometry": geometry(),
            "materials": bench.actor_material_metadata,
            "versions": {name: metadata.version(name) for name in ("isaaclab", "isaacsim", "torch")},
            "shuttle": {"mass_kg": bench.mass, "radius_m": bench.radius, "drag_k": bench.k, "gravity_z": -9.81},
            "solver": {
                "type": bench.sim.cfg.physx.solver_type,
                "bounce_threshold_velocity": bench.sim.cfg.physx.bounce_threshold_velocity,
            },
            "driven_racket_mass_kg": 1000.0 if args.rig == "driven" else None,
            "arm_pose_joints": ARM_JOINTS,
            "arm_pose_angles_rad": ARM_POSES,
            "method": "PhysX; precontact v; wait three noncontact substeps after last normal force; subtract applied external acceleration integral; no policy",
            "count": len(records),
        }
        (args.output / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        (args.output / "trials.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2, allow_nan=True) + "\n"
        )
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        if bench is not None:
            try:
                bench.close()
            except BaseException:
                traceback.print_exc()
                status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    # Standalone SimulationContext.stop/Kit teardown can hang in this headless setup.
    # Flush files, then let process exit release the simulator resources.
    os._exit(status)


if __name__ == "__main__":
    main()
