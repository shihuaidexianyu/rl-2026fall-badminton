"""固定首试次逐1ms足部证据；只读设备环形缓冲，终态前锁存。"""
import itertools
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat


class ContactAudit:
    def __init__(self, env, root, history=240):
        self.env, self.history = env, history
        self.sensor = env.scene.sensors['feet_contact']
        self.names = list(self.sensor.body_names)
        if len(self.names) != 2 or set(self.names) != {'left_foot_link', 'right_foot_link'}:
            raise RuntimeError('足部传感器body映射不唯一')
        self.body_ids = [env.robot.find_bodies(name)[0][0] for name in self.names]
        urdf = ET.parse(Path(root) / 'robots/T1/T1_23dof.urdf').getroot()
        corners = []
        for name in self.names:
            collision = urdf.find(f"link[@name='{name}']/collision")
            xyz = [float(v) for v in collision.find('origin').get('xyz').split()]
            rpy = [float(v) for v in collision.find('origin').get('rpy').split()]
            if rpy != [0., 0., 0.]:
                raise RuntimeError('足底碰撞盒旋转变化，不能沿用旧角点')
            half = np.asarray([float(v) for v in collision.find('geometry/box').get('size').split()]) / 2
            corners.append([np.asarray(sign) * half + xyz for sign in itertools.product((-1, 1), repeat=3)])
        self.loaded_geometry = self.inspect_loaded_geometry(corners)
        self.corners = torch.as_tensor(np.asarray(corners), device=env.device, dtype=torch.float)
        self.buffer = {}
        self.count = 0
        self.last_tick = -1
        self.starts = env.trial_id.clone()
        self.records = {}
        self.update = env.scene.update
        self.task_update = env._update_task

        def update(scene, dt):
            self.update(dt=dt)
            if env._sim_step_counter != self.last_tick:
                self.sample()

        def task_update(bound_env):
            result = self.task_update()
            for row_id in ((env.recovery.phase >= 6) & (env.trial_id == self.starts)).nonzero().flatten().cpu().tolist():
                if row_id not in self.records:
                    self.capture(row_id)
            return result

        env.scene.update = types.MethodType(update, env.scene)
        env._update_task = types.MethodType(task_update, env)

    def inspect_loaded_geometry(self, corners):
        """核对已加载USD碰撞体在足link坐标中的边界及全局缩放。"""
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics, Gf
        stage = omni.usd.get_context().get_stage()
        roots = self.env.robot.root_physx_view.prim_paths
        robot = stage.GetPrimAtPath(roots[0])
        if not robot.IsValid():
            raise RuntimeError('无法定位实际机器人USD根prim')
        prims = list(Usd.PrimRange(robot, Usd.TraverseInstanceProxies()))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        records = []
        for index, name in enumerate(self.names):
            feet = [p for p in prims if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(feet) != 1:
                raise RuntimeError('已加载足部刚体映射不唯一:'+name)
            foot = feet[0]
            collision = [p for p in Usd.PrimRange(foot, Usd.TraverseInstanceProxies())
                if p.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False]
            if len(collision) != 1:
                raise RuntimeError('足部实际碰撞体并非唯一box:'+str([str(p.GetPath()) for p in collision]))
            body = collision[0]
            if body.GetTypeName() not in ('Cube', 'Mesh'):
                raise RuntimeError('足部碰撞几何类型不能与URDF盒直接核对:'+body.GetTypeName())
            extent = cache.ComputeRelativeBound(body, foot).ComputeAlignedRange()
            actual = np.asarray([list(extent.GetMin()), list(extent.GetMax())])
            wanted = np.asarray([np.min(corners[index], 0), np.max(corners[index], 0)])
            np.testing.assert_allclose(actual, wanted, atol=5e-5, rtol=0,
                err_msg='实际USD足部碰撞边界与URDF不符')
            transform = UsdGeom.Xformable(foot).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            scale = list(Gf.Transform(transform).GetScale())
            np.testing.assert_allclose(scale, [1., 1., 1.], atol=1e-5, rtol=0,
                err_msg='加载机器人存在非单位缩放')
            if body.GetTypeName() == 'Mesh':
                points = np.asarray(UsdGeom.Mesh(body).GetPointsAttr().Get())
                # 盒网格只能在每轴的两个端点，不接受形状不同但bbox相同的网格。
                for axis in range(3):
                    if len(np.unique(np.round(points[:, axis], decimals=6))) != 2:
                        raise RuntimeError('实际足部Mesh不是盒网格')
            records.append(dict(foot=str(foot.GetPath()), collision=str(body.GetPath()),
                geometry_type=body.GetTypeName(), local_bounds=actual.tolist(), world_scale=scale,
                urdf_local_bounds=wanted.tolist(), verified=True))
        return records

    def sample(self):
        env = self.env
        sensor_force = self.sensor.data.net_forces_w
        direct_force = self.sensor.contact_physx_view.get_net_contact_forces(dt=env.physics_dt).reshape_as(sensor_force)
        link = env.robot.data.body_link_state_w[:, self.body_ids]
        rotation = matrix_from_quat(link[:, :, 3:7])
        world_corners = torch.einsum('nbij,bkj->nbki', rotation, self.corners) + link[:, :, None, :3]
        minimum = world_corners[..., 2].amin(-1)
        root = env.robot.data.root_state_w.clone()
        root[:, :3] -= env.scene.env_origins
        data = dict(sensor_force=sensor_force, direct_force=direct_force, foot_link_state=link,
                    foot_collision_min_z=minimum, root_state=root,
                    sensor_timestamp=self.sensor._timestamp,
                    sensor_timestamp_last_update=self.sensor._timestamp_last_update,
                    physics_tick=torch.full((env.num_envs,), env._sim_step_counter, device=env.device),
                    trial_id=env.trial_id)
        for key, value in data.items():
            if key not in self.buffer:
                self.buffer[key] = torch.empty((self.history, *value.shape), dtype=value.dtype, device=value.device)
            self.buffer[key][self.count % self.history].copy_(value)
        self.count += 1
        self.last_tick = env._sim_step_counter

    def capture(self, row_id):
        length = min(self.count, self.history)
        indices = torch.arange(self.count - length, self.count, device=self.env.device) % self.history
        self.records[row_id] = {key: value[indices, row_id].detach().cpu().numpy().copy()
                                for key, value in self.buffer.items()}

    def finish(self, path):
        import hashlib
        self.env.scene.update = self.update
        self.env._update_task = self.task_update
        arrays = {f'env{row_id}_{key}': value for row_id, record in self.records.items() for key, value in record.items()}
        np.savez_compressed(path, **arrays)
        errors = [float(np.max(np.abs(record['sensor_force'] - record['direct_force']))) for record in self.records.values()]
        return dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    history_physics_ticks=self.history, physics_dt_s=self.env.physics_dt,
                    sensor_body_names=self.names, articulation_body_ids=self.body_ids,
                    sensor_update_period_s=self.sensor.cfg.update_period,
                    geometry='USD collision box bounds verified against URDF, transformed by same-tick body_link pose; ground z=0',
                    loaded_geometry=self.loaded_geometry, loaded_geometry_verified=True,
                    foot_collision_corners_local=self.corners.cpu().tolist(),
                    direct_vs_sensor_max_abs=max(errors, default=0.), captured_ids=sorted(self.records),
                    post_terminal_samples_used=False, diagnostic_only=True)
