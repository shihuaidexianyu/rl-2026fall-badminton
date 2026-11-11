"""训练场景：一台 T1（带球拍）、羽毛球、地面、灯光，以及球拍和脚底的接触传感器。"""

import dataclasses

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from .booster import BOOSTER_T1_CFG
from .robot_spawning import spawn_urdf_with_racket_material


def racket_sensor(target):
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot0/racket_link",
        history_length=4,
        track_air_time=False,
        force_threshold=1.0,
        filter_prim_paths_expr=[target],
    )


@configclass
class PipelineSceneCfg(InteractiveSceneCfg):
    # 声明顺序就是 prim 和传感器的创建顺序，与整理前一致
    robot_0 = BOOSTER_T1_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot0",
        spawn=dataclasses.replace(
            BOOSTER_T1_CFG.spawn, merge_fixed_joints=False, func=spawn_urdf_with_racket_material
        ),
    )
    shuttle = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Shuttle",
        spawn=sim_utils.SphereCfg(
            radius=0.025,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), roughness=0.4),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,  # 重力和空气阻力由 env 每个物理步作为外力施加
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.05,
                max_linear_velocity=1000.0,
                max_angular_velocity=1000.0,
                max_depenetration_velocity=1.0,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.00519),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.6,
                dynamic_friction=0.4,
                restitution=0.05,
                friction_combine_mode="average",
                restitution_combine_mode="min",
            ),
            physics_material_path="/World/PhysicsMaterials/shuttle",
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-3.0, 0.0, 1.55)),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    racket_contact_0 = racket_sensor("{ENV_REGEX_NS}/Shuttle")
    racket_ground_contact_0 = racket_sensor("/World/ground/terrain/GroundPlane/CollisionPlane")
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )
    feet_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot0/.*_foot_link", history_length=0, track_air_time=False,
        filter_prim_paths_expr=["/World/ground/terrain/GroundPlane/CollisionPlane"],
    )
