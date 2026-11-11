from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from . import actuator
from .actuator import BoosterDelayedPDActuatorCfg

PROJECT_ROOT = Path(__file__).resolve().parents[2]


BOOSTER_T1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        usd_dir=str(PROJECT_ROOT / "tmp" / "usd"),
        fix_base=False,
        asset_path=str(PROJECT_ROOT / "robots" / "T1" / "T1_23dof.urdf"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.70),
        joint_pos={
            ".*_Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.3,
            "Right_Shoulder_Roll": 1.3,
            "Left_Elbow_Yaw": -0.5,
            "Right_Elbow_Yaw": 0.5,
            ".*_Hip_Pitch": -0.2,
            ".*_Knee_Pitch": 0.4,
            ".*_Ankle_Pitch": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Delay bounds preserve 10-40 ms at the environment's 1 ms physics timestep.
        "arms": BoosterDelayedPDActuatorCfg(
            max_delay=40,
            min_delay=10,
            joint_names_expr=[
                ".*_Shoulder_Pitch",
                ".*_Shoulder_Roll",
                ".*_Elbow_Pitch",
                ".*_Elbow_Yaw",
            ],
            booster_joint_cfgs=actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
        ),
        "waist": BoosterDelayedPDActuatorCfg(
            max_delay=40,
            min_delay=10,
            joint_names_expr=["Waist"],
            booster_joint_cfgs=actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
        ),
        "legs": BoosterDelayedPDActuatorCfg(
            max_delay=40,
            min_delay=10,
            joint_names_expr=[
                ".*_Hip_Pitch",
                ".*_Hip_Roll",
                ".*_Hip_Yaw",
                ".*_Knee_Pitch",
            ],
            booster_joint_cfgs={
                ".*_Hip_Pitch": actuator.BoosterJointE8112(natural_freq=4.0, damping_ratio=1.5),
                ".*_Hip_Roll": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
                ".*_Hip_Yaw": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
                ".*_Knee_Pitch": actuator.BoosterJointE8116(natural_freq=4.0, damping_ratio=1.5),
            },
        ),
        "feet": BoosterDelayedPDActuatorCfg(
            max_delay=40,
            min_delay=10,
            joint_names_expr=[
                ".*_Ankle_Pitch",
                ".*_Ankle_Roll",
            ],
            booster_joint_cfgs={
                ".*_Ankle_Pitch": actuator.BoosterT1AnkleParaWrapperCfg(
                    base_joint_cfg=actuator.BoosterJointE4315(),
                    serial_index=0,
                    natural_freq=4.0,
                    damping_ratio=1.5,
                    effort_ratio=(1.7, 0.4),
                    velocity_ratio=(0.6, 1.0),
                    armature_ratio=(2, 0.6),
                    knee_point_velocity_ratio=(1.0, 1.0),
                ),
                ".*_Ankle_Roll": actuator.BoosterT1AnkleParaWrapperCfg(
                    base_joint_cfg=actuator.BoosterJointE4315(),
                    serial_index=1,
                    natural_freq=4.0,
                    damping_ratio=1.5,
                    effort_ratio=(1.7, 0.4),
                    velocity_ratio=(0.6, 1.0),
                    armature_ratio=(2, 0.6),
                    knee_point_velocity_ratio=(1.0, 1.0),
                ),
            },
        ),
        "head": BoosterDelayedPDActuatorCfg(
            max_delay=40,
            min_delay=10,
            joint_names_expr=[".*Head.*"],
            booster_joint_cfgs=actuator.BoosterJointDM4310(natural_freq=4.0, damping_ratio=1.5),
        ),
    },
)

# 动作 1.0 对应的关节目标偏移：0.5 × 力矩上限 / 刚度（按关节名正则给出）
T1_ACTION_SCALE = {}
for cfg in BOOSTER_T1_CFG.actuators.values():
    for name in cfg.joint_names_expr:
        effort = cfg.effort_limit_sim[name] if isinstance(cfg.effort_limit_sim, dict) else cfg.effort_limit_sim
        stiffness = cfg.stiffness[name] if isinstance(cfg.stiffness, dict) else cfg.stiffness
        T1_ACTION_SCALE[name] = 0.5 * effort / stiffness
