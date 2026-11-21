"""Stage 3 hierarchical tactical self-play environment & PPO runner configurations (plan_ac.md §6)."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from badmintonlab_game.be2e.ball_feeder import EVENTS_CFG_SPAWN_X, EVENTS_CFG_SPAWN_Y, EVENTS_CFG_SPAWN_YAW
from badmintonlab_game.tasks.manager_based.badmintonlab_game.dual_agent_env_cfg import DualAgentBadmintonEnvCfg


@configclass
class Be2eSelfPlayCfg:
    """Knobs for :class:`SelfPlayHierarchicalVecEnv` and :class:`PFSPOpponentPool`."""

    # Macro-step cadence (10 x 20 ms = 5 Hz; jittered to 1..10 at Stage 3 tail for 50 Hz parity)
    macro_steps: int = 10
    macro_steps_min: int = 10
    macro_steps_max: int = 10

    # Tactical reward weights (win/loss dominant; weak shaping strictly capped & annealed)
    win_reward: float = 1.0
    self_fall_penalty: float = -0.15
    fall_height_thresh: float = 0.45
    fall_tilt_rad: float = 1.25
    early_cross_bonus: float = 0.03
    early_cross_cap: int = 3
    early_cross_anneal_iters: int = 100
    action_smooth_coef: float = -0.02
    action_sat_coef: float = -0.002
    action_sat_margin: float = 2.2

    # BWF short-service-line policy training rule (branch: be2e-bwf-serve; HL policy only, LL untouched)
    serve_min_x: float | None = 2.30
    enforce_short_service_line: bool = True
    short_service_line_x: float = 1.98

    # Two-stage warmup (100% hardcoded baseline) -> PFSP self-play progression
    initial_phase: str = "auto"  # "auto" | "warmup" | "selfplay"
    promote_win_rate: float = 0.65
    min_warmup_rallies: int = 30000  # ~15-20 steady iterations at 4,096 courts
    promote_max_serve_fault: float = 0.02
    promote_max_fall_rate: float = 0.05
    promote_min_rally_hits: float = 1.5
    frac_self: float = 0.50
    frac_hist: float = 0.30
    frac_base: float = 0.20
    archive_interval: int = 25
    archive_min_interval: int = 8
    archive_win_rate: float = 0.65
    max_snapshots: int = 20
    pfsp_power: float = 2.0
    pfsp_floor: float = 0.05
    both_sides_selfplay: bool = False  # False keeps fixed num_envs=N_courts across auto warmup->selfplay


@configclass
class T1Be2eSelfPlayEnvCfg(DualAgentBadmintonEnvCfg):
    """Official 1 ms x 20 dual-agent court tuned for Stage 3 tactical self-play with frozen Stage 2 chassis."""

    defer_reset: bool = True
    skip_manager_obs_rew: bool = True
    selfplay: Be2eSelfPlayCfg = Be2eSelfPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 25.0
        # Golden Stage 2 serve/defense-compatible spawn for player_0 and exact 180-deg Z mirror for player_1
        self.events.reset_robot_0_root.params["pose_range"]["x"] = EVENTS_CFG_SPAWN_X
        self.events.reset_robot_0_root.params["pose_range"]["y"] = EVENTS_CFG_SPAWN_Y
        self.events.reset_robot_0_root.params["pose_range"]["yaw"] = EVENTS_CFG_SPAWN_YAW
        self.events.reset_robot_1_root.params["pose_range"]["x"] = (-EVENTS_CFG_SPAWN_X[1], -EVENTS_CFG_SPAWN_X[0])
        self.events.reset_robot_1_root.params["pose_range"]["y"] = (-EVENTS_CFG_SPAWN_Y[1], -EVENTS_CFG_SPAWN_Y[0])
        self.events.reset_robot_1_root.params["pose_range"]["yaw"] = (
            math.pi + EVENTS_CFG_SPAWN_YAW[0],
            math.pi + EVENTS_CFG_SPAWN_YAW[1],
        )
        # Drop unused ground-contact sensors (Stage 3 uses only racket-shuttle sensors; cuts PhysX sensor updates in half)
        self.scene.racket_ground_contact_0 = None
        self.scene.racket_ground_contact_1 = None
        self.rewards.racket_ground = None
        self.player_1_rewards.racket_ground = None
        # Drop non-colliding visual court cuboids in headless training (preserves exact net_collider & net_posts physics)
        for attr in (
            "court_floor",
            "court_baseline_pos",
            "court_baseline_neg",
            "court_doubles_sideline_pos",
            "court_doubles_sideline_neg",
            "court_singles_sideline_pos",
            "court_singles_sideline_neg",
            "court_net_line",
            "court_short_service_pos",
            "court_short_service_neg",
            "court_long_service_pos",
            "court_long_service_neg",
            "court_center_line_pos",
            "court_center_line_neg",
            "net",
        ):
            if hasattr(self.scene, attr):
                delattr(self.scene, attr)
        # Share shuttle physics & visual materials across all cloned courts (unlocks high env counts)
        self.scene.shuttle.spawn.physics_material_path = "/World/PhysicsMaterials/shuttle_sp"
        self.scene.shuttle.spawn.visual_material_path = "/World/Looks/shuttle_sp"
        # Tuned for 98 GB RTX PRO 6000: measured optimal knee at 16,384 dual-robot courts (32,768 robots, ~22 GB VRAM)
        self.scene.num_envs = 16384
        self.sim.physx = sim_utils.PhysxCfg(
            gpu_max_rigid_patch_count=2**24,
            gpu_max_rigid_contact_count=2**25,
            gpu_found_lost_pairs_capacity=2**24,
            gpu_found_lost_aggregate_pairs_capacity=2**25,
            gpu_total_aggregate_pairs_capacity=2**24,
            gpu_collision_stack_size=2**28,
            gpu_heap_capacity=2**28,
        )


@configclass
class Be2eTacticalActorCriticCfg(RslRlPpoActorCriticCfg):
    """Stateless 76 -> 256 -> 256 -> 5 LayerNorm-ELU high-level tactical MLP (plan_ac.md §6.1)."""

    class_name: str = "Be2eActorCritic"
    actor_obs_normalization: bool = False
    critic_obs_normalization: bool = False
    actor_hidden_dims: list[int] = (256, 256)
    critic_hidden_dims: list[int] = (256, 256)
    activation: str = "elu"
    init_noise_std: float = 0.45
    noise_std_type: str = "log"


@configclass
class Be2eTacticalPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Stage 3 tactical PPO (32-step macro-rollout = 6.4 s real duel, gamma=0.985 -> ~13 s horizon)."""

    class_name: str = "Be2ePPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    num_learning_epochs: int = 8
    num_mini_batches: int = 32
    learning_rate: float = 3.0e-4
    critic_learning_rate: float = 5.0e-4
    schedule: str = "adaptive"
    gamma: float = 0.985
    lam: float = 0.95
    desired_kl: float = 0.015
    max_kl: float = 0.04
    min_actor_lr: float = 3.0e-5
    max_actor_lr: float = 6.0e-4
    max_grad_norm: float = 1.0
    critic_unfreeze_ev: float = 0.70
    critic_warmup_max_iterations: int = 0
    critic_unfreeze_patience: int = 2
    actor_warmup_iterations: int = 0


@configclass
class Be2eTacticalPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    logger: str = "console"
    num_steps_per_env = 16
    max_iterations = 600
    save_interval = 25
    experiment_name = "t1_be2e_selfplay"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    clip_actions = None  # decode_tactical_action applies smooth tanh bounds; PPO scores raw Gaussian actions
    policy = Be2eTacticalActorCriticCfg()
    algorithm = Be2eTacticalPPOAlgorithmCfg()
