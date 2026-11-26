"""Stage 2 (2A / 2B / 2BPolish / 2C) hitting, serve, and full-court executor configurations."""

from __future__ import annotations

from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from .loco_cfg import T1Be2eLocoEnvCfg


@configclass
class Be2eHitTaskCfg:
    """Stage 2A / 2B / 2C task distribution, serve spawn, multi-rally and 2C pool settings (plan_ac.md §5.1)."""

    stage: str = "2a"  # "2a", "2b", "2c"
    # Subtask weights: (loco, serve, receive_single, multi_rally)
    task_weights: tuple[float, float, float, float] = (0.20, 0.20, 0.60, 0.00)
    # 2A / 2B receive feed parameters
    receive_dist_start: float = 0.45
    receive_dist_max: float = 2.80
    receive_dist_step: float = 0.35
    receive_flight_s_2a: tuple[float, float] = (1.10, 1.60)
    receive_flight_s_2b: tuple[float, float] = (0.95, 1.75)
    receive_max_req_speed: float = 2.6
    receive_min_time_margin: float = 0.35
    receive_dist_buckets: tuple[tuple[float, float, float], ...] | None = None
    # Near-body 2A feeds alternate the robot's left / right at random (50/50), at least this far to the side.
    # Without it full_v4_p100 learned to step every ball onto its left and played 100% backhand by iter 500.
    lateral_drill_2a: bool = True
    lateral_drill_min_dist: float = 0.15
    receive_target_bounds: tuple[float, float, float, float] = (-6.2, -0.6, -2.35, 2.35)
    receive_height_2a: tuple[float, float] = (0.85, 1.25)
    receive_height_2b: tuple[float, float] = (0.55, 1.65)
    high_intercept_prob: float = 0.0
    high_intercept_height: tuple[float, float] = (1.65, 1.95)
    jump_smash_drill_prob: float = 0.0
    jump_smash_dist_range: tuple[float, float] = (0.15, 1.05)
    jump_smash_flight_range: tuple[float, float] = (1.05, 1.55)
    approach_z_hi: float = 1.80
    receive_spawn_bounds: tuple[float, float, float, float] = (-5.2, -1.6, -1.8, 1.8)
    receive_yaw_jitter_2a: float = 0.20
    receive_yaw_jitter_2b: float = 0.60
    moving_start_prob_2b: float = 0.30
    moving_prep_s: tuple[float, float] = (0.40, 0.90)
    # Serve spawn around optimized EventsCfg zone + training robustness jitter
    serve_jitter_xy: float = 0.20
    serve_jitter_yaw: float = 0.15
    serve_release_delay_s: float = 0.04
    # Target landing & arc ranges
    target_x_2a: tuple[float, float] = (2.0, 5.0)
    target_y_2a: float = 1.8
    arc_range_2a: tuple[float, float] = (-0.3, 0.5)
    target_x_2b: tuple[float, float] = (0.8, 6.2)
    target_y_2b: float = 2.3
    arc_range_2b: tuple[float, float] = (-1.0, 1.0)
    # Multi-rally settings (2B/2C)
    rally_max_shots: tuple[int, int] = (2, 4)
    rally_recover_s: tuple[float, float] = (0.80, 1.60)
    home_defense_x: tuple[float, float] = (-4.2, -3.0)
    home_defense_y: float = 0.60
    # Minimum post-hit simulation window for anti-suicide check
    post_land_tail_s: float = 0.30
    post_hit_recover_s: float = 1.80
    # 2C stratified real-match shot pool & robustness disturbances
    pool_path: str = ""
    pool_fraction: float = 0.0
    ball_obs_noise_m: float = 0.0
    inflight_push_prob: float = 0.0
    inflight_push_vel: tuple[float, float] = (0.15, 0.35)
    # Fraction of non-serve episodes (HIT_LOCO / HIT_RECEIVE / HIT_RALLY) whose right arm starts
    # in a ready pose instead of hanging. Ready starts split evenly between forehand and backhand guards.
    # HIT_SERVE always resets hanging to match official eval-play, and eval_stage2.py forces 0.0.
    ready_reset_prob: float = 0.70
    ready_reset_noise_rad: float = 0.05


@configclass
class Be2eHitRewardCfg:
    """Clean, orthogonal Stage 2 outcome + placement + chase + biomechanics reward weights."""

    # --- 1. Exploration bridges (2A initial -> linearly annealed to 0 in 2B)
    # Target racket state (episode term "racket_target"), paid as best-so-far progress up to this weight:
    #   position = sweet spot to shuttle, 1 ms substeps, wide 0.95 m + narrow 0.30 m bells;
    #   normal   = angle of the required face (+X forehand, -X backhand; serves the closer face) to the target
    #              normal, wide target_normal_sigma_wide + narrow target_normal_sigma bells (rad);
    #   score    = position x normal, so an approach with the wrong face (through the racket) earns ~1%.
    # Target normal = normalize(v_out - v_in) at the predicted hit point (descending 1.05 m crossing), v_out
    # the slowest drag-exact launch to the commanded landing point among ideal_flight_times (the arc-matching
    # one where an arc reward applies). Identical for a forehand and its mirrored backhand.
    interval_approach: float = 8.0
    interval_approach_active: float = 0.0
    wrong_face_approach: float = 4.0
    interval_approach_sigma: float = 0.30
    interval_approach_sigma_wide: float = 0.95
    target_normal_sigma: float = 0.50
    target_normal_sigma_wide: float = 1.60
    ideal_flight_times: tuple[float, ...] = (0.55, 0.75, 0.95, 1.20, 1.45, 1.75, 2.10)
    contact_bridge_2a: float = 2.5
    out_progress: float = 2.5

    # --- 2. Physical shot outcomes & 40 ms RK4 placement / tempo-arc
    miss: float = -3.0
    contact_sweet: float = 1.0
    contact_frame_2b: float = 0.4
    sweet_half_y: float = 0.05
    sweet_half_z: float = 0.07
    collider_half_y: float = 0.07
    collider_half_z: float = 0.10
    net_cross: float = 2.5
    land_in: float = 4.0  # 0.0 in Stage 2C pure target-tracking mode (Stage 3 decides in/out!)
    land_acc_exp: float = 6.0
    land_acc_lin: float = 0.5
    land_acc_sigma: float = 1.5
    arc_match: float = 2.0
    arc_match_sigma: float = 0.65
    use_tempo_arc: bool = False
    smash_bonus_weight: float = 3.5
    # Contact-coupled airborne high-point smash bonus (25% contact + 75% net-clear; zero early bunny-hop pay)
    airborne_contact_bonus: float = 0.0
    jump_window_s: float = 0.42
    jump_height_hi: float = 1.15

    # --- 3. Rule faults & anti-suicide fall clawback
    fault_penalty: float = -5.0
    serve_warn_z: float = 1.08
    serve_limit_z: float = 1.15
    serve_warn_max: float = 2.0
    fall_2a: float = -3.0
    fall_2b: float = -6.0
    clawback_c_2a: float = 0.3
    clawback_c_2b: float = 1.0
    clawback_window_s: float = 1.5
    clawback_cap: float = 10.0

    # --- 4. Incoming-ball chase & forehand/backhand binding (same rules in 2A/2B/2C, mirror-symmetric)
    # Chase: telescoping progress toward the predicted intercept itself, no lateral stance offset and no
    # facing rule; inside chase_radius_floor the robot picks its own stance and how it turns to run.
    chase_progress_per_m: float = 1.5
    chase_radius_floor: float = 0.35
    chase_vel_weight: float = 0.0
    chase_vel_target: float = 3.4
    chase_vel_radius: float = 0.65
    chase_turn_boost: float = 0.0
    chase_turn_radius: float = 1.05
    forehand_y_bias: float = 0.0  # right side (ball_y <= root_y) -> forehand (+X); left side -> backhand (-X)
    # The required racket face comes from the side latched when the ball is fed, not from where the robot
    # lets it arrive. Judging by the contact side let the policy step every ball onto its left and play
    # backhand only. Inside the dead zone (|y_h| < side_dead_zone_m at the latch) the contact side decides;
    # 0 = strict sign, every receive shot gets exactly one required stroke.
    face_from_latched_side: bool = True
    side_dead_zone_m: float = 0.0
    # Forehand/backhand binding, one definition for every face-dependent reward, penalty and metric:
    #   required stroke = side of the robot (heading frame) the fed ball's intercept lies on, latched once
    #                     at the feed before the robot can move: right -> forehand, left -> backhand.
    #   struck face     = the physical racket face that touched the shuttle (+X forehand, -X backhand),
    #                     from the shuttle's side of the racket plane in the substep before contact.
    # struck face != required stroke -> wrong_face_penalty, no contact / quality / shot reward, episode cannot
    # pass the curriculum. struck face == required stroke -> contact and outcome rewards in full, plus
    # hit quality = hit_center_bonus x centring + hit_normal_bonus x target-normal score.
    # face_aim_max_up_deg only feeds the court-aim telemetry (Stroke/*_aim_ok_rate), not a reward.
    face_aim_max_up_deg: float = 60.0
    wrong_face_reward_scale: float = 0.0
    wrong_face_penalty: float = -3.0
    face_min_align: float = 0.25  # telemetry only: |+X normal . court x| a "forehand/backhand face" needs
    hit_center_bonus: float = 1.5
    hit_normal_bonus: float = 2.0
    ladder_l0_approach: float = 6.0
    ladder_l0_out_progress: float = 2.5

    # --- 5. Causal balance, optional motor power (2BPolish) & lightweight stabilization
    swing_pre_window_s: float = 0.30
    swing_post_low_s: float = 0.15
    swing_post_high_s: float = 0.55
    swing_grav_low: float = 0.50
    swing_grav_high: float = 1.50
    sprint_grav_scale: float = 1.0
    sprint_dist_thresh: float = 0.45
    root_height_band: tuple[float, float] | None = None
    foot_impact_soft: float = 0.0
    foot_impact_bw_thresh: float = 1.85
    head_quiet: float = 0.0
    joint_power: float = 0.0
    joint_power_omega_ref: float = 8.0
    joint_power_neg_scale: float = 0.25
    joint_power_swing_arm_scale: float = 0.15
    joint_power_swing_other_scale: float = 0.50
    joint_power_chase_leg_scale: float = 0.35
    joint_power_idle_mult: float = 1.35
    # Side-conditioned non-swing racket-ready guard maintenance (forehand or BH_GUARD).
    # Strictly gated OFF during serve drop, pre-swing (t_pred_hit < arm_guard_release_s), and
    # post-contact follow-through (dt_hit <= swing_post_high_s).
    arm_guard: float = 1.5
    arm_guard_sigma: float = 0.25
    arm_guard_sigma_wide: float = 1.10
    arm_guard_release_s: float = 0.45


@configclass
class Be2eHitCurriculumCfg:
    """Automatic 2A -> 2B promotion, bridge annealing, and per-env receive-distance expansion."""

    enabled: bool = True
    ema: float = 0.02
    promote_2b_return: float = 0.70
    promote_2b_serve: float = 0.92
    promote_2b_high_fault: float = 0.01
    promote_2b_fall: float = 0.05
    promote_2b_min_shots: int = 20000
    bridge_anneal_steps: int = 7200
    per_env_dist: bool = True
    dist_levels: tuple[float, ...] = (0.45, 0.80, 1.15, 1.50, 1.85, 2.20, 2.55, 2.80)
    expand_return: float = 0.72
    expand_fall: float = 0.05
    expand_min_shots: int = 12000
    # Per-environment 5-stage progressive skill ladder (L0..L4) + anti-forgetting retention replay
    use_skill_ladder: bool = False
    ladder_init_level: int = 0
    ladder_replay_prob: float = 0.25
    ladder_l4_rally_prob: float = 0.70
    ladder_mode: str = "legacy"


@configclass
class T1Be2eHitEnvCfg(T1Be2eLocoEnvCfg):
    """Stage 2 base hitting & serve environment (frozen 217/241 contract, direct PhysX ball collision)."""

    episode_length_s = 10.0
    hit: Be2eHitTaskCfg = Be2eHitTaskCfg()
    hit_rewards: Be2eHitRewardCfg = Be2eHitRewardCfg()
    hit_curriculum: Be2eHitCurriculumCfg = Be2eHitCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Stage 1 trains with the 1.5x PD target overshoot (official eval-play sends unclipped targets);
        # keep it through 2A/2B so the warm-started gait is not clipped before 2C restores it.
        self.action_target_overshoot_scale = 1.5
        self.curriculum.enabled = False
        self.curriculum.start_level = self.curriculum.max_level
        self.loco.subtask_weights = (0.65, 0.35, 0.0)
        self.loco.recoil_env_fraction = 0.0
        # Balance HIT_LOCO episode return to ~1:1 parity with a legal shot under global advantage normalization
        self.rewards.vel_track_narrow = 1.0
        self.rewards.vel_track_wide = 0.4
        self.rewards.vel_track_lin = 0.4
        self.rewards.yaw_track_narrow = 0.3
        self.rewards.yaw_track_wide = 0.1
        self.rewards.feet_air_time = 0.4
        self.rewards.progress_best = 0.8
        self.rewards.goto_pos = 0.5
        self.rewards.stop_speed = 0.6
        self.rewards.stop_ang_vel = 0.4
        self.rewards.hold_tilt = 0.3
        self.rewards.stop_heading = 0.15
        self.rewards.arrive_base = 0.8
        self.rewards.arrive_speed_bonus = 1.2


@configclass
class T1Be2eHit2AEnvCfg(T1Be2eHitEnvCfg):
    """Stage 2A: Near-body icebreaker + official EventsCfg serve (auto-promotes into 2B)."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2a"
        self.hit.task_weights = (0.20, 0.20, 0.60, 0.00)
        self.hit.receive_dist_start = 0.45


@configclass
class T1Be2eHit2BEnvCfg(T1Be2eHitEnvCfg):
    """Stage 2B: Full-court expanding curriculum, placement/arc control, and 2-4 shot continuous rallies."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2b"
        self.hit.task_weights = (0.20, 0.10, 0.38, 0.32)
        self.hit.receive_dist_start = 0.45


@configclass
class T1Be2eHit2AFastEnvCfg(T1Be2eHit2AEnvCfg):
    """Stage 2A fast 500 Hz (2 ms x 10) pretraining (tunnel-free up to 18 m/s; polish final iters at 1 ms)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )


@configclass
class T1Be2eHit2BFastEnvCfg(T1Be2eHit2BEnvCfg):
    """Stage 2B fast 500 Hz (2 ms x 10) pretraining (polish final iters at 1 ms before 2C / Stage 3)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )


@configclass
class T1Be2eHit2BPolishEnvCfg(T1Be2eHit2BEnvCfg):
    """Official 1 ms x 20 Sim2Sim polish + phase-aware motor-power grace fine-tuning (pre-2C / pre-Stage 3)."""

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2b"
        self.hit.receive_dist_start = 2.80
        self.hit_rewards.joint_power = -1.2
        self.hit_rewards.miss = -4.0
        self.hit_rewards.net_cross = 3.0
        self.hit_rewards.land_in = 4.5
        self.hit_curriculum.enabled = False


@configclass
class T1Be2eHit2CEnvCfg(T1Be2eHit2BEnvCfg):
    """Stage 2C Full-Court Pure Target-Tracking Low-Level Executor (1.5x PD overshoot, zero court-line bias).

    Strict hierarchical separation:
      * Low-level executor (Stage 2C) chases unconditionally past singles lines (``miss = 0.0``) and aims
        strictly at the commanded ``(target_x, target_y, shot_arc)`` (``land_in = 0.0``).
      * High-level tactical policy (Stage 3, 6D action with ``intercept_logit``) decides in/out & leave.
    """

    def __post_init__(self):
        super().__post_init__()
        self.hit.stage = "2c"
        self.action_target_overshoot_scale = 1.5
        self.rewards.action_oob = -0.1

        # 12% recovery HIT_LOCO + 8% serve + 80% per-env progressive skill ladder (L0-L3 single shot, L4 multi-rally)
        self.hit.task_weights = (0.12, 0.08, 0.80, 0.00)
        self.loco.subtask_weights = (0.85, 0.15, 0.0)
        self.loco.agile_distance = (2.5, 5.2)
        self.loco.agile_face_travel = False
        self.loco.agile_face_net_prob = 0.75
        self.loco.agile_retarget_prob = 0.15

        # Natural standing + overhead strike envelope (0.55-1.72 m; 100% reachable without dead jump-drill waste!)
        self.hit.receive_dist_start = 1.30
        self.hit.receive_dist_max = 4.50
        self.hit.receive_flight_s_2b = (0.90, 1.95)
        self.hit.receive_height_2b = (0.55, 1.72)
        self.hit.receive_max_req_speed = 2.35
        self.hit.receive_min_time_margin = 0.40
        self.hit.receive_spawn_bounds = (-5.2, -1.6, -1.9, 1.9)
        self.hit.receive_target_bounds = (-6.85, -0.60, -2.85, 2.85)
        self.hit.target_x_2b = (0.8, 6.4)
        self.hit.target_y_2b = 2.45
        self.hit.receive_dist_buckets = None
        self.hit.jump_smash_drill_prob = 0.0
        self.hit.high_intercept_prob = 0.0
        self.hit.approach_z_hi = 2.10
        self.hit.rally_recover_s = (0.70, 1.30)
        # Applied ONLY on graduated L4 envs when use_skill_ladder=True (L0-L3 stay 100% clean & noise-free!)
        self.hit.pool_fraction = 0.20
        self.hit.ball_obs_noise_m = 0.015
        self.hit.inflight_push_prob = 0.20

        # Per-env 5-level progressive skill ladder (L0 forehand/backhand -> L1 precision -> L2 sprint -> L3 corners -> L4 battle)
        # with 25% anti-forgetting retention replay on earlier mastered levels!
        self.hit_curriculum.enabled = True
        self.hit_curriculum.per_env_dist = False
        self.hit_curriculum.use_skill_ladder = True
        self.hit_curriculum.ladder_init_level = 0
        self.hit_curriculum.ladder_replay_prob = 0.25
        self.hit_curriculum.ladder_l4_rally_prob = 0.70

        # 1. Sprint footwork
        self.curriculum.speed_caps = (
            (0.85, 0.55, 0.45),
            (2.0, 1.5, 1.3),
            (4.0, 3.2, 2.6),
        )
        self.rewards.a_brake = 7.0
        self.rewards.subtract_zero_baseline = True
        self.rewards.both_feet_air = 0.0
        self.rewards.feet_air_time = 0.12
        self.rewards.air_time_floor = 0.0
        self.rewards.action_rate_legs_scale = 20.0
        self.rewards.clearance_band = (0.04, 0.30)
        self.rewards.foot_slip = -0.02
        self.rewards.vel_track_narrow = 1.2
        self.rewards.vel_track_wide = 0.6
        self.rewards.vel_track_lin = 2.5
        self.rewards.progress_best = 1.2
        self.rewards.arrive_speed_bonus = 1.5
        self.hit_rewards.chase_progress_per_m = 1.2
        self.hit_rewards.chase_vel_weight = 2.8
        self.hit_rewards.chase_vel_target = 3.4
        # Ball on the robot's right (y_h <= 0) -> forehand (+X face); ball on the left -> backhand (-X face).
        self.hit_rewards.forehand_y_bias = 0.0
        self.hit_rewards.chase_vel_radius = 0.60
        self.hit_rewards.chase_turn_boost = 0.0
        self.hit_rewards.chase_turn_radius = 1.05
        self.hit_rewards.wrong_face_reward_scale = 0.0  # wrong racket face earns ZERO shot upside!
        self.hit_rewards.wrong_face_penalty = -3.0
        self.hit_rewards.ladder_l0_approach = 6.0
        self.hit_rewards.ladder_l0_out_progress = 2.5
        self.hit_rewards.sprint_grav_scale = 0.10
        self.hit_rewards.sprint_dist_thresh = 0.45

        # 2. Lean stabilization (zero artificial wattage/torque penalty; hardware limits only)
        self.rewards.root_height = -0.15
        self.hit_rewards.root_height_band = (0.50, 0.68)
        self.hit_rewards.foot_impact_soft = 0.05
        self.hit_rewards.foot_impact_bw_thresh = 2.8
        self.rewards.torque = 0.0
        self.hit_rewards.joint_power = 0.0
        self.hit_rewards.head_quiet = 0.15

        # 3. Outcome-dominant pure target-tracking & tempo-arc (zero jump-smash distraction)
        self.hit_rewards.interval_approach_active = 1.0
        self.hit_rewards.use_tempo_arc = True
        self.hit_rewards.arc_match = 4.0
        self.hit_rewards.smash_bonus_weight = 4.0
        self.hit_rewards.airborne_contact_bonus = 0.0
        self.hit_rewards.jump_window_s = 0.45
        self.hit_rewards.jump_height_hi = 1.15
        self.hit_rewards.miss = 0.0
        self.hit_rewards.contact_sweet = 5.0
        self.hit_rewards.contact_frame_2b = 2.0
        self.hit_rewards.net_cross = 5.0
        self.hit_rewards.land_in = 0.0
        self.hit_rewards.land_acc_exp = 16.0
        self.hit_rewards.land_acc_lin = 0.8
        self.hit_rewards.land_acc_sigma = 1.0
        self.hit_rewards.fall_2b = -8.0
        self.hit_rewards.clawback_cap = 22.0
        self.termination.max_tilt_rad = 1.15


@configclass
class T1Be2eHit2CFastEnvCfg(T1Be2eHit2CEnvCfg):
    """Stage 2C fast 500 Hz (2 ms x 10) full-court executor training (tunnel-free up to 18 m/s; 2.5x faster)."""

    decimation = 10
    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physx=PhysxCfg(gpu_max_rigid_patch_count=2**23, gpu_max_rigid_contact_count=2**24),
    )
