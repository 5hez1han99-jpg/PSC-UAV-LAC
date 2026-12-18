"""Configuration for the 20-slot PPO UAV-MEC experiment."""

from dataclasses import asdict, dataclass, field
from math import dist

import numpy as np

from psc_uav_lac.env import EnvConfig
from psc_uav_lac.ppo_numpy import PPOConfig


def make_env_config() -> EnvConfig:
    """All physical/system parameters used by the simulator.

    The user-count runner overrides UE positions, bandwidth, K and seed.
    Units are SI unless explicitly labeled.
    """
    return EnvConfig(
        # ---------- Time and topology ----------
        k_users=5,
        n_slots=20,
        slot_duration=0.5,  # seconds

        # ---------- UAV trajectory reference and flight constraints ----------
        area_x=200.0,  # east-west length, m
        area_y=130.0,  # north-south length, m
        uav_altitude=60.0,  # fixed H, m
        # Positions in metres relative to the lower-left corner of the corridor.
        uav_start=(40.0, 110.0),  # q_U^ini, m
        uav_goal=(180.0, 30.0),  # q_U^des, m
        max_uav_speed=22.0,  # m/s
        max_uav_acceleration=5.0,  # m/s^2
        max_uav_deviation=22.0,  # m, lateral displacement limit

        # ---------- BS and ground-device positions ----------
        # Remote high-capacity BS outside the LAC service area.  Its longer
        # wireless link trades channel quality for the strongest computation.
        bs_position=(280.0, 170.0),  # m, ground cloud server (CS)
        gd_positions=(
            (20.0, 22.0),
            (45.0, 76.0),
            (80.0, 48.0),
            (60.0, 32.0),
            (143.0, 20.0),
        ),

        # ---------- Task arrivals ----------
        d_min=0.55e6,  # bits/user/slot
        d_max=1.25e6,  # bits/user/slot

        # ---------- Wireless communication ----------
        bandwidth=4e6,  # total uplink bandwidth, Hz
        # The user-count runner retains total bandwidth=2.6 MHz, so each
        # RB is 2.6e6/(2*8) Hz across the BS and UAV bands.
        n_rbs=8,  # RBs on each of the BS and UAV bands
        g0=1e-4,  # reference power gain at 1 m
        rician_factor=10.0,  # kappa, linear scale
        noise_psd=3.9810717055e-21,  # W/Hz, -174 dBm/Hz
        p_max=0.2,  # W/user/link

        # ---------- Computing ----------
        cycles_per_bit=800.0,
        gd_frequency=1.2e9,  # Hz
        bs_frequency=14e9,  # Hz; strongest, with a smaller BS/UAV capability gap
        uav_frequency=12e9,  # Hz; mobile edge node, stronger than ground devices
        kappa_gd=1e-28,
        kappa_bs=0.2e-28,
        kappa_uav=0.8e-28,
        eta_bs_min=0.08,
        eta_uav_min=0.08,

        # ---------- Semantic compression ----------
        rho_min=0.30,
        compression_boundary=0.65,
        compression_slope_high=-0.15,
        compression_intercept_high=0.18,
        compression_slope_low=-0.45,
        compression_intercept_low=0.375,

        # ---------- Reward/constraint scaling ----------
        # D/E is in bit/J: 1e-6 expresses the positive reward in Mbit/J.
        reward_scale=1e-6,
        timeout_penalty=10.5,  # fixed cost; max 210 per 20-slot episode
        inactive_rb_score=-0.15,
        seed=42,
    )


@dataclass
class DQNConfig:
    hidden_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    # DQNO selects one of five templates for the whole slot. RAS is independent.
    action_count: int = 5
    # Partial offloading keeps this fraction of every task on the device and
    # splits the remainder evenly between the BS and UAV.
    partial_local_share: float = 0.20
    # Shared compression ratio for the partial and near-full templates.
    full_offload_rho: float = 0.50
    replay_capacity: int = 30000
    batch_size: int = 64
    replay_warmup: int = 256
    update_interval_steps: int = 4
    target_update_interval_steps: int = 500
    epsilon_min: float = 0.05
    epsilon_decay_fraction: float = 0.80


@dataclass
class ExperimentConfig:
    model_version: str = "psc_uav_final_model_ppo_v11_per_user_slot_ee_deadline_energy"
    use_physics_prior: bool = False
    num_episodes: int = 10000
    seed: int = 42
    rollout_steps: int = 200       # 10 complete episodes per PPO update
    eval_interval: int = 100
    eval_episodes: int = 10
    baseline_eval_episodes: int = 100
    plot_interval: int = 200
    moving_average_window: int = 50
    # User-count sweep: only this ordered prefix changes between K=3,...,8.
    user_count_bandwidth: float = 2.6e6
    user_count_user_pool: tuple = (
        (118.0, 55.0), (143.0, 20.0), (100.0, 28.0), (80.0, 48.0),
        (45.0, 76.0), (60.0, 32.0), (30.0, 50.0), (20.0, 22.0),
    )
    env: EnvConfig = field(default_factory=make_env_config)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    ppo: PPOConfig = field(
        default_factory=lambda: PPOConfig(
            hidden_size=128,
            gamma=0.99,
            gae_lambda=0.95,
            clip_ratio=0.20,
            actor_lr=6e-4,  # Generic default. The reference comparison uses --actor_lr 1e-4.
            critic_lr=8e-4,
            train_epochs=10,
            minibatch_size=128,
            max_grad_norm=0.5,
            target_kl=0.5,
            initial_log_std=0.4700036292,
            final_log_std=-1.897119985,
            # Retain the baseline exploration schedule:
            # 8000 episodes of annealing, then 2000 at low noise in a 10000-
            # episode run.
            exploration_decay_episodes=8000,
            seed=43,
        )
    )

    def to_dict(self):
        return asdict(self)

    def validate(self) -> None:
        c = self.env
        if c.k_users <= 0 or c.n_slots < 2 or c.slot_duration <= 0:
            raise ValueError("k_users must be positive and n_slots must be at least 2")
        if len(c.gd_positions) != c.k_users:
            raise ValueError("len(gd_positions) must equal k_users")
        if min(c.area_x, c.area_y, c.uav_altitude) <= 0:
            raise ValueError("area dimensions and UAV altitude must be positive")
        for name, point in [("uav_start", c.uav_start), ("uav_goal", c.uav_goal)]:
            if not (0 <= point[0] <= c.area_x and 0 <= point[1] <= c.area_y):
                raise ValueError(f"{name} must lie inside the LAC region")
        direct_distance = dist(c.uav_start, c.uav_goal)
        reachable_distance = c.max_uav_speed * c.slot_duration * (c.n_slots - 1)
        if direct_distance > reachable_distance:
            raise ValueError("UAV goal is unreachable within the configured horizon and speed")
        if c.max_uav_acceleration <= 0 or c.max_uav_deviation <= 0:
            raise ValueError("UAV acceleration and trajectory deviation must be positive")
        if not (0 < c.d_min <= c.d_max and c.bandwidth > 0 and c.n_rbs > 0 and c.p_max > 0):
            raise ValueError("invalid task or radio parameters")
        if min(c.gd_frequency, c.bs_frequency, c.uav_frequency, c.cycles_per_bit) <= 0:
            raise ValueError("computing parameters must be positive")
        if not (c.bs_frequency > c.uav_frequency > c.gd_frequency):
            raise ValueError("compute hierarchy must satisfy BS > UAV > ground device")
        gd = np.asarray(c.gd_positions, dtype=float)
        sweep_gd = np.asarray(self.user_count_user_pool, dtype=float)
        if sweep_gd.ndim != 2 or sweep_gd.shape[1] != 2:
            raise ValueError("user_count_user_pool must contain 2-D positions")
        if np.any(sweep_gd < 0) or np.any(
            sweep_gd > np.asarray([c.area_x, c.area_y])
        ):
            raise ValueError("user-count sweep positions must lie inside the LAC")
        bs = np.asarray(c.bs_position, dtype=float)
        reference = np.linspace(np.asarray(c.uav_start), np.asarray(c.uav_goal), c.n_slots)
        bs_distances = np.linalg.norm(gd - bs, axis=1)
        closest_uav_distances = np.min(
            np.sqrt(
                np.sum((gd[:, None, :] - reference[None, :, :]) ** 2, axis=2)
                + c.uav_altitude**2
            ),
            axis=1,
        )
        if not np.all(bs_distances > closest_uav_distances):
            raise ValueError("the remote BS must be farther from every user than the UAV route")
        sweep_bs_distances = np.linalg.norm(sweep_gd - bs, axis=1)
        sweep_uav_distances = np.min(
            np.sqrt(
                np.sum(
                    (sweep_gd[:, None, :] - reference[None, :, :]) ** 2,
                    axis=2,
                ) + c.uav_altitude**2
            ),
            axis=1,
        )
        if not np.all(sweep_bs_distances > sweep_uav_distances):
            raise ValueError("the remote BS must be farther from every sweep user")
        if not (0 < c.rho_min <= c.compression_boundary <= 1.0):
            raise ValueError("invalid semantic-compression ratio range")
        if not (0 <= c.eta_bs_min <= 1 and 0 <= c.eta_uav_min <= 1):
            raise ValueError("minimum edge-compute shares must lie in [0, 1]")
        if min(c.kappa_gd, c.kappa_bs, c.kappa_uav, c.noise_psd, c.g0) <= 0:
            raise ValueError("channel and energy coefficients must be positive")
        if c.rician_factor < 0 or c.reward_scale <= 0 or c.timeout_penalty <= 0:
            raise ValueError("invalid channel or reward parameters")
        p = self.ppo
        if (
            p.hidden_size <= 0 or p.actor_lr <= 0 or p.critic_lr <= 0
            or not (0 < p.gamma <= 1) or not (0 <= p.gae_lambda <= 1)
            or not (0 < p.clip_ratio < 1) or p.train_epochs <= 0
            or p.minibatch_size <= 0 or p.max_grad_norm <= 0
            or p.target_kl <= 0 or p.exploration_decay_episodes <= 0
            or p.initial_log_std < p.final_log_std
        ):
            raise ValueError("invalid PPO parameters")
        d = self.dqn
        if (
            d.hidden_size <= 0 or d.learning_rate <= 0
            or not (0 < d.gamma <= 1)
            or d.action_count != 5 or d.replay_capacity <= 0
            or not (0 < d.partial_local_share < 1)
            or not (self.env.rho_min <= d.full_offload_rho <= 1.0)
            or d.batch_size <= 0 or d.replay_warmup < d.batch_size
            or d.update_interval_steps <= 0
            or d.target_update_interval_steps <= 0
            or not (0 <= d.epsilon_min < 1)
            or not (0 < d.epsilon_decay_fraction <= 1)
        ):
            raise ValueError("invalid DQN parameters")
        if self.eval_interval <= 0 or self.plot_interval <= 0:
            raise ValueError("evaluation and plot intervals must be positive")
        if (
            self.num_episodes <= 0 or self.rollout_steps <= 0
            or self.eval_episodes <= 0 or self.baseline_eval_episodes <= 0
            or self.moving_average_window <= 0
            or self.user_count_bandwidth <= 0
            or len(self.user_count_user_pool) < 3
        ):
            raise ValueError("invalid experiment schedule")


config = ExperimentConfig()
config.validate()
