"""MDP environment implementing the joint communication-computing-trajectory model."""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(z, -50.0, 50.0))
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass
class EnvConfig:
    """Physical-model parameter schema; concrete values live in ``config.py``."""

    # Topology, fixed-altitude LAC, and horizon
    k_users: int
    n_slots: int
    slot_duration: float
    area_x: float
    area_y: float
    uav_altitude: float
    uav_start: Tuple[float, float]
    uav_goal: Tuple[float, float]
    max_uav_speed: float
    max_uav_acceleration: float
    max_uav_deviation: float
    bs_position: Tuple[float, float]
    gd_positions: Tuple[Tuple[float, float], ...]

    # Arrivals and radio
    d_min: float
    d_max: float
    bandwidth: float
    n_rbs: int
    g0: float
    rician_factor: float
    noise_psd: float
    p_max: float

    # Computing resources and energy coefficients
    cycles_per_bit: float
    gd_frequency: float
    bs_frequency: float
    uav_frequency: float
    kappa_gd: float
    kappa_bs: float
    kappa_uav: float
    eta_bs_min: float
    eta_uav_min: float

    # Piecewise semantic compression
    rho_min: float
    compression_boundary: float
    compression_slope_high: float
    compression_intercept_high: float
    compression_slope_low: float
    compression_intercept_low: float

    # Reward and reproducibility
    reward_scale: float
    timeout_penalty: float
    inactive_rb_score: float
    seed: int


class PSCUAVLACEnv:
    """Finite-horizon simulator with a continuous PPO action interface.

    Binary RB variables are produced by per-RB argmax with a no-allocation
    category. The induced offloading indicator is one exactly when the user owns
    an RB on that band, which removes a redundant binary action without changing
    the feasible task-processing decisions.
    """

    def __init__(self, config: EnvConfig):
        if config is None:
            raise ValueError("PSCUAVLACEnv requires config.env from config.py")
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.k = config.k_users
        self.m = config.n_rbs
        self.df = config.bandwidth / (2.0 * self.m)
        self._build_action_slices()

        self.gd_positions = np.asarray(config.gd_positions, dtype=np.float64)
        if self.gd_positions.shape != (self.k, 2):
            raise ValueError("gd_positions must have shape (k_users, 2)")
        self.bs_position = np.asarray(config.bs_position, dtype=np.float64)
        self._reference_route = np.linspace(
            np.asarray(config.uav_start, dtype=np.float64),
            np.asarray(config.uav_goal, dtype=np.float64),
            config.n_slots,
        )
        self._reference_velocity = (
            np.asarray(config.uav_goal, dtype=np.float64)
            - np.asarray(config.uav_start, dtype=np.float64)
        ) / ((config.n_slots - 1) * config.slot_duration)
        direction = self._reference_velocity / np.linalg.norm(self._reference_velocity)
        self._route_normal = np.array([-direction[1], direction[0]])
        altitude = np.full((config.n_slots, 1), config.uav_altitude)
        self._trajectory = np.column_stack((self._reference_route, altitude))
        self._horizontal_route = self._trajectory[:, :2]
        self.flight_distance = 0.0
        self.slot = 0
        self.tasks = np.zeros(self.k)
        self.g_bs = np.zeros(self.k)
        self.g_uav = np.zeros(self.k)
        self.uav_position = self._trajectory[0].copy()
        self.uav_velocity = self._reference_velocity.copy()
        self._lateral_offset = 0.0
        self._lateral_velocity = 0.0
        self.last_info: Dict[str, object] = {}

    def _build_action_slices(self) -> None:
        cursor = 0
        self.slices = {}
        for name, size in [
            ("alpha", 3 * self.k),
            ("rho", 2 * self.k),
            ("lambda", 2 * self.k),  # lambda_loc and lambda_PSC
            ("rb", 2 * self.m * (self.k + 1)),
            ("power", 2 * self.k * self.m),
            ("eta", 2 * self.k),
            ("motion", 1),  # demand-aware trajectory adaptation strength
        ]:
            self.slices[name] = slice(cursor, cursor + size)
            cursor += size
        self.action_dim = cursor
        # Per user: D, g_BS, g_UAV, qx, qy; UAV qx/qy, vx/vy and slot phase.
        self.state_dim = 5 * self.k + 6

    def _set_slot_state(self) -> None:
        c = self.cfg
        self.tasks = self.rng.uniform(c.d_min, c.d_max, self.k)

        d_bs = np.maximum(
            np.linalg.norm(self.gd_positions - self.bs_position, axis=1), 1e-12
        )
        # CN(0,1): real and imaginary parts each have variance 1/2.
        nlos = (
            self.rng.normal(size=self.k) + 1j * self.rng.normal(size=self.k)
        ) / np.sqrt(2.0)
        los = np.sqrt(c.rician_factor / (c.rician_factor + 1.0))
        scatter = np.sqrt(1.0 / (c.rician_factor + 1.0)) * nlos
        self.g_bs = c.g0 / d_bs**2 * np.abs(los + scatter) ** 2

        horizontal = np.linalg.norm(
            self.gd_positions - self.uav_position[:2], axis=1
        )
        distance = np.sqrt(horizontal**2 + c.uav_altitude**2)
        self.g_uav = c.g0 / np.maximum(distance, 1e-12) ** 2

    def _observation(self) -> np.ndarray:
        c = self.cfg
        task = (self.tasks - c.d_min) / max(c.d_max - c.d_min, 1.0)
        gb = np.clip(
            (np.log10(np.maximum(self.g_bs, 1e-20)) + 14.0) / 12.0, 0.0, 1.0
        )
        gu = np.clip(
            (np.log10(np.maximum(self.g_uav, 1e-20)) + 14.0) / 12.0, 0.0, 1.0
        )
        pos = self.gd_positions / np.array([c.area_x, c.area_y])
        per_user = np.column_stack([task, gb, gu, pos]).reshape(-1)
        uav_xy = self.uav_position[:2] / np.array([c.area_x, c.area_y])
        uav_velocity = self.uav_velocity / c.max_uav_speed
        phase = np.pi * self.slot / max(1, c.n_slots - 1)
        return np.concatenate(
            [per_user, uav_xy, uav_velocity, [np.sin(phase), np.cos(phase)]]
        ).astype(np.float32)

    def reset(self, seed: int = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.slot = 0
        self._trajectory = np.full((self.cfg.n_slots, 3), np.nan, dtype=np.float64)
        self._trajectory[:, 2] = self.cfg.uav_altitude
        self._trajectory[0, :2] = np.asarray(self.cfg.uav_start, dtype=np.float64)
        self._horizontal_route = self._trajectory[:, :2]
        self.uav_position = self._trajectory[0].copy()
        self.uav_velocity = self._reference_velocity.copy()
        self._lateral_offset = 0.0
        self._lateral_velocity = 0.0
        self.flight_distance = 0.0
        self._set_slot_state()
        return self._observation()

    def _safe_motion_acceleration(self, desired: float) -> float:
        """Project a lateral command while preserving terminal reachability.

        The projection enforces acceleration, velocity, LAC boundary and a
        deviation tube around the reference route. A scalar interval limits the
        next acceleration. A grid tests braking distance within that interval.
        This routine does not solve a full-horizon quadratic program.
        """
        c, dt = self.cfg, self.cfg.slot_duration
        next_index = self.slot + 1
        remaining = (c.n_slots - 1) - next_index
        d, w = self._lateral_offset, self._lateral_velocity
        lower, upper = -c.max_uav_acceleration, c.max_uav_acceleration

        # Total speed combines the constant along-track reference velocity and
        # the learned lateral velocity, which are orthogonal by construction.
        base_speed = float(np.linalg.norm(self._reference_velocity))
        max_lateral_speed = np.sqrt(max(c.max_uav_speed**2 - base_speed**2, 0.0))
        lower = max(lower, (-max_lateral_speed - w) / dt)
        upper = min(upper, (max_lateral_speed - w) / dt)

        # Keep the next lateral displacement inside both the configured tube and
        # the rectangular LAC.  Convert all displacement bounds into acceleration
        # bounds through d_next = d + w*dt + a*dt^2.
        displacement_lower, displacement_upper = -c.max_uav_deviation, c.max_uav_deviation
        reference_next = self._reference_route[next_index]
        limits = np.array([c.area_x, c.area_y])
        for axis in range(2):
            component = self._route_normal[axis]
            if abs(component) < 1e-12:
                continue
            d0 = (0.0 - reference_next[axis]) / component
            d1 = (limits[axis] - reference_next[axis]) / component
            displacement_lower = max(displacement_lower, min(d0, d1))
            displacement_upper = min(displacement_upper, max(d0, d1))
        lower = max(lower, (displacement_lower - d - w * dt) / (dt * dt))
        upper = min(upper, (displacement_upper - d - w * dt) / (dt * dt))

        # After the candidate step, the remaining bounded accelerations must be
        # able to drive the lateral displacement exactly back to zero.
        authority = c.max_uav_acceleration * dt * dt * remaining * (remaining + 1) / 2.0
        center_term = d + (remaining + 1) * dt * w
        denominator = (remaining + 1) * dt * dt
        lower = max(lower, (-authority - center_term) / denominator)
        upper = min(upper, (authority - center_term) / denominator)
        if lower > upper + 1e-10:
            raise RuntimeError("No feasible UAV motion remains; check trajectory parameters")
        if upper - lower <= 1e-12 or remaining == 0:
            return float(0.5 * (lower + upper))

        # Maintain a braking-distance invariant.  Merely keeping d_next inside
        # the tube is insufficient: reaching its edge with outward velocity can
        # make the following step infeasible.  In one dimension we can robustly
        # select the feasible acceleration closest to PPO's command.
        grid = np.linspace(lower, upper, 2001)
        clipped_desired = float(np.clip(desired, lower, upper))
        candidates = np.concatenate((grid, [lower, upper, clipped_desired]))
        next_velocity = w + candidates * dt
        next_displacement = d + next_velocity * dt
        braking = next_velocity * next_velocity / (2.0 * c.max_uav_acceleration)
        viable = np.where(
            next_velocity > 0.0,
            next_displacement + braking <= displacement_upper + 1e-10,
            next_displacement - braking >= displacement_lower - 1e-10,
        )
        feasible = candidates[viable]
        if feasible.size == 0:
            raise RuntimeError("No braking-safe UAV motion remains")
        return float(feasible[np.argmin(np.abs(feasible - desired))])

    def _advance_uav(self, adaptation_strength: float) -> np.ndarray:
        if self.slot >= self.cfg.n_slots - 1:
            return np.zeros(2, dtype=np.float64)
        # Project the task-weighted centroid onto the lateral route normal.
        # The factor 4 scales the target before clipping to the corridor.
        weights = self.tasks / np.maximum(np.sum(self.tasks), 1e-12)
        demand_center = np.sum(weights[:, None] * self.gd_positions, axis=0)
        target_offset = 4.0 * float(
            np.dot(
                demand_center - self._reference_route[self.slot],
                self._route_normal,
            )
        )
        target_offset = float(
            np.clip(
                target_offset,
                -self.cfg.max_uav_deviation,
                self.cfg.max_uav_deviation,
            )
        )
        # Dimensional feedback law used for the saved evaluations:
        # position gain = adaptation_strength * 1 s^-2, damping = 1.5 s^-1.
        # The acceleration limit enters the filter, not the position gain.
        desired_acceleration = (
            adaptation_strength * (target_offset - self._lateral_offset)
            - 1.5 * self._lateral_velocity
        )
        acceleration = self._safe_motion_acceleration(desired_acceleration)
        dt = self.cfg.slot_duration
        self._lateral_velocity += acceleration * dt
        self._lateral_offset += self._lateral_velocity * dt
        next_index = self.slot + 1
        next_xy = (
            self._reference_route[next_index]
            + self._route_normal * self._lateral_offset
        )
        next_velocity = (
            self._reference_velocity
            + self._route_normal * self._lateral_velocity
        )
        if next_index == self.cfg.n_slots - 1:
            next_xy = np.asarray(self.cfg.uav_goal, dtype=np.float64)
            next_velocity = (next_xy - self.uav_position[:2]) / dt
            self._lateral_offset = 0.0
            self._lateral_velocity = float(
                np.dot(next_velocity - self._reference_velocity, self._route_normal)
            )
        self._trajectory[next_index, :2] = next_xy
        self.flight_distance += float(np.linalg.norm(next_xy - self.uav_position[:2]))
        self.uav_velocity = next_velocity
        self.uav_position = np.array([next_xy[0], next_xy[1], self.cfg.uav_altitude])
        return self._route_normal * acceleration

    def compression_overhead(self, rho: np.ndarray) -> np.ndarray:
        c = self.cfg
        return np.where(
            rho > c.compression_boundary,
            c.compression_slope_high * rho + c.compression_intercept_high,
            c.compression_slope_low * rho + c.compression_intercept_low,
        )

    def _allocate_rbs(self, raw: np.ndarray, eta_min: float) -> np.ndarray:
        """Project per-RB categorical scores to beta while keeping eta feasible."""
        scores = raw.reshape(self.m, self.k + 1).copy()
        # The last column represents an idle RB. All policies use the same bias.
        scores[:, -1] += self.cfg.inactive_rb_score
        tentative = np.argmax(scores, axis=1)
        if not np.any(tentative < self.k):
            return np.zeros((self.k, self.m), dtype=np.float64)

        max_active = min(self.m, self.k, int(np.floor(1.0 / eta_min)))
        priority = np.max(scores[:, : self.k], axis=0)
        allowed = set(np.argsort(priority)[-max_active:])
        beta = np.zeros((self.k, self.m), dtype=np.float64)
        for rb, user in enumerate(tentative):
            if user < self.k and int(user) in allowed:
                beta[int(user), rb] = 1.0
        return beta

    def _edge_shares(
        self, raw: np.ndarray, active: np.ndarray, eta_min: float
    ) -> np.ndarray:
        eta = np.zeros(self.k, dtype=np.float64)
        ids = np.flatnonzero(active)
        if len(ids) == 0:
            return eta
        base = eta_min * len(ids)
        utilization = float(_sigmoid(np.array([np.mean(raw[ids])]))[0])
        available = max(0.0, 1.0 - base) * utilization
        eta[ids] = eta_min + available * _softmax(raw[ids])
        return eta

    def _allocate_power(self, raw: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """Map independent per-RB logits to powers within each active link budget."""
        power = np.zeros((self.k, self.m), dtype=np.float64)
        for user in range(self.k):
            ids = np.flatnonzero(beta[user])
            if len(ids) == 0:
                continue
            utilization = float(_sigmoid(np.array([np.mean(raw[user, ids])]))[0])
            power[user, ids] = (
                self.cfg.p_max * utilization * _softmax(raw[user, ids])
            )
        return power

    def decode_action(self, action: np.ndarray) -> Dict[str, np.ndarray]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != self.action_dim:
            raise ValueError(
                f"Expected action dimension {self.action_dim}, got {a.size}"
            )
        s = self.slices
        alpha_raw = a[s["alpha"]].reshape(self.k, 3)
        rho = self.cfg.rho_min + (1.0 - self.cfg.rho_min) * _sigmoid(
            a[s["rho"]].reshape(self.k, 2)
        )
        # CPU utilization is mapped separately for local processing and compression.
        lam = _sigmoid(a[s["lambda"]].reshape(self.k, 2))

        rb_raw = a[s["rb"]].reshape(2, self.m, self.k + 1)
        beta_b = self._allocate_rbs(rb_raw[0], self.cfg.eta_bs_min)
        beta_u = self._allocate_rbs(rb_raw[1], self.cfg.eta_uav_min)
        active_b = beta_b.sum(axis=1) > 0
        active_u = beta_u.sum(axis=1) > 0

        alpha = _softmax(alpha_raw, axis=1)
        alpha[:, 1] *= active_b
        alpha[:, 2] *= active_u
        alpha /= np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)

        power_raw = a[s["power"]].reshape(2, self.k, self.m)
        p_b = self._allocate_power(power_raw[0], beta_b)
        p_u = self._allocate_power(power_raw[1], beta_u)

        eta_raw = a[s["eta"]].reshape(self.k, 2)
        eta_b = self._edge_shares(
            eta_raw[:, 0], active_b, self.cfg.eta_bs_min
        )
        eta_u = self._edge_shares(
            eta_raw[:, 1], active_u, self.cfg.eta_uav_min
        )
        motion_strength = float(_sigmoid(a[s["motion"]])[0])
        return {
            "alpha": alpha,
            "a_b": active_b.astype(np.float64),
            "a_u": active_u.astype(np.float64),
            "rho_b": rho[:, 0],
            "rho_u": rho[:, 1],
            "lambda_loc": lam[:, 0],
            "lambda_psc": lam[:, 1],
            "beta_b": beta_b,
            "beta_u": beta_u,
            "p_b": p_b,
            "p_u": p_u,
            "active_b": active_b,
            "active_u": active_u,
            "eta_b": eta_b,
            "eta_u": eta_u,
            "motion_adaptation_strength": motion_strength,
        }

    def evaluate_decision(self, d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        c, bits = self.cfg, self.tasks
        alpha_l, alpha_b, alpha_u = d["alpha"].T
        ob = self.compression_overhead(d["rho_b"])
        ou = self.compression_overhead(d["rho_u"])
        overhead = bits * (alpha_b * ob + alpha_u * ou)

        rb_noise = self.df * c.noise_psd
        rate_b = np.sum(
            d["beta_b"]
            * self.df
            * np.log2(1.0 + self.g_bs[:, None] * d["p_b"] / rb_noise),
            axis=1,
        )
        rate_u = np.sum(
            d["beta_u"]
            * self.df
            * np.log2(1.0 + self.g_uav[:, None] * d["p_u"] / rb_noise),
            axis=1,
        )
        t_b = np.where(
            d["active_b"],
            alpha_b * d["rho_b"] * bits / np.maximum(rate_b, 1e-12),
            0.0,
        )
        t_u = np.where(
            d["active_u"],
            alpha_u * d["rho_u"] * bits / np.maximum(rate_u, 1e-12),
            0.0,
        )
        l_trans = np.maximum(t_b, t_u)  # parallel links on orthogonal bands

        clock_loc = c.gd_frequency * d["lambda_loc"]
        clock_psc = c.gd_frequency * d["lambda_psc"]
        l_local = alpha_l * c.cycles_per_bit * bits / clock_loc
        l_compress = c.cycles_per_bit * overhead / clock_psc
        l_bs = np.where(
            d["active_b"],
            alpha_b
            * c.cycles_per_bit
            * bits
            / np.maximum(c.bs_frequency * d["eta_b"], 1e-12),
            0.0,
        )
        l_uav = np.where(
            d["active_u"],
            alpha_u
            * c.cycles_per_bit
            * bits
            / np.maximum(c.uav_frequency * d["eta_u"], 1e-12),
            0.0,
        )
        remote = np.maximum(l_bs, l_uav)  # remote stage ends with the slower active server
        latency = l_local + l_compress + l_trans + remote

        e_local = c.kappa_gd * clock_loc**3 * l_local
        e_compress = c.kappa_gd * clock_psc**3 * l_compress
        e_trans = (
            d["p_b"].sum(axis=1) * t_b
            + d["p_u"].sum(axis=1) * t_u
        )
        e_bs = c.kappa_bs * (c.bs_frequency * d["eta_b"]) ** 3 * l_bs
        e_uav = (
            c.kappa_uav * (c.uav_frequency * d["eta_u"]) ** 3 * l_uav
        )
        energy_full = e_local + e_compress + e_trans + e_bs + e_uav

        # The simulator executes local computation, compression,
        # parallel transmissions, then parallel remote computation in stages.
        # Stop each task at its arrival-slot deadline; do not charge energy
        # for later stages that have not started or hypothetical completion.
        local_time = np.minimum(l_local, c.slot_duration)
        compression_time = np.minimum(
            l_compress, np.maximum(c.slot_duration - l_local, 0.0)
        )
        tx_remaining = np.maximum(c.slot_duration - l_local - l_compress, 0.0)
        tx_b_time = np.minimum(t_b, tx_remaining)
        tx_u_time = np.minimum(t_u, tx_remaining)
        compute_remaining = np.maximum(tx_remaining - l_trans, 0.0)
        bs_time = np.minimum(l_bs, compute_remaining)
        uav_time = np.minimum(l_uav, compute_remaining)
        slot_e_local = c.kappa_gd * clock_loc**3 * local_time
        slot_e_compress = c.kappa_gd * clock_psc**3 * compression_time
        slot_e_trans = (
            d["p_b"].sum(axis=1) * tx_b_time
            + d["p_u"].sum(axis=1) * tx_u_time
        )
        slot_e_bs = c.kappa_bs * (c.bs_frequency * d["eta_b"])**3 * bs_time
        slot_e_uav = c.kappa_uav * (c.uav_frequency * d["eta_u"])**3 * uav_time
        energy = slot_e_local + slot_e_compress + slot_e_trans + slot_e_bs + slot_e_uav
        completed_bits = np.where(latency <= c.slot_duration, bits, 0.0)
        # Define a zero-execution, zero-completion task to have zero EE.
        # Positive completed bits with zero energy would be a model error.
        if np.any((completed_bits > 0.0) & (energy <= 0.0)):
            raise ValueError("completed tasks must consume positive energy")
        energy_efficiency = np.divide(
            completed_bits, energy, out=np.zeros_like(bits), where=energy > 0.0
        )
        # Legacy diagnostic only: not the objective or the completed-bit metric.
        energy_per_bit = energy_full / bits
        violation = np.maximum(latency - c.slot_duration, 0.0)
        return {
            "rate_b": rate_b,
            "rate_u": rate_u,
            "t_b": t_b,
            "t_u": t_u,
            "l_trans": l_trans,
            "l_local": l_local,
            "l_compress": l_compress,
            "l_bs": l_bs,
            "l_uav": l_uav,
            "remote_latency": remote,
            "latency": latency,
            "latency_violation": violation,
            "energy": energy,
            "energy_full": energy_full,
            "completed_bits": completed_bits,
            "energy_efficiency": energy_efficiency,
            "energy_per_bit": energy_per_bit,
            "slot_e_local": slot_e_local,
            "slot_e_compress": slot_e_compress,
            "slot_e_trans": slot_e_trans,
            "slot_e_bs": slot_e_bs,
            "slot_e_uav": slot_e_uav,
            "local_time": local_time,
            "compression_time": compression_time,
            "tx_b_time": tx_b_time,
            "tx_u_time": tx_u_time,
            "bs_time": bs_time,
            "uav_time": uav_time,
            "e_local": slot_e_local,
            "e_compress": slot_e_compress,
            "e_trans": slot_e_trans,
            "e_bs": slot_e_bs,
            "e_uav": slot_e_uav,
            "full_e_local": e_local,
            "full_e_compress": e_compress,
            "full_e_trans": e_trans,
            "full_e_bs": e_bs,
            "full_e_uav": e_uav,
        }

    def reward_components(self, metrics):
        """One shared reward definition for PPO, DQN and greedy baselines."""
        energy_reward = self.cfg.reward_scale * float(np.mean(metrics["energy_efficiency"]))
        timed_out = metrics["latency"] > self.cfg.slot_duration
        timeout_cost = self.cfg.timeout_penalty * float(np.mean(timed_out))
        return energy_reward, -timeout_cost

    def step(self, action: np.ndarray):
        decision = self.decode_action(action)
        metrics = self.evaluate_decision(decision)
        mean_ee = float(np.mean(metrics["energy_efficiency"]))
        timed_out = metrics["latency"] > self.cfg.slot_duration
        # A fixed large cost is triggered by any timeout; its size does not
        # depend on how far latency exceeds tau.
        energy_reward, timeout_reward = self.reward_components(metrics)
        timeout_cost = -timeout_reward
        reward = energy_reward + timeout_reward
        current_position = self.uav_position.copy()
        applied_acceleration = self._advance_uav(
            decision["motion_adaptation_strength"]
        )
        self.last_info = {
            **metrics,
            "decision": decision,
            "mean_energy_efficiency": mean_ee,
            "mean_energy_per_bit": float(np.mean(metrics["energy_per_bit"])),
            "energy_reward": energy_reward,
            "timeout_reward": timeout_reward,
            "mean_latency": float(np.mean(metrics["latency"])),
            "violation_rate": float(np.mean(timed_out)),
            "timed_out": timed_out,
            "timeout_penalty_value": timeout_cost,
            "slot": self.slot,
            "uav_position": current_position,
            "next_uav_position": self.uav_position.copy(),
            "uav_acceleration": applied_acceleration,
            "flight_distance": self.flight_distance,
        }
        self.slot += 1
        done = self.slot >= self.cfg.n_slots
        if not done:
            self._set_slot_state()
            obs = self._observation()
        else:
            obs = np.zeros(self.state_dim, dtype=np.float32)
        return obs, float(reward), done, self.last_info

    def get_trajectory(self) -> np.ndarray:
        return self._trajectory.copy()

    def check_trajectory_constraints(self, atol: float = 1e-8) -> bool:
        c = self.cfg
        q = self._horizontal_route
        if not np.all(np.isfinite(q)):
            return False
        velocity = np.diff(q, axis=0) / c.slot_duration
        acceleration = np.diff(velocity, axis=0) / c.slot_duration
        return bool(
            np.allclose(q[0], c.uav_start, atol=atol)
            and np.allclose(q[-1], c.uav_goal, atol=atol)
            and np.all((q[:, 0] >= -atol) & (q[:, 0] <= c.area_x + atol))
            and np.all((q[:, 1] >= -atol) & (q[:, 1] <= c.area_y + atol))
            and np.all(
                np.linalg.norm(velocity, axis=1) <= c.max_uav_speed + atol
            )
            and np.all(
                np.linalg.norm(acceleration, axis=1)
                <= c.max_uav_acceleration + atol
            )
        )

    def check_static_constraints(
        self, d: Dict[str, np.ndarray], atol: float = 1e-8
    ) -> bool:
        """Validate decoded resource constraints independently of the deadline."""
        alpha = d["alpha"]
        checks = [
            np.allclose(alpha.sum(axis=1), 1.0, atol=atol),
            np.all((alpha >= -atol) & (alpha <= 1.0 + atol)),
            np.all(alpha[:, 1] <= d["a_b"] + atol),
            np.all(alpha[:, 2] <= d["a_u"] + atol),
            np.all(
                (d["rho_b"] >= self.cfg.rho_min - atol)
                & (d["rho_b"] <= 1.0 + atol)
            ),
            np.all(
                (d["rho_u"] >= self.cfg.rho_min - atol)
                & (d["rho_u"] <= 1.0 + atol)
            ),
            np.all(d["beta_b"].sum(axis=0) <= 1.0 + atol),
            np.all(d["beta_u"].sum(axis=0) <= 1.0 + atol),
            np.all(d["beta_b"] <= d["a_b"][:, None] + atol),
            np.all(d["beta_u"] <= d["a_u"][:, None] + atol),
            np.all(
                d["p_b"].sum(axis=1)
                <= d["a_b"] * self.cfg.p_max + atol
            ),
            np.all(
                d["p_u"].sum(axis=1)
                <= d["a_u"] * self.cfg.p_max + atol
            ),
            np.all(
                (d["lambda_loc"] > 0.0)
                & (d["lambda_loc"] <= 1.0 + atol)
            ),
            np.all(
                (d["lambda_psc"] > 0.0)
                & (d["lambda_psc"] <= 1.0 + atol)
            ),
            d["eta_b"].sum() <= 1.0 + atol,
            d["eta_u"].sum() <= 1.0 + atol,
            np.all(
                d["eta_b"] + atol >= self.cfg.eta_bs_min * d["a_b"]
            ),
            np.all(
                d["eta_u"] + atol >= self.cfg.eta_uav_min * d["a_u"]
            ),
            np.all(d["eta_b"] <= d["a_b"] + atol),
            np.all(d["eta_u"] <= d["a_u"] + atol),
        ]
        return bool(all(checks))
