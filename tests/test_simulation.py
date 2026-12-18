import numpy as np
from dataclasses import replace

from config import config as experiment_config
from psc_uav_lac import PPOAgent, PPOConfig, PSCUAVLACEnv
from psc_uav_lac.baselines import local_only_action
from psc_uav_lac.ppo_numpy import compute_gae


def test_action_projection_and_equations_are_finite():
    env = PSCUAVLACEnv(
        replace(experiment_config.env, k_users=3, n_rbs=3, n_slots=2, seed=1,
                gd_positions=experiment_config.env.gd_positions[:3])
    )
    state = env.reset(seed=2)
    assert state.shape == (env.state_dim,)
    action = np.random.default_rng(3).normal(size=env.action_dim)
    decision = env.decode_action(action)
    assert env.check_static_constraints(decision)
    _, reward, done, info = env.step(action)
    assert np.isfinite(reward)
    assert np.all(np.isfinite(info["latency"]))
    assert np.all(np.isfinite(info["energy_per_bit"]))
    assert not done


def test_one_numpy_ppo_update():
    env = PSCUAVLACEnv(
        replace(experiment_config.env, k_users=2, n_rbs=2, n_slots=4, seed=4,
                gd_positions=experiment_config.env.gd_positions[:2])
    )
    cfg = PPOConfig(hidden_size=16, train_epochs=1, minibatch_size=4, seed=5)
    agent = PPOAgent(env.state_dim, env.action_dim, cfg)
    state = env.reset()
    states, actions, rewards, dones, logps, values = [], [], [], [], [], []
    for _ in range(4):
        action, logp, value = agent.act(state)
        next_state, reward, done, _ = env.step(action)
        states.append(state); actions.append(action); rewards.append(reward)
        dones.append(done); logps.append(logp); values.append(value)
        state = next_state
    adv, ret = compute_gae(np.array(rewards), np.array(values), np.array(dones), 0.0, cfg.gamma, cfg.gae_lambda)
    stats = agent.update({
        "states": np.array(states), "actions": np.array(actions), "rewards": np.array(rewards),
        "dones": np.array(dones), "logp": np.array(logps), "values": np.array(values),
        "advantages": adv, "returns": ret,
    })
    assert all(np.isfinite(v) for v in stats.values())


def test_20_slot_lac_trajectory_constraints():
    env = PSCUAVLACEnv(experiment_config.env)
    assert env.cfg.n_slots == 20
    assert env.cfg.slot_duration == 0.5
    trajectory = env.get_trajectory()
    assert trajectory.shape == (20, 3)
    assert np.allclose(trajectory[0, :2], env.cfg.uav_start)
    assert np.allclose(trajectory[-1, :2], env.cfg.uav_goal)
    assert np.allclose(trajectory[:, 2], env.cfg.uav_altitude)
    assert np.all((trajectory[:, 0] >= 0) & (trajectory[:, 0] <= env.cfg.area_x))
    assert np.all((trajectory[:, 1] >= 0) & (trajectory[:, 1] <= env.cfg.area_y))
    assert env.check_trajectory_constraints()


def test_remote_bs_and_compute_hierarchy():
    c = experiment_config.env
    gd = np.asarray(c.gd_positions)
    bs_distance = np.linalg.norm(gd - np.asarray(c.bs_position), axis=1)
    reference = np.linspace(c.uav_start, c.uav_goal, c.n_slots)
    closest_uav_distance = np.min(
        np.sqrt(
            np.sum((gd[:, None, :] - reference[None, :, :]) ** 2, axis=2)
            + c.uav_altitude**2
        ),
        axis=1,
    )
    assert np.all(bs_distance > closest_uav_distance)
    assert c.bs_frequency > c.uav_frequency > c.gd_frequency


def test_standalone_ue_positions_and_route_endpoints():
    c = experiment_config.env
    moved_user = np.asarray(c.gd_positions[3])
    central_user = np.asarray(c.gd_positions[2])
    assert np.all(moved_user < central_user)
    assert np.allclose(c.uav_start, (40.0, 110.0))
    assert np.allclose(c.uav_goal, (180.0, 30.0))


def test_adaptive_trajectory_curves_and_still_reaches_destination():
    env = PSCUAVLACEnv(experiment_config.env)
    env.reset(seed=42)
    action = np.zeros(env.action_dim, dtype=np.float64)
    # Sustained lateral requests create a curved route; the safety projection
    # automatically turns the UAV back in time to meet q_U^des.
    action[env.slices["motion"]] = 3.0
    for _ in range(env.cfg.n_slots):
        _, _, done, _ = env.step(action)
    trajectory = env.get_trajectory()
    straight = np.linspace(env.cfg.uav_start, env.cfg.uav_goal, env.cfg.n_slots)
    deviation = np.linalg.norm(trajectory[:, :2] - straight, axis=1)
    assert done
    assert np.max(deviation) > 1.0
    assert np.allclose(trajectory[-1, :2], env.cfg.uav_goal)
    assert env.check_trajectory_constraints(atol=1e-7)


def test_parallel_latency_and_link_specific_transmission_energy():
    from psc_uav_lac.baselines import full_offload_action

    env = PSCUAVLACEnv(
        replace(experiment_config.env, k_users=2, n_rbs=2, n_slots=3,
                gd_positions=experiment_config.env.gd_positions[:2], seed=9)
    )
    env.reset(seed=9)
    decision = env.decode_action(full_offload_action(env))
    metrics = env.evaluate_decision(decision)
    assert np.allclose(metrics["l_trans"], np.maximum(metrics["t_b"], metrics["t_u"]))
    expected = (
        decision["p_b"].sum(axis=1) * metrics["t_b"]
        + decision["p_u"].sum(axis=1) * metrics["t_u"]
    )
    assert np.allclose(metrics["full_e_trans"], expected)
    assert np.all(metrics["e_trans"] <= expected + 1e-12)


def test_timeout_is_a_fixed_large_indicator_penalty():
    env = PSCUAVLACEnv(
        replace(experiment_config.env, n_slots=2, d_min=1.25e6, d_max=1.25e6)
    )
    env.reset(seed=12)
    _, reward, _, info = env.step(local_only_action(env))
    assert info["violation_rate"] == 1.0
    assert info["timeout_penalty_value"] == env.cfg.timeout_penalty
    expected = (
        env.cfg.reward_scale * info["mean_energy_efficiency"]
        - env.cfg.timeout_penalty * info["violation_rate"]
    )
    assert np.isclose(reward, expected)
    assert info["energy_reward"] == 0.0
    assert np.all(info["completed_bits"] == 0.0)


def test_ppo_exploration_reaches_minimum_at_configured_horizon():
    env = PSCUAVLACEnv(experiment_config.env)
    cfg = PPOConfig(
        initial_log_std=np.log(1.6),
        final_log_std=np.log(0.15),
        exploration_decay_episodes=2500,
    )
    agent = PPOAgent(env.state_dim, env.action_dim, cfg)
    start = agent.set_exploration_by_episode(0)
    middle = agent.set_exploration_by_episode(1250)
    end = agent.set_exploration_by_episode(2500)
    after = agent.set_exploration_by_episode(5000)
    assert np.isclose(start, 1.6)
    assert start > middle > end
    assert np.isclose(end, 0.15)
    assert np.isclose(after, 0.15)
