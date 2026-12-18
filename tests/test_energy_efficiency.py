from dataclasses import replace

import numpy as np
import pytest

from config import config
from psc_uav_lac import PSCUAVLACEnv, PPOAgent
from psc_uav_lac.baselines import local_only_action, greedy_action
from psc_uav_lac.metrics import episode_energy_metrics, system_energy_efficiency
from run_user_count_comparison import evaluate_ppo, evaluate_dqn, evaluate_random, env_config


def single_user(tau=0.5):
    env = PSCUAVLACEnv(replace(
        config.env, k_users=1, n_rbs=1, gd_positions=config.env.gd_positions[:1],
        slot_duration=tau, cycles_per_bit=1.0, gd_frequency=10.0,
        bs_frequency=20.0, uav_frequency=15.0,
        kappa_gd=0.001, kappa_bs=0.001, kappa_uav=0.001,
        reward_scale=0.1, timeout_penalty=2.0,
    ))
    env.reset(seed=10)
    return env


@pytest.mark.parametrize("bits,completed,energy", [(2.0, 2.0, 0.2), (5.0, 5.0, 0.5), (10.0, 0.0, 0.5)])
def test_local_completion_deadline_equality_and_timeout(bits, completed, energy):
    env = single_user()
    env.tasks[:] = bits
    decision = env.decode_action(local_only_action(env))
    decision["lambda_loc"][:] = 1.0
    metrics = env.evaluate_decision(decision)
    assert metrics["completed_bits"][0] == completed
    assert metrics["energy"][0] == pytest.approx(energy)
    assert metrics["energy_full"][0] == pytest.approx(bits / 10.0)
    assert metrics["energy_efficiency"][0] == pytest.approx(completed / energy)
    r_e, r_timeout = env.reward_components(metrics)
    assert r_e == pytest.approx(0.1 * completed / energy)
    assert r_timeout == (0.0 if completed else -2.0)


@pytest.mark.parametrize("tau,times", [
    (0.1, (0.1, 0.0, 0.0, 0.0, 0.0, 0.0)),
    (0.4, (0.2, 0.2, 0.0, 0.0, 0.0, 0.0)),
    (0.65, (0.2, 0.3, 0.15, 0.1, 0.0, 0.0)),
    (0.9, (0.2, 0.3, 0.3, 0.1, 0.1, 0.1)),
    (1.3, (0.2, 0.3, 0.3, 0.1, 0.4, 2.0 / 7.5)),
])
def test_deadline_truncates_each_stage_not_whole_task_proportionally(tau, times):
    env = single_user(tau)
    env.tasks[:] = 8.0
    decision = env.decode_action(np.zeros(env.action_dim))
    decision["alpha"][:] = (0.25, 0.5, 0.25)
    for key in ("active_b", "active_u", "beta_b", "beta_u"):
        decision[key][:] = 1
    for key in ("rho_b", "rho_u", "eta_b", "eta_u"):
        decision[key][:] = 0.5
    for key in ("lambda_loc", "lambda_psc"):
        decision[key][:] = 1.0
    decision["p_b"][:] = decision["p_u"][:] = 0.2
    env.compression_overhead = lambda rho: np.full_like(rho, 0.5)
    # Set link rates so the two concurrent transmissions last 0.3/0.1 s.
    for attr, rate in (("g_bs", 2.0 / 0.3), ("g_uav", 1.0 / 0.1)):
        setattr(env, attr, np.array([
            env.df * env.cfg.noise_psd / 0.2 * np.expm1(np.log(2.0) * rate / env.df)
        ]))
    m = env.evaluate_decision(decision)
    keys = ("local_time", "compression_time", "tx_b_time", "tx_u_time", "bs_time", "uav_time")
    assert [m[key][0] for key in keys] == pytest.approx(times, abs=1e-8)
    expected = times[0] + times[1] + 0.2 * (times[2] + times[3]) + times[4] + 0.421875 * times[5]
    assert m["energy"][0] == pytest.approx(expected)
    assert m["energy"][0] <= m["energy_full"][0] + 1e-8
    assert m["energy"][0] == pytest.approx(sum(m[key][0] for key in ("e_local", "e_compress", "e_trans", "e_bs", "e_uav")))
    assert m["completed_bits"][0] == (8.0 if tau == 1.3 else 0.0)


def test_average_user_ee_is_not_system_total_ratio():
    info = {"energy": np.array([1.0, 9.0]), "completed_bits": np.array([10.0, 10.0]),
            "mean_energy_efficiency": (10.0 + 10.0 / 9.0) / 2.0}
    result = episode_energy_metrics([info])
    assert result["energy_efficiency_bit_per_J"] == pytest.approx(50.0 / 9.0)
    assert result["system_energy_efficiency_bit_per_J"] == 2.0


def test_zero_data_and_zero_energy_are_safe():
    assert system_energy_efficiency(0.0, 1.0) == 0.0
    assert system_energy_efficiency(0.0, 0.0) == 0.0
    with pytest.raises(ValueError):
        system_energy_efficiency(1.0, 0.0)


def test_step_reward_identity_and_unchanged_state_dimension():
    env = PSCUAVLACEnv(config.env)
    state = env.reset(seed=31)
    assert state.size == 5 * env.k + 6
    _, reward, _, info = env.step(greedy_action(env))
    assert info["energy_reward"] >= 0.0
    assert info["timeout_reward"] <= 0.0
    assert reward == pytest.approx(info["energy_reward"] + info["timeout_reward"])
    assert info["energy_reward"] == pytest.approx(config.env.reward_scale * info["mean_energy_efficiency"])
    assert np.all(info["completed_bits"][info["timed_out"]] == 0.0)


def test_all_evaluators_share_ee_units_and_reward_identity():
    cfg = env_config(3)
    env = PSCUAVLACEnv(cfg)
    agent = PPOAgent(env.state_dim, env.action_dim, replace(config.ppo, hidden_size=8))
    class FixedDQN:
        def act(self, state):
            return 0
    results = [evaluate_ppo(agent, cfg, False, 2, 10, include_ee=True),
               evaluate_dqn(FixedDQN(), cfg, 2, 10, include_ee=True),
               evaluate_random(cfg, 2, 10, include_ee=True)]
    for reward, std, sys_ee, user_ee, timeout_rate in results:
        assert np.isfinite([reward, std, sys_ee, user_ee, timeout_rate]).all()
        assert sys_ee >= 0.0 and user_ee >= 0.0
        assert reward == pytest.approx(cfg.n_slots * (
            cfg.reward_scale * 1e6 * user_ee - cfg.timeout_penalty * timeout_rate
        ))


def test_saved_result_selector_rejects_old_objective_and_changed_parameters(tmp_path, monkeypatch):
    import csv
    import json
    import plot_user_count_from_results as saved
    from run_user_count_comparison import experiment_signature

    monkeypatch.setattr(saved, "EVALUATES_ROOT", tmp_path)
    signatures = [experiment_signature(42), experiment_signature(42), experiment_signature(42)]
    signatures[1]["model_version"] = "old_ed_v10"
    signatures[2]["shared_environment"]["reward_scale"] = 99.0
    for i, signature in enumerate(signatures):
        directory = tmp_path / (f"20261012_00000{i}_evaluate_ppo_seed42")
        directory.mkdir()
        (directory / "manifest.json").write_text(json.dumps({"experiment_signature": signature}))
        with (directory / "evaluation_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["method", "users", "eval_episodes", "mean_total_reward", "reward_std"])
            writer.writeheader()
            writer.writerow({"method": "PPO", "users": 3, "eval_episodes": 20,
                             "mean_total_reward": i, "reward_std": 0})
    rows = saved.collect_latest_evaluations([3], 42, 20)
    assert rows[("PPO", 3)]["mean_total_reward"] == 0.0


def test_standalone_evaluation_loads_configured_network(tmp_path, monkeypatch, capsys):
    import sys
    import evaluate
    env = PSCUAVLACEnv(config.env)
    agent = PPOAgent(env.state_dim, env.action_dim, config.ppo)
    path = tmp_path / "new_model.npz"
    agent.save(str(path))
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--model", str(path), "--episodes", "1"])
    evaluate.main()
    assert '"energy_efficiency_bit_per_J"' in capsys.readouterr().out


def test_main_evaluation_reports_true_pooled_totals():
    import main
    pooled, _ = main.evaluate_policy(None, 2, 90, baseline="full_offload")
    first, _ = main.evaluate_policy(None, 1, 90, baseline="full_offload")
    second, _ = main.evaluate_policy(None, 1, 91, baseline="full_offload")
    for field in ("total_completed_bits", "total_energy_J"):
        assert pooled[field] == pytest.approx(first[field] + second[field])
    assert pooled["system_energy_efficiency_bit_per_J"] == pytest.approx(
        pooled["total_completed_bits"] / pooled["total_energy_J"]
    )
