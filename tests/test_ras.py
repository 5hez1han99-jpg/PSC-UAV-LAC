"""Regression checks for the paper's continuous random-action baseline."""

import csv
import json

import numpy as np
import pytest

import main
import plot_user_count_from_results as saved
import run_user_count_comparison as runner
from psc_uav_lac.baselines import random_offload_action, ras_rng, ras_spec


def test_raw_action_matches_independent_normal_draws():
    env = runner.PSCUAVLACEnv(runner.env_config(6))
    rng = ras_rng(30000)
    reference = np.random.default_rng(30991)
    env.reset(seed=30000)
    for _ in range(env.cfg.n_slots):
        raw = random_offload_action(env, rng)
        assert raw.dtype == np.float32
        np.testing.assert_array_equal(raw, reference.normal(size=env.action_dim).astype(np.float32))
        assert env.check_static_constraints(env.decode_action(raw))
        env.step(raw)
    assert env.check_trajectory_constraints()


def test_ras_is_independent_of_templates_and_training_method(monkeypatch):
    def fail(*args):
        pytest.fail("RAS must never select a DQNO template")

    monkeypatch.setattr(runner, "dqn_macro_action", fail)
    cfg = runner.env_config(5)
    monkeypatch.setattr(main.config, "env", cfg)
    expected = runner.evaluate_random(cfg, 2, 30000, include_ee=True)
    for straight in (False, True):
        refs = runner.evaluate_reference_baselines(cfg, straight, 2, 30000)
        assert refs["Random Strategy"] == pytest.approx(expected[0])
    single, _ = main.evaluate_policy(None, 2, 30000, baseline="random")
    assert single["reward"] == pytest.approx(expected[0])
    assert single["system_energy_efficiency_bit_per_J"] / 1e6 == pytest.approx(expected[2])
    repeat = runner.evaluate_random(runner.env_config(5, seed=45), 2, 30000, True)
    assert repeat == pytest.approx(expected)


def test_archived_random_results_without_ras_definition_are_excluded(tmp_path, monkeypatch):
    monkeypatch.setattr(saved, "EVALUATES_ROOT", tmp_path)
    for i in range(2):
        folder = tmp_path / f"run{i}_evaluate_comparison"
        folder.mkdir()
        signature = runner.experiment_signature(42)
        assert signature["ras"] == ras_spec()
        if i == 1:
            del signature["ras"]
        (folder / "manifest.json").write_text(json.dumps({"experiment_signature": signature}))
        with (folder / "evaluation_results.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["method", "users", "eval_episodes", "mean_total_reward"])
            writer.writerow(["Random action", 6, 100, -178 if i == 0 else -57])
    result = saved.collect_latest_evaluations([6], 42, 100)
    assert result["Random action", 6]["mean_total_reward"] == -178
