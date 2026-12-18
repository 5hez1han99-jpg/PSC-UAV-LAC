"""Evaluate PPO and two fixed baselines with matched random episodes."""

import argparse
import json
from pathlib import Path

import numpy as np

from config import config as experiment_config
from psc_uav_lac import PSCUAVLACEnv, PPOAgent
from psc_uav_lac.baselines import balanced_action, local_only_action
from psc_uav_lac.metrics import episode_energy_metrics, system_energy_efficiency


def run_policy(env, policy, episodes, seed0):
    values, energy_metrics = [], []
    for ep in range(episodes):
        state = env.reset(seed=seed0 + ep)
        done, infos = False, []
        while not done:
            action = policy(state)
            state, _, done, info = env.step(action)
            infos.append(info)
        values.append(
            [
                np.mean([x["mean_energy_efficiency"] for x in infos]),
                np.mean([x["mean_latency"] for x in infos]),
                np.mean([x["violation_rate"] for x in infos]),
            ]
        )
        energy_metrics.append(episode_energy_metrics(infos))
    v = np.asarray(values)
    return {
        "energy_efficiency_bit_per_J": float(v[:, 0].mean()),
        "system_energy_efficiency_bit_per_J": system_energy_efficiency(
            sum(row["total_completed_bits"] for row in energy_metrics),
            sum(row["total_energy_J"] for row in energy_metrics),
        ),
        "system_energy_efficiency_episode_mean_bit_per_J": float(np.mean([
            row["system_energy_efficiency_bit_per_J"] for row in energy_metrics
        ])),
        "mean_latency_s": float(v[:, 1].mean()),
        "latency_violation_rate": float(v[:, 2].mean()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("outputs/ee_v11/ppo_psc_uav_lac_v11_ee.npz"))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()
    env = PSCUAVLACEnv(experiment_config.env)
    policies = {
        "local_only": lambda state: local_only_action(env),
        "balanced": lambda state: balanced_action(env),
    }
    if args.model.exists():
        agent = PPOAgent(env.state_dim, env.action_dim, experiment_config.ppo)
        agent.load(str(args.model))
        policies["ppo"] = lambda state: agent.act(state, deterministic=True)[0]
    result = {name: run_policy(env, fn, args.episodes, args.seed) for name, fn in policies.items()}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
