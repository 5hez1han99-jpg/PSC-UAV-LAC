"""Train NumPy PPO on the PSCom UAV-BS MEC environment."""
from scheme_naming import save_scheme_figure

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import config as experiment_config
from psc_uav_lac import PPOAgent, PSCUAVLACEnv
from psc_uav_lac.ppo_numpy import compute_gae


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--steps-per-update", type=int, default=800)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--output", type=Path, default=Path("outputs/ee_v11"))
    p.add_argument("--plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    env = PSCUAVLACEnv(replace(experiment_config.env, seed=args.seed))
    agent = PPOAgent(
        env.state_dim,
        env.action_dim,
        replace(experiment_config.ppo, seed=args.seed + 1),
    )
    state = env.reset(seed=args.seed)
    history = []
    episode_return, episode_ee, episode_vio, episode_steps = 0.0, 0.0, 0.0, 0

    for update in range(1, args.updates + 1):
        states, actions, rewards, dones, logps, values = [], [], [], [], [], []
        completed = []
        for _ in range(args.steps_per_update):
            action, logp, value = agent.act(state)
            next_state, reward, done, info = env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            dones.append(done)
            logps.append(logp)
            values.append(value)
            episode_return += reward
            episode_ee += info["mean_energy_efficiency"]
            episode_vio += info["violation_rate"]
            episode_steps += 1
            state = next_state
            if done:
                completed.append((episode_return, episode_ee / episode_steps, episode_vio / episode_steps))
                state = env.reset()
                episode_return = episode_ee = episode_vio = 0.0
                episode_steps = 0

        last_value = 0.0 if dones[-1] else agent.act(state, deterministic=True)[2]
        rewards_np, values_np, dones_np = map(np.asarray, (rewards, values, dones))
        advantages, returns = compute_gae(
            rewards_np,
            values_np,
            dones_np,
            last_value,
            agent.cfg.gamma,
            agent.cfg.gae_lambda,
        )
        stats = agent.update(
            {
                "states": np.asarray(states),
                "actions": np.asarray(actions),
                "rewards": rewards_np,
                "dones": dones_np,
                "logp": np.asarray(logps),
                "values": values_np,
                "advantages": advantages,
                "returns": returns,
            }
        )
        row = {
            "update": update,
            "mean_reward": float(np.mean(rewards_np)),
            "episode_return": float(np.mean([x[0] for x in completed])) if completed else np.nan,
            "energy_efficiency_bit_per_J": float(np.mean([x[1] for x in completed])) if completed else np.nan,
            "violation_rate": float(np.mean([x[2] for x in completed])) if completed else np.nan,
            **stats,
        }
        history.append(row)
        print(
            f"update={update:04d} reward={row['mean_reward']:.4f} "
            f"EE={row['energy_efficiency_bit_per_J']:.3e} bit/J violation={row['violation_rate']:.3f}"
        )
        if update % 10 == 0 or update == args.updates:
            agent.save(str(args.output / "ppo_psc_uav_lac_v11_ee.npz"))

    csv_path = args.output / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    if args.plot:
        import matplotlib.pyplot as plt

        x = [r["update"] for r in history]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(x, [r["mean_reward"] for r in history])
        axes[0].set(xlabel="PPO update", ylabel="Mean reward", title="Training reward")
        axes[1].plot(x, [r["violation_rate"] for r in history])
        axes[1].set(xlabel="PPO update", ylabel="Violation rate", title="Latency constraint")
        fig.tight_layout()
        save_scheme_figure(fig, args.output / "training_curves.png", dpi=180)


if __name__ == "__main__":
    main()
