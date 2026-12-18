"""Evaluate one shared PPO policy across bandwidths against fixed-rho baselines."""
from scheme_naming import save_scheme_figure

import argparse
import hashlib
import csv
import json
from dataclasses import replace, asdict
from pathlib import Path

import numpy as np

from config import config
from psc_uav_lac import PPOAgent, PSCUAVLACEnv
from psc_uav_lac.baselines import fixed_rho_greedy_action
from psc_uav_lac.env import EnvConfig
from psc_uav_lac.ppo_numpy import PPOConfig


METHODS = [
    ("PPO adaptive rho", None, "black", "-", "o"),
    ("rho = 0.7", 0.7, "#2f7fc1", "-.", "^"),
    ("rho = 0.4", 0.4, "#9b4db1", ":", "D"),
    ("rho = 1.0", 1.0, "#ff2020", "--", "s"),
]


def evaluate(model_path, bandwidth_hz, fixed_rho, episodes, seed0,
             source_env=None, source_ppo=None):
    env_config = replace(source_env if source_env is not None else config.env,
                         bandwidth=bandwidth_hz)
    env = PSCUAVLACEnv(env_config)
    agent = None
    if fixed_rho is None:
        agent = PPOAgent(env.state_dim, env.action_dim,
                         source_ppo if source_ppo is not None else config.ppo)
        agent.load(str(model_path))
    rewards = []
    for episode in range(episodes):
        state = env.reset(seed=seed0 + episode)
        total_reward = 0.0
        done = False
        while not done:
            if fixed_rho is None:
                action, _, _ = agent.act(state, deterministic=True)
            else:
                action = fixed_rho_greedy_action(env, fixed_rho)
            state, reward, done, _ = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
    return float(np.mean(rewards)), float(np.std(rewards))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--run-config", type=Path,
                        help="Training manifest.json or config.json supplying the original environment and PPO settings")
    parser.add_argument(
        "--bandwidths", nargs="+", type=float,
        default=[2.0, 2.2, 2.4, 2.6, 2.8, 3.0],
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument(
        "--output", type=Path,
        default=Path(
            "results/bandwidth_shared_policy_ee_v11_seed42/"
            "bandwidth_shared_policy_comparison.png"
        ),
    )
    args = parser.parse_args()
    if not args.model_path.is_file():
        raise FileNotFoundError(args.model_path)
    source_env, source_ppo = config.env, config.ppo
    if args.run_config is not None:
        saved = json.loads(args.run_config.read_text(encoding="utf-8-sig"))
        if saved.get("model_version") != config.model_version:
            raise ValueError("The saved model version differs from the current environment code")
        env_values = dict(saved.get("environment", saved.get("env", {})))
        ppo_values = saved.get("ppo_config", saved.get("ppo", {}))
        if not env_values or not ppo_values:
            raise ValueError("The training configuration lacks environment or PPO settings")
        for key in ("uav_start", "uav_goal", "bs_position"):
            env_values[key] = tuple(env_values[key])
        env_values["gd_positions"] = tuple(tuple(position) for position in env_values["gd_positions"])
        source_env = EnvConfig(**env_values)
        source_ppo = PPOConfig(**ppo_values)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model_sha256 = hashlib.sha256(args.model_path.read_bytes()).hexdigest()
    rows, series = [], {}
    for label, fixed_rho, _, _, _ in METHODS:
        means, stds = [], []
        for bandwidth_mhz in args.bandwidths:
            mean, std = evaluate(
                args.model_path, bandwidth_mhz * 1e6, fixed_rho,
                args.episodes, args.seed,
                source_env, source_ppo,
            )
            means.append(mean)
            stds.append(std)
            rows.append({
                "method": label,
                "fixed_rho": "adaptive" if fixed_rho is None else fixed_rho,
                "bandwidth_MHz": bandwidth_mhz,
                "mean_total_reward": mean,
                "reward_std": std,
                "episodes": args.episodes,
                "seed_start": args.seed,
                "shared_ppo_model": args.model_path.name,
                "model_sha256": model_sha256,
            })
        series[label] = (np.asarray(means), np.asarray(stds))

    with args.output.with_suffix(".csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment_type": "single shared PPO policy cross-bandwidth evaluation",
        "training_seed": source_env.seed,
        "training_config": args.run_config.name if args.run_config is not None else None,
        "environment": asdict(source_env),
        "ppo_config": asdict(source_ppo),
        "shared_ppo_model": args.model_path.name,
        "model_sha256": model_sha256,
        "bandwidths_MHz": args.bandwidths,
        "test_episodes_per_method_per_bandwidth": args.episodes,
        "test_seed_start": args.seed,
        "interpretation": (
            "All PPO points use the same checkpoint. Fixed-ratio baselines use "
            "greedy resource allocation, so both control and compression differ."
        ),
    }
    (args.output.parent / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 13})
    fig, ax = plt.subplots(figsize=(9.2, 6.7))
    x = np.asarray(args.bandwidths)
    for label, _, color, linestyle, marker in METHODS:
        mean, _ = series[label]
        ax.plot(
            x, mean, color=color, linestyle=linestyle, marker=marker,
            linewidth=2.0, markersize=7, markerfacecolor="white",
            markeredgewidth=1.7, label=label,
        )
    ax.set_xlabel(r"Total bandwidth $B_{\mathrm{total}}$ (MHz)",
                  fontsize=16, fontweight="bold")
    ax.set_ylabel("Total reward", fontsize=16, fontweight="bold")
    ax.set_xticks(x)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", fontsize=13, frameon=True, fancybox=False,
              edgecolor="black", framealpha=1.0)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    save_scheme_figure(fig, args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {args.output.resolve()}")
    print(f"Saved data: {args.output.with_suffix('.csv').resolve()}")


if __name__ == "__main__":
    main()
