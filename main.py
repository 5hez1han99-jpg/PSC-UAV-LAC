"""Command-line entry point for training and evaluating the joint PPO method."""
from scheme_naming import save_scheme_figure

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from config import config
from psc_uav_lac import PPOAgent, PSCUAVLACEnv
from psc_uav_lac.baselines import (
    balanced_action,
    full_offload_action,
    greedy_action,
    local_only_action,
    physics_informed_ppo_prior,
    random_offload_action, ras_rng, ras_spec,
)
from psc_uav_lac.ppo_numpy import compute_gae
from psc_uav_lac.metrics import episode_energy_metrics, system_energy_efficiency


def smooth(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.arange(1, len(values) + 1), values
    kernel = np.ones(window) / window
    return np.arange(window, len(values) + 1), np.convolve(values, kernel, mode="valid")


def evaluate_policy(agent, episodes, seed0, baseline=None):
    env = PSCUAVLACEnv(config.env)
    records, representative_trajectory = [], None
    for episode in range(episodes):
        if baseline == "random":
            rng = ras_rng(seed0 + episode)
        state = env.reset(seed=seed0 + episode)
        total_reward = total_ee = total_latency = total_violation = 0.0
        episode_infos = []
        done, steps = False, 0
        while not done:
            if baseline == "random":
                action = random_offload_action(env, rng)
            elif baseline == "fixed":
                action = balanced_action(env)
            elif baseline == "greedy":
                action = greedy_action(env)
            elif baseline == "full_offload":
                action = full_offload_action(env)
            elif baseline == "local_only":
                action = local_only_action(env)
            else:
                action = agent.act(state, deterministic=True)[0]
            state, reward, done, info = env.step(action)
            total_reward += reward
            total_ee += info["mean_energy_efficiency"]
            episode_infos.append(info)
            total_latency += info["mean_latency"]
            total_violation += info["violation_rate"]
            steps += 1
        if representative_trajectory is None:
            representative_trajectory = env.get_trajectory()
        records.append(
            {
                "reward": total_reward,
                **episode_energy_metrics(episode_infos),
                "latency": total_latency / steps,
                "violation_rate": total_violation / steps,
                "flight_distance": env.flight_distance,
            }
        )
    summary = {
        key: float(np.mean([row[key] for row in records]))
        for key in records[0]
    }
    summary["reward_std"] = float(np.std([row["reward"] for row in records]))
    summary["system_energy_efficiency_episode_mean_bit_per_J"] = summary[
        "system_energy_efficiency_bit_per_J"
    ]
    summary["total_completed_bits"] = sum(row["total_completed_bits"] for row in records)
    summary["total_energy_J"] = sum(row["total_energy_J"] for row in records)
    summary["system_energy_efficiency_bit_per_J"] = system_energy_efficiency(
        summary["total_completed_bits"], summary["total_energy_J"],
    )
    return summary, representative_trajectory


def evaluate_baselines():
    results = {}
    for name, key in [
        ("Random Strategy", "random"),
        ("Fixed Strategy", "fixed"),
        ("Greedy Strategy", "greedy"),
        ("Full Offloading", "full_offload"),
    ]:
        results[name], _ = evaluate_policy(
            None,
            config.baseline_eval_episodes,
            config.seed + 10000,
            baseline=key,
        )
        print(
            f"Baseline {name:20s}: reward={results[name]['reward']:.4f}, "
            f"violation={results[name]['violation_rate']:.3f}"
        )
    return results


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_training_snapshot(run_dir, history, baselines, initial_reward, episode):
    """Save one cumulative reward figure at episode 0 and every plot interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snapshot_dir = run_dir / "plots" / "checkpoints"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    rewards = np.asarray([row["episode_reward"] for row in history], dtype=float)
    if rewards.size:
        raw_x = np.arange(1, rewards.size + 1)
        smooth_x, smooth_y = smooth(rewards, config.moving_average_window)
    else:
        raw_x = np.asarray([0], dtype=int)
        rewards = np.asarray([initial_reward], dtype=float)
        smooth_x, smooth_y = raw_x, rewards

    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.plot(raw_x, rewards, color="#8fb8d8", alpha=0.42, linewidth=0.75,
            label="PPO (Total Reward)")
    ax.plot(smooth_x, smooth_y, color="red", linewidth=2.5,
            label=f"PPO (Moving Avg, w={config.moving_average_window})")
    if episode == 0:
        ax.scatter([0], [initial_reward], color="red", s=55, zorder=5,
                   label="Initial PPO evaluation")
    styles = {
        "Random Strategy": ("#2ca02c", "--"),
        "Fixed Strategy": ("#ff9f1c", "-."),
        "Greedy Strategy": ("#bc44cc", ":"),
        "Full Offloading": ("#b94a48", "--"),
    }
    for name, (color, line_style) in styles.items():
        value = baselines[name]["reward"]
        ax.axhline(value, color=color, linestyle=line_style, linewidth=1.8,
                   label=f"{name} ({value:.1f})")
    reference_values = [baselines[name]["reward"] for name in styles]
    y_min = min(float(np.min(rewards)), *reference_values)
    y_max = max(float(np.max(smooth_y)), *reference_values)
    margin = max(8.0, 0.08 * (y_max - y_min))
    ax.set_xlim(0, max(config.plot_interval, episode))
    ax.set_ylim(y_min - margin, min(5.0, y_max + margin))
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title(f"PPO Training Progress — Episode {episode}", fontsize=16, pad=12)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", framealpha=0.88)
    fig.tight_layout()
    snapshot_path = snapshot_dir / f"training_reward_episode_{episode:05d}.png"
    save_scheme_figure(fig, snapshot_path, dpi=180)
    plt.close(fig)
    print(f"Saved training snapshot: {snapshot_path}")


def plot_results(run_dir, history, baselines, comparisons, trajectory, eval_history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = run_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(history) + 1)
    rewards = np.asarray([row["episode_reward"] for row in history], dtype=float)

    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.plot(
        episodes,
        rewards,
        color="#8fb8d8",
        alpha=0.42,
        linewidth=0.75,
        label="PPO (Total Reward)",
    )
    sx, sy = smooth(rewards, config.moving_average_window)
    ax.plot(
        sx,
        sy,
        color="red",
        linewidth=2.5,
        label=f"PPO (Moving Avg, w={config.moving_average_window})",
    )

    styles = {
        "Random Strategy": ("#2ca02c", "--"),
        "Fixed Strategy": ("#ff9f1c", "-."),
        "Greedy Strategy": ("#bc44cc", ":"),
        "Full Offloading": ("#b94a48", "--"),
    }
    for name, (color, line_style) in styles.items():
        value = baselines[name]["reward"]
        ax.axhline(
            value,
            color=color,
            linestyle=line_style,
            linewidth=2.0,
            label=f"{name} ({value:.1f})",
        )
    all_reference_values = [baselines[name]["reward"] for name in styles]
    y_min = min(float(np.min(rewards)), *all_reference_values)
    y_max = max(float(np.max(sy)), *all_reference_values)
    margin = max(8.0, 0.08 * (y_max - y_min))
    ax.set_ylim(y_min - margin, min(5.0, y_max + margin))
    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Total Reward", fontsize=12)
    ax.set_title("Final Training Rewards", fontsize=16, pad=12)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", framealpha=0.88)
    fig.tight_layout()
    save_scheme_figure(fig, plot_dir / "final_training_rewards.png", dpi=220)
    plt.close(fig)

    names = list(comparisons)
    rewards_cmp = [comparisons[n]["reward"] for n in names]
    violations = [100.0 * comparisons[n]["violation_rate"] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = ["#d62728", "#2ca02c", "#ff9f1c", "#bc44cc", "#b94a48"]
    axes[0].bar(names, rewards_cmp, color=colors)
    axes[0].set_title("Average total reward (higher is better)")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(names, violations, color=colors)
    axes[1].set_title("Latency violation rate (lower is better)")
    axes[1].set_ylabel("Percent")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_scheme_figure(fig, plot_dir / "final_method_comparison.png", dpi=220)
    plt.close(fig)

    t = np.asarray(trajectory)
    c = config.env
    reference_xy = np.linspace(np.asarray(c.uav_start), np.asarray(c.uav_goal), c.n_slots)
    reference = np.column_stack(
        (reference_xy, np.full(c.n_slots, c.uav_altitude))
    )
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(
        reference[:, 0], reference[:, 1], reference[:, 2],
        "--", color="#777777", linewidth=1.6, label="Straight reference route",
    )
    ax.plot(
        t[:, 0], t[:, 1], t[:, 2], "o-", color="#d62728",
        linewidth=2.4, markersize=4.5, label="Adaptive optimized trajectory",
    )
    start, goal = np.asarray(c.uav_start), np.asarray(c.uav_goal)
    gd = np.asarray(c.gd_positions)
    bs = np.asarray(c.bs_position)
    ax.scatter(gd[:, 0], gd[:, 1], np.zeros(len(gd)), marker="^", color="#2ca02c", s=55, label="UEs")
    ax.scatter(bs[0], bs[1], 0.0, marker="s", color="#1f77b4", s=65, label="Cloud server")
    ax.scatter(start[0], start[1], c.uav_altitude, color="black", s=70, label="Start")
    ax.scatter(goal[0], goal[1], c.uav_altitude, color="orange", s=70, label="Destination")
    ax.set(xlabel="East x (m)", ylabel="North y (m)", zlabel="Altitude (m)", title="Adaptive UAV Trajectory in the LAC")
    ax.set_xlim(0, max(c.area_x, 1.05 * bs[0]))
    ax.set_ylim(0, max(c.area_y, 1.05 * bs[1]))
    ax.set_zlim(0, 1.25 * c.uav_altitude)
    ax.legend()
    fig.tight_layout()
    save_scheme_figure(fig, plot_dir / "final_uav_trajectory.png", dpi=220)
    plt.close(fig)


def train(args):
    config.num_episodes = args.num_episodes
    config.seed = args.seed
    config.eval_episodes = args.eval_episodes
    config.eval_interval = args.eval_interval
    config.env.seed = args.seed
    if args.bandwidth_mhz is not None:
        config.env.bandwidth = args.bandwidth_mhz * 1e6
    config.ppo.seed = args.seed + 1
    config.ppo.actor_lr = args.actor_lr
    config.use_physics_prior = args.physics_prior
    config.validate()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lr_tag = f"{args.actor_lr:.0e}".replace("+", "")
    bw_tag = f"_bw{config.env.bandwidth / 1e6:g}MHz"
    run_dir = Path("results") / "ppo_runs" / (
        f"{stamp}_train_ppo_v11_ee_seed{args.seed}_actorlr{lr_tag}{bw_tag}"
    )
    for sub in ["logs", "models", "plots"]:
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    run_config = config.to_dict()
    run_config["ras"] = ras_spec()
    run_config["baseline_seed_start"] = config.seed + 10000
    run_config["initial_model"] = (
        args.init_model.name if args.init_model is not None else None
    )
    run_config["exploration_start_episode"] = args.exploration_start_episode
    (run_dir / "config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Run directory: {run_dir}")
    baselines = evaluate_baselines()
    (run_dir / "baseline_results.json").write_text(
        json.dumps(baselines, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    env = PSCUAVLACEnv(config.env)
    agent = PPOAgent(env.state_dim, env.action_dim, config.ppo)
    if args.init_model is not None:
        agent.load(str(args.init_model))
    elif config.use_physics_prior:
        agent.actor.params[-1][...] = physics_informed_ppo_prior(env)
    history, rollout, eval_history = [], [], []
    initial_eval, _ = evaluate_policy(agent, config.eval_episodes, config.seed + 20000)
    eval_history.append({"episode": 0, **initial_eval})
    (run_dir / "initial_evaluation.json").write_text(
        json.dumps(initial_eval, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    best_eval = initial_eval["reward"]
    agent.save(str(run_dir / "models" / "best_model.npz"))
    if args.init_model is not None:
        initialization = f"warm-started from {args.init_model}"
    else:
        initialization = "physics-informed" if config.use_physics_prior else "random"
    print(f"{initialization.capitalize()} PPO initialization: reward={best_eval:.3f}")
    save_training_snapshot(run_dir, history, baselines, best_eval, episode=0)
    episodes_per_rollout = max(1, config.rollout_steps // config.env.n_slots)
    exploration_std = agent.set_exploration_by_episode(args.exploration_start_episode)
    for episode in range(1, config.num_episodes + 1):
        # Hold exploration fixed inside each complete on-policy rollout.
        if (episode - 1) % episodes_per_rollout == 0:
            exploration_std = agent.set_exploration_by_episode(
                args.exploration_start_episode + episode - 1
            )
        state = env.reset()
        done = False
        ep_reward = ep_ee = ep_latency = ep_vio = 0.0
        while not done:
            action, logp, value = agent.act(state)
            next_state, reward, done, info = env.step(action)
            rollout.append((state, action, reward, done, logp, value))
            state = next_state
            ep_reward += reward
            ep_ee += info["mean_energy_efficiency"]
            ep_latency += info["mean_latency"]
            ep_vio += info["violation_rate"]
        row = {
            "episode": episode,
            "episode_reward": ep_reward,
            "energy_efficiency_bit_per_J": ep_ee / config.env.n_slots,
            "mean_latency_s": ep_latency / config.env.n_slots,
            "violation_rate": ep_vio / config.env.n_slots,
            "flight_distance_m": env.flight_distance,
            "exploration_std": exploration_std,
        }
        history.append(row)

        if episode % config.plot_interval == 0:
            save_training_snapshot(
                run_dir, history, baselines, initial_eval["reward"], episode
            )

        if len(rollout) >= config.rollout_steps:
            states, actions, rewards, dones, logps, values = map(np.asarray, zip(*rollout))
            advantages, returns = compute_gae(
                rewards, values, dones, 0.0, agent.cfg.gamma, agent.cfg.gae_lambda
            )
            stats = agent.update(
                {"states": states, "actions": actions, "rewards": rewards, "dones": dones,
                 "logp": logps, "values": values, "advantages": advantages, "returns": returns}
            )
            rollout.clear()
        else:
            stats = None

        if episode % config.eval_interval == 0:
            evaluation, _ = evaluate_policy(agent, config.eval_episodes, config.seed + 20000)
            eval_history.append({"episode": episode, **evaluation})
            if evaluation["reward"] > best_eval:
                best_eval = evaluation["reward"]
                agent.save(str(run_dir / "models" / "best_model.npz"))
            recent = np.mean([
                r["episode_reward"]
                for r in history[-config.moving_average_window:]
            ])
            update_text = f", kl={stats['approx_kl']:.4f}" if stats else ""
            print(
                f"Episode {episode:5d}/{config.num_episodes}: "
                f"train_avg{config.moving_average_window}={recent:.3f}, "
                f"fixed_eval={evaluation['reward']:.3f}, violation={evaluation['violation_rate']:.3f}, "
                f"exploration_std={exploration_std:.3f}{update_text}"
            )

    if rollout:
        states, actions, rewards, dones, logps, values = map(np.asarray, zip(*rollout))
        advantages, returns = compute_gae(rewards, values, dones, 0.0, agent.cfg.gamma, agent.cfg.gae_lambda)
        agent.update({"states": states, "actions": actions, "rewards": rewards, "dones": dones,
                      "logp": logps, "values": values, "advantages": advantages, "returns": returns})
    agent.save(str(run_dir / "models" / "final_model.npz"))
    save_csv(run_dir / "logs" / "training_metrics.csv", history)
    if eval_history:
        save_csv(run_dir / "logs" / "fixed_evaluation.csv", eval_history)

    # Compare the best policy on the exact same episode seeds as the baselines.
    best_path = run_dir / "models" / "best_model.npz"
    if best_path.exists():
        agent.load(str(best_path))
    ppo_result, trajectory = evaluate_policy(
        agent, config.baseline_eval_episodes, config.seed + 10000
    )
    comparisons = {"PPO (ours)": ppo_result, **baselines}
    (run_dir / "comparison_results.json").write_text(
        json.dumps(comparisons, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_results(run_dir, history, baselines, comparisons, trajectory, eval_history)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))
    print(f"Finished. Results and figures: {run_dir}")


def test_mode():
    config.validate()
    env = PSCUAVLACEnv(config.env)
    agent = PPOAgent(env.state_dim, env.action_dim, config.ppo)
    state = env.reset(seed=config.seed)
    total = 0.0
    for _ in range(config.env.n_slots):
        action, _, _ = agent.act(state)
        state, reward, done, info = env.step(action)
        total += reward
    assert done and env.check_static_constraints(info["decision"])
    assert env.check_trajectory_constraints()
    print(f"Smoke test passed: reward={total:.4f}, distance={env.flight_distance:.2f} m")


def main():
    parser = argparse.ArgumentParser(description="PSCom UAV-BS joint PPO simulation")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--num_episodes", type=int, default=config.num_episodes)
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--actor_lr", type=float, default=config.ppo.actor_lr)
    parser.add_argument(
        "--eval_episodes", type=int, default=config.eval_episodes,
        help="number of fixed validation episodes used to select the best checkpoint",
    )
    parser.add_argument(
        "--eval_interval", type=int, default=config.eval_interval,
        help="checkpoint validation interval in training episodes",
    )
    parser.add_argument(
        "--bandwidth_mhz", type=float,
        help="override total bandwidth in MHz for an independent training run",
    )
    parser.add_argument(
        "--physics_prior", action="store_true",
        help="initialize the actor from the physics heuristic instead of random weights",
    )
    parser.add_argument(
        "--init_model", type=Path,
        help="warm-start PPO from a previous bandwidth checkpoint",
    )
    parser.add_argument(
        "--exploration_start_episode", type=int, default=0,
        help="exploration-schedule offset; use the decay horizon for low-noise fine-tuning",
    )
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    else:
        test_mode()


if __name__ == "__main__":
    main()
