"""Train PPO/DQN and trajectory-ablation policies versus number of users."""
from scheme_naming import save_scheme_figure

import argparse
import csv
import json
import re
import time
from collections import deque
from dataclasses import asdict, replace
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
    partial_offload_action,
    physics_informed_ppo_prior,
    random_offload_action,
    ras_rng,
    ras_spec,
)
from psc_uav_lac.ppo_numpy import Adam, MLP, compute_gae
from psc_uav_lac.metrics import episode_energy_metrics, system_energy_efficiency


# Nested deployments retain the first K UE positions when UE K+1 is added.
USER_POOL = config.user_count_user_pool
METHOD_ORDER = ("PPO", "Trajectory ablation", "DQN", "Random action")
# Minimum improvement over the saved validation score, in episode reward units.
PPO_CHECKPOINT_MARGIN = 0.1
DQN_CHECKPOINT_MARGIN = 0.0
RESULTS_ROOT = Path("results")
RUNS_ROOT = RESULTS_ROOT / "runs"
EVALUATES_ROOT = RESULTS_ROOT / "evaluates"
USER_COUNT_BANDWIDTH_HZ = config.user_count_bandwidth


def number_tag(value):
    """Filesystem-safe compact number, e.g. 0.046 -> 0p046."""
    return f"{value:g}".replace(".", "p").replace("-", "m").replace("+", "")


def model_tag():
    match = re.search(r"v\d+", config.model_version.lower())
    return "pscuav" + (match.group(0) if match else "model")


def user_count_tag(user_counts):
    values = sorted(set(user_counts))
    if len(values) == 1:
        return f"k{values[0]}"
    return f"k{values[0]}to{values[-1]}"


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def json_ready(value):
    """Normalize dataclass and tuple values exactly as stored in JSON."""
    return json.loads(json.dumps(value, ensure_ascii=False))


def effective_ppo_config(seed):
    return replace(config.ppo, seed=seed + 1)


def experiment_signature(seed):
    """Parameters that must agree before saved evaluations may be combined."""
    shared_env = asdict(config.env)
    for key in ("k_users", "gd_positions", "bandwidth", "seed"):
        shared_env.pop(key)
    return json_ready({
        "model_version": config.model_version,
        "training_seed": seed,
        "checkpoint_margin": {
            "ppo": PPO_CHECKPOINT_MARGIN,
            "trajectory_ablation": PPO_CHECKPOINT_MARGIN,
            "dqn": DQN_CHECKPOINT_MARGIN,
        },
        "validation_episodes": config.eval_episodes,
        "validation_interval": config.eval_interval,
        "rollout_steps": config.rollout_steps,
        "training_episodes": config.num_episodes,
        "user_pool": USER_POOL,
        "user_count_bandwidth_Hz": USER_COUNT_BANDWIDTH_HZ,
        "shared_environment": shared_env,
        "ppo": asdict(effective_ppo_config(seed)),
        "ppo_initialization": (
            "physics_prior" if config.use_physics_prior else "random"
        ),
        "dqn": asdict(config.dqn),
        "ras": ras_spec(),
        "evaluation_seed_start": 30000,
    })


def make_training_run(method, cfg, k, args):
    if method in ("ppo", "trajectory_ablation"):
        motion_tag = "motionadaptive" if method == "ppo" else "motionfixedstraight"
        init_tag = "initphysics" if config.use_physics_prior else "initrandom"
        details = (
            f"alr{number_tag(config.ppo.actor_lr)}_clr{number_tag(config.ppo.critic_lr)}_"
            f"rhoadaptive_{motion_tag}_{init_tag}_ep{args.training_episodes}"
        )
    else:
        details = (
            f"lr{number_tag(config.dqn.learning_rate)}_"
            f"a{config.dqn.action_count}_coarse_partial"
            f"{number_tag(config.dqn.partial_local_share)}_fullrho"
            f"{number_tag(config.dqn.full_offload_rho)}_"
            f"ep{args.training_episodes}"
        )
    name = (
        f"{timestamp()}_train_{method}_{model_tag()}_k{k}_rb{cfg.n_rbs}_"
        f"bw{number_tag(cfg.bandwidth / 1e6)}MHz_p{number_tag(cfg.p_max)}_"
        f"{details}_seed{args.seed}"
    )
    run_dir = RUNS_ROOT / name
    for child in ("models", "logs", "plots"):
        (run_dir / child).mkdir(parents=True, exist_ok=False)
    return run_dir


def latest_training_run(method, k, cfg, args):
    candidates = sorted(
        RUNS_ROOT.glob(f"*_train_{method}_{model_tag()}_k{k}_*"),
        key=lambda path: path.name,
        reverse=True,
    )
    for candidate in candidates:
        model_path = candidate / "models" / "best_model.npz"
        manifest_path = candidate / "manifest.json"
        if not (model_path.is_file() and manifest_path.is_file()):
            continue
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            metadata.get("method") == method
            and metadata.get("model_version") == config.model_version
            and metadata.get("users") == k
            and metadata.get("seed") == args.seed
            and metadata.get("episodes") == args.training_episodes
            and metadata.get("resource_blocks_per_band") == cfg.n_rbs
            and metadata.get("bandwidth_Hz") == cfg.bandwidth
            and metadata.get("environment") == json_ready(asdict(cfg))
            and (
                method not in ("ppo", "trajectory_ablation")
                or (
                    metadata.get("ppo_config")
                    == json_ready(asdict(effective_ppo_config(args.seed)))
                    and metadata.get("initialization") == (
                        "physics_prior" if config.use_physics_prior else "random"
                    )
                )
            )
            and (
                method != "dqn"
                or metadata.get("dqn_config") == json_ready(asdict(config.dqn))
            )
        ):
            return candidate
    return None


def make_evaluation_dir(method_names, user_counts, args):
    method_tag = "comparison" if len(method_names) > 1 else next(iter(method_names))
    name = (
        f"{timestamp()}_evaluate_{method_tag}_{model_tag()}_"
        f"{user_count_tag(user_counts)}_rb{config.env.n_rbs}_"
        f"bw{number_tag(USER_COUNT_BANDWIDTH_HZ / 1e6)}MHz_"
        f"eval{args.eval_episodes}_seed{args.seed}"
    )
    path = EVALUATES_ROOT / name
    (path / "plots").mkdir(parents=True, exist_ok=False)
    return path


def training_paths(run_dir):
    return {
        "model": run_dir / "models" / "best_model.npz",
        "convergence": run_dir / "logs" / "convergence.csv",
        "training": run_dir / "logs" / "training_rewards.csv",
        "plot": run_dir / "plots" / "convergence.png",
        "baselines": run_dir / "logs" / "baseline_rewards.csv",
    }


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_training_logs(paths, episode_rewards, validation, baselines):
    """Persist partial progress so an interrupted long run remains inspectable."""
    with paths["convergence"].open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "validation_reward"])
        writer.writeheader()
        writer.writerows(validation)
    with paths["training"].open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "total_reward"])
        writer.writeheader()
        writer.writerows(
            {"episode": i, "total_reward": reward}
            for i, reward in enumerate(episode_rewards, start=1)
        )
    with paths["baselines"].open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "total_reward"])
        writer.writeheader()
        writer.writerows(
            {"method": name, "total_reward": reward}
            for name, reward in baselines.items()
        )


def plot_training_progress(episode_rewards, baselines, output, current_episode, total_episodes):
    """Paper-style convergence plot used by every trainable method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rewards = np.asarray(episode_rewards, dtype=float)
    plt.rcParams.update({"font.family": "serif", "font.size": 12})
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    if rewards.size:
        episodes = np.arange(1, rewards.size + 1)
        ax.plot(
            episodes, rewards, color="#9ec9eb", alpha=0.42, linewidth=0.75,
            label="Training reward",
        )
        window = min(config.moving_average_window, rewards.size)
        smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(
            np.arange(window, rewards.size + 1), smooth,
            color="red", linewidth=2.5, label=f"Moving average (w={window})",
        )

    baseline_styles = {
        "Random Strategy": ("#2ca02c", "--"),
        "Fixed Strategy": ("#ff8c00", "-."),
        "Greedy Strategy": ("#c23bd6", ":"),
        "Full Offloading": ("#b94a48", "--"),
    }
    # Checkpoint figures zoom to the progress completed so far; the final
    # figure naturally spans the full configured training horizon.
    x_end = max(config.plot_interval, current_episode)
    for name, reward in baselines.items():
        color, linestyle = baseline_styles[name]
        ax.hlines(
            reward, 0, x_end, color=color, linestyle=linestyle,
            linewidth=1.8, label=f"{name} ({reward:.1f})",
        )
    ax.set_title(
        "Final Training Rewards" if current_episode >= total_episodes
        else f"Training Rewards (Episode {current_episode})"
    )
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_xlim(0, x_end)
    ax.grid(True, alpha=0.28)
    ax.legend(loc="lower right", fontsize=10, frameon=True)
    fig.tight_layout()
    save_scheme_figure(fig, output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_reference_baselines(cfg, straight, episodes=50, seed0=40000):
    """Training diagnostics. RAS always uses its full action, including motion."""
    policies = {
        "Fixed Strategy": balanced_action,
        "Greedy Strategy": greedy_action,
        "Full Offloading": full_offload_action,
    }
    results = {"Random Strategy": evaluate_random(cfg, episodes, seed0)[0]}
    for name, policy in policies.items():
        totals = []
        for episode in range(episodes):
            env = PSCUAVLACEnv(cfg)
            env.reset(seed=seed0 + episode)
            done, total = False, 0.0
            while not done:
                action = policy(env)
                _, reward, done, _ = env.step(expand_action(action, env, straight))
                total += reward
            totals.append(total)
        results[name] = float(np.mean(totals))
    return results


def env_config(k, seed=42):
    # The sweep uses its own total bandwidth and the first K positions in USER_POOL.
    if not 1 <= k <= len(USER_POOL):
        raise ValueError(f"user count must be between 1 and {len(USER_POOL)}")
    return replace(
        config.env, k_users=k, bandwidth=USER_COUNT_BANDWIDTH_HZ,
        gd_positions=USER_POOL[:k], seed=seed
    )


def expand_action(raw, env, straight):
    """FUT removes the learned motion output and uses a fixed -20 logit.

    Its sigmoid is about 2e-9, so the feedback gain is numerically near zero.
    """
    if not straight:
        return raw
    if np.asarray(raw).size == env.action_dim:
        action = np.asarray(raw, dtype=np.float32).copy()
        action[env.slices["motion"]] = -20.0
        return action
    action = np.zeros(env.action_dim, dtype=np.float32)
    motion_start = env.slices["motion"].start
    action[:motion_start] = raw
    action[env.slices["motion"]] = -20.0
    return action


def _evaluate_policy(cfg, policy, episodes, seed0, include_ee):
    """Matched episodes: distinguish mean user EE from pooled system D/E.

    With include_ee, return reward mean/std, system EE (Mbit/J),
    mean per-user per-slot EE (Mbit/J), and timeout rate.
    """
    if episodes <= 0:
        raise ValueError("evaluation episodes must be positive")
    env = PSCUAVLACEnv(cfg)
    rewards, records, timeout_rates = [], [], []
    for episode in range(episodes):
        rng = ras_rng(seed0 + episode)
        state = env.reset(seed=seed0 + episode)
        total, done, infos = 0.0, False, []
        while not done:
            action = policy(env, state, rng)
            state, reward, done, info = env.step(action)
            total += reward
            infos.append(info)
        rewards.append(total)
        if include_ee:
            records.append(episode_energy_metrics(infos))
            timeout_rates.append(float(np.mean([x["violation_rate"] for x in infos])))
    summary = (float(np.mean(rewards)), float(np.std(rewards)))
    if not include_ee:
        return summary
    sys_ee = system_energy_efficiency(
        sum(row["total_completed_bits"] for row in records),
        sum(row["total_energy_J"] for row in records),
    )
    return (
        *summary, 1e-6 * sys_ee,
        1e-6 * float(np.mean([row["energy_efficiency_bit_per_J"] for row in records])),
        float(np.mean(timeout_rates)),
    )


def evaluate_ppo(agent, cfg, straight, episodes, seed0, include_ee=False):
    return _evaluate_policy(
        cfg, lambda env, state, rng: expand_action(
            agent.act(state, deterministic=True)[0], env, straight
        ), episodes, seed0, include_ee,
    )


def evaluate_paired_trajectory_ablation(agent, cfg, episodes, seed0):
    """Replay PPO's non-motion decisions on a straight route.

    The two returns share task arrivals, BS fading, and every communication /
    computation decision.  Only the UAV motion output is removed, so the gap is
    attributable to trajectory adaptation rather than independent training.
    """
    env = PSCUAVLACEnv(cfg)
    adaptive_rewards, straight_rewards = [], []
    for episode in range(episodes):
        seed = seed0 + episode
        state, done, total, actions = env.reset(seed=seed), False, 0.0, []
        while not done:
            action = agent.act(state, deterministic=True)[0]
            actions.append(action.copy())
            state, reward, done, _ = env.step(action)
            total += reward
        adaptive_rewards.append(total)

        env.reset(seed=seed)
        done, total = False, 0.0
        for action in actions:
            straight_action = action.copy()
            straight_action[env.slices["motion"]] = -20.0
            _, reward, done, _ = env.step(straight_action)
            total += reward
        straight_rewards.append(total)
    return (
        (float(np.mean(adaptive_rewards)), float(np.std(adaptive_rewards))),
        (float(np.mean(straight_rewards)), float(np.std(straight_rewards))),
    )


def train_ppo(cfg, episodes, straight, output, seed=42):
    paths = training_paths(output.parent.parent) if output.parent.name == "models" else {
        "convergence": output.with_name(output.stem + "_convergence.csv"),
        "training": output.with_name(output.stem + "_training_rewards.csv"),
        "plot": output.with_name(output.stem + "_convergence.png"),
        "baselines": output.with_name(output.stem + "_baseline_rewards.csv"),
    }
    env = PSCUAVLACEnv(cfg)
    action_dim = env.action_dim - (1 if straight else 0)
    ppo_cfg = effective_ppo_config(seed)
    agent = PPOAgent(env.state_dim, action_dim, ppo_cfg)
    # The optional heuristic initializes the actor output bias only.
    if config.use_physics_prior:
        prior = physics_informed_ppo_prior(env)
        agent.actor.params[-1][...] = prior[:-1] if straight else prior
    validation_episodes = config.eval_episodes
    print("  Evaluating reference strategies before training...", flush=True)
    baselines = evaluate_reference_baselines(
        cfg, straight, episodes=config.baseline_eval_episodes, seed0=40000
    )
    print(
        "  Baselines: " + ", ".join(
            f"{name}={reward:.3f}" for name, reward in baselines.items()
        ), flush=True,
    )
    best, _ = evaluate_ppo(agent, cfg, straight, validation_episodes, 20000)
    agent.save(str(output))
    rollout, episode_rewards, validation = [], [], []
    latest_validation = best
    episodes_per_rollout = max(1, config.rollout_steps // cfg.n_slots)
    start_time = time.perf_counter()
    save_training_logs(paths, episode_rewards, validation, baselines)
    plot_training_progress(
        episode_rewards, baselines,
        output.parent.parent / "plots" / "convergence_ep0000.png"
        if output.parent.name == "models" else paths["plot"],
        0, episodes,
    )
    for episode in range(1, episodes + 1):
        if (episode - 1) % episodes_per_rollout == 0:
            agent.set_exploration_by_episode(episode - 1)
        state, done, episode_reward = env.reset(), False, 0.0
        while not done:
            raw, logp, value = agent.act(state)
            next_state, reward, done, _ = env.step(expand_action(raw, env, straight))
            rollout.append((state, raw, reward, done, logp, value))
            state = next_state
            episode_reward += reward
        episode_rewards.append(episode_reward)
        if episode == 1:
            elapsed = time.perf_counter() - start_time
            speed = 1.0 / max(elapsed, 1e-9)
            eta = (episodes - 1) / max(speed, 1e-9)
            print(
                f"  Episode {episode:5d}/{episodes} | "
                f"reward={episode_reward:9.3f} | "
                f"MA{config.moving_average_window}={episode_reward:9.3f} | "
                f"speed={speed:6.2f} ep/s | ETA={format_duration(eta)}",
                flush=True,
            )
        if len(rollout) >= config.rollout_steps:
            states, actions, rewards, dones, logps, values = map(
                np.asarray, zip(*rollout)
            )
            advantages, returns = compute_gae(
                rewards, values, dones, 0.0, agent.cfg.gamma, agent.cfg.gae_lambda
            )
            agent.update({
                "states": states, "actions": actions, "rewards": rewards,
                "dones": dones, "logp": logps, "values": values,
                "advantages": advantages, "returns": returns,
            })
            rollout.clear()
        if episode % config.eval_interval == 0:
            score, _ = evaluate_ppo(
                agent, cfg, straight, validation_episodes, 20000
            )
            latest_validation = score
            validation.append({"episode": episode, "validation_reward": score})
            if score > best + PPO_CHECKPOINT_MARGIN:
                best = score
                agent.save(str(output))
        if episode % config.plot_interval == 0:
            elapsed = time.perf_counter() - start_time
            speed = episode / max(elapsed, 1e-9)
            eta = (episodes - episode) / max(speed, 1e-9)
            recent = float(np.mean(
                episode_rewards[-config.moving_average_window:]
            ))
            print(
                f"  Episode {episode:5d}/{episodes} | "
                f"reward={episode_reward:9.3f} | "
                f"MA{config.moving_average_window}={recent:9.3f} | "
                f"validation={latest_validation:9.3f} | "
                f"speed={speed:6.2f} ep/s | "
                f"elapsed={format_duration(elapsed)} | ETA={format_duration(eta)}",
                flush=True,
            )
            save_training_logs(paths, episode_rewards, validation, baselines)
            if output.parent.name == "models":
                snapshot = (
                    output.parent.parent / "plots" /
                    f"convergence_ep{episode:04d}.png"
                )
                plot_training_progress(
                    episode_rewards, baselines, snapshot, episode, episodes
                )
    agent.load(str(output))
    save_training_logs(paths, episode_rewards, validation, baselines)
    plot_training_progress(
        episode_rewards, baselines, paths["plot"], episodes, episodes
    )
    return agent


def set_rho(action, env, rho):
    probability = np.clip((rho - env.cfg.rho_min) / (1.0 - env.cfg.rho_min), 1e-6, 1 - 1e-6)
    action = action.copy()
    action[env.slices["rho"]] = np.log(probability / (1.0 - probability))
    return action


def dqn_macro_action(env, index):
    """Decode one template index for all UEs in this slot.

    Indices 0..4 denote local, balanced (rho 0.4 or 0.7), partial and
    near-full offloading. Only DQNO uses this discrete action set.
    """
    if index == 0:
        return local_only_action(env)
    if index == 1:
        return set_rho(balanced_action(env), env, 0.4)
    if index == 2:
        return set_rho(balanced_action(env), env, 0.7)
    if index == 3:
        return set_rho(
            partial_offload_action(env, config.dqn.partial_local_share),
            env, config.dqn.full_offload_rho
        )
    if index == 4:
        return set_rho(
            full_offload_action(env), env, config.dqn.full_offload_rho
        )
    raise ValueError(f"invalid DQN macro-action index: {index}")


class DQNAgent:
    def __init__(self, state_dim, seed=42, dqn_cfg=None):
        self.cfg = dqn_cfg or config.dqn
        self.rng = np.random.default_rng(seed)
        self.actions = self.cfg.action_count
        self.online = MLP(
            state_dim, self.cfg.hidden_size, self.actions, self.rng
        )
        self.target = MLP(
            state_dim, self.cfg.hidden_size, self.actions, self.rng
        )
        self.sync()
        self.optimizer = Adam(self.online.params, self.cfg.learning_rate)

    def sync(self):
        for dst, src in zip(self.target.params, self.online.params):
            dst[...] = src

    def act(self, state, epsilon=0.0):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.actions))
        return int(np.argmax(self.online.forward(np.asarray(state)[None, :])[0]))

    def update(self, batch):
        states, actions, rewards, next_states, dones = batch
        target = rewards + self.cfg.gamma * (1.0 - dones) * np.max(
            self.target.forward(next_states), axis=1
        )
        q, cache = self.online.forward(states, cache=True)
        error = q[np.arange(len(states)), actions] - target
        grad = np.zeros_like(q)
        grad[np.arange(len(states)), actions] = error / len(states)
        self.optimizer.step(self.online.params, self.online.backward(grad, cache), 1.0)

    def save(self, path):
        np.savez_compressed(path, **{f"q_{i}": p for i, p in enumerate(self.online.params)})

    def load(self, path):
        data = np.load(path)
        for i, param in enumerate(self.online.params):
            param[...] = data[f"q_{i}"]
        self.sync()


def evaluate_dqn(agent, cfg, episodes, seed0, include_ee=False):
    return _evaluate_policy(
        cfg, lambda env, state, rng: dqn_macro_action(env, agent.act(state)),
        episodes, seed0, include_ee,
    )


def train_dqn(cfg, episodes, output, seed=42):
    paths = training_paths(output.parent.parent) if output.parent.name == "models" else {
        "convergence": output.with_name(output.stem + "_convergence.csv"),
        "training": output.with_name(output.stem + "_training_rewards.csv"),
        "plot": output.with_name(output.stem + "_convergence.png"),
        "baselines": output.with_name(output.stem + "_baseline_rewards.csv"),
    }
    env = PSCUAVLACEnv(cfg)
    agent = DQNAgent(env.state_dim, seed=seed + 101, dqn_cfg=config.dqn)
    replay = deque(maxlen=config.dqn.replay_capacity)
    print("  Evaluating reference strategies before training...", flush=True)
    baselines = evaluate_reference_baselines(
        cfg, False, episodes=config.baseline_eval_episodes, seed0=40000
    )
    print(
        "  Baselines: " + ", ".join(
            f"{name}={reward:.3f}" for name, reward in baselines.items()
        ), flush=True,
    )
    best, _ = evaluate_dqn(agent, cfg, config.eval_episodes, 20000)
    agent.save(str(output))
    steps = 0
    episode_rewards, validation = [], []
    latest_validation = best
    decay_steps = max(
        1, int(
            episodes * env.cfg.n_slots * config.dqn.epsilon_decay_fraction
        )
    )
    start_time = time.perf_counter()
    save_training_logs(paths, episode_rewards, validation, baselines)
    plot_training_progress(
        episode_rewards, baselines,
        output.parent.parent / "plots" / "convergence_ep0000.png"
        if output.parent.name == "models" else paths["plot"],
        0, episodes,
    )
    for episode in range(1, episodes + 1):
        state, done, episode_reward = env.reset(), False, 0.0
        while not done:
            epsilon = max(
                config.dqn.epsilon_min,
                1.0 - (1.0 - config.dqn.epsilon_min) * steps / decay_steps,
            )
            action_id = agent.act(state, epsilon)
            next_state, reward, done, _ = env.step(dqn_macro_action(env, action_id))
            replay.append((state, action_id, reward, next_state, float(done)))
            episode_reward += reward
            state, steps = next_state, steps + 1
            if (
                len(replay) >= config.dqn.replay_warmup
                and steps % config.dqn.update_interval_steps == 0
            ):
                ids = agent.rng.integers(
                    0, len(replay), config.dqn.batch_size
                )
                rows = [replay[i] for i in ids]
                agent.update((
                    np.asarray([x[0] for x in rows]),
                    np.asarray([x[1] for x in rows], dtype=int),
                    np.asarray([x[2] for x in rows]),
                    np.asarray([x[3] for x in rows]),
                    np.asarray([x[4] for x in rows]),
                ))
            if steps % config.dqn.target_update_interval_steps == 0:
                agent.sync()
        episode_rewards.append(episode_reward)
        if episode == 1:
            elapsed = time.perf_counter() - start_time
            speed = 1.0 / max(elapsed, 1e-9)
            eta = (episodes - 1) / max(speed, 1e-9)
            print(
                f"  Episode {episode:5d}/{episodes} | "
                f"reward={episode_reward:9.3f} | "
                f"MA{config.moving_average_window}={episode_reward:9.3f} | "
                f"epsilon={epsilon:.3f} | speed={speed:6.2f} ep/s | "
                f"ETA={format_duration(eta)}",
                flush=True,
            )
        if episode % config.eval_interval == 0:
            score, _ = evaluate_dqn(
                agent, cfg, config.eval_episodes, 20000
            )
            latest_validation = score
            validation.append({"episode": episode, "validation_reward": score})
            if score > best + DQN_CHECKPOINT_MARGIN:
                best = score
                agent.save(str(output))
        if episode % config.plot_interval == 0:
            elapsed = time.perf_counter() - start_time
            speed = episode / max(elapsed, 1e-9)
            eta = (episodes - episode) / max(speed, 1e-9)
            recent = float(np.mean(
                episode_rewards[-config.moving_average_window:]
            ))
            print(
                f"  Episode {episode:5d}/{episodes} | "
                f"reward={episode_reward:9.3f} | "
                f"MA{config.moving_average_window}={recent:9.3f} | "
                f"validation={latest_validation:9.3f} | "
                f"epsilon={epsilon:.3f} | "
                f"speed={speed:6.2f} ep/s | "
                f"elapsed={format_duration(elapsed)} | ETA={format_duration(eta)}",
                flush=True,
            )
            save_training_logs(paths, episode_rewards, validation, baselines)
            if output.parent.name == "models":
                snapshot = (
                    output.parent.parent / "plots" /
                    f"convergence_ep{episode:04d}.png"
                )
                plot_training_progress(
                    episode_rewards, baselines, snapshot, episode, episodes
                )
    agent.load(str(output))
    save_training_logs(paths, episode_rewards, validation, baselines)
    plot_training_progress(
        episode_rewards, baselines, paths["plot"], episodes, episodes
    )
    return agent


def evaluate_random(cfg, episodes, seed0, include_ee=False):
    """Evaluate the paper's RAS without learning or DQN template selection."""
    return _evaluate_policy(
        cfg, lambda env, state, rng: random_offload_action(env, rng),
        episodes, seed0, include_ee,
    )


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_rows(path):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        loaded = list(csv.DictReader(stream))
    for row in loaded:
        row["users"] = int(row["users"])
        row["mean_total_reward"] = float(row["mean_total_reward"])
        row["reward_std"] = float(row["reward_std"])
        row["eval_episodes"] = int(row["eval_episodes"])
    return loaded


def upsert_result(rows, method, users, result, eval_episodes):
    rows[:] = [
        row for row in rows
        if not (row["method"] == method and row["users"] == users)
    ]
    mean, std = result
    rows.append({
        "method": method,
        "users": users,
        "mean_total_reward": mean,
        "reward_std": std,
        "eval_episodes": eval_episodes,
    })


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "PPO": ("black", "-", "o"),
        "Trajectory ablation": ("#9b4db1", ":", "D"),
        "DQN": ("#2f7fc1", "-.", "^"),
        "Random action": ("#ff2020", "--", "s"),
    }
    plt.rcParams.update({"font.family": "serif", "font.size": 13})
    fig, ax = plt.subplots(figsize=(9.2, 6.7))
    for method in METHOD_ORDER:
        selected = sorted((r for r in rows if r["method"] == method), key=lambda r: r["users"])
        if not selected:
            continue
        color, linestyle, marker = styles[method]
        ax.plot(
            [r["users"] for r in selected], [r["mean_total_reward"] for r in selected],
            color=color, linestyle=linestyle, marker=marker, linewidth=2.0,
            markersize=7, markerfacecolor="white", markeredgewidth=1.7, label=method,
        )
    ax.set_xlabel("Number of users", fontsize=16, fontweight="bold")
    ax.set_ylabel("Total reward", fontsize=16, fontweight="bold")
    ax.set_xticks(sorted({r["users"] for r in rows}))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower left", fontsize=13, frameon=True, fancybox=False,
              edgecolor="black", framealpha=1.0)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    save_scheme_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_energy_efficiency(rows, output, field, ylabel):
    """New v11 plots read measured D/E, never reciprocals of old E/D bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    users = sorted({row["users"] for row in rows})
    methods = [method for method in METHOD_ORDER if any(r["method"] == method for r in rows)]
    colors = ("#315b92", "#9b4db1", "#ef9b27", "#d94b4b")
    hatches = ("", "//", "..", "xx")
    width = 0.8 / len(methods)
    x = np.arange(len(users), dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for i, method in enumerate(methods):
        lookup = {r["users"]: r for r in rows if r["method"] == method}
        values = [lookup[k][field] if k in lookup else np.nan for k in users]
        ax.bar(x + (i - (len(methods) - 1) / 2.0) * width, values, width,
               color=colors[i], hatch=hatches[i], edgecolor="black", linewidth=0.6,
               label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(users)
    ax.set_xlabel("Number of users")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_scheme_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_validation(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    episodes = np.asarray([float(row["episode"]) for row in rows])
    rewards = np.asarray([float(row["validation_reward"]) for row in rows])
    if len(rewards) >= 3:
        padded = np.pad(rewards, (1, 1), mode="edge")
        rewards = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
    return episodes, rewards


def plot_five_user_episode_comparison(output_dir, rows, k=5):
    """The learned curves use validation seeds and the RAS line uses test seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ppo_row = next(
        row for row in rows if row["method"] == "PPO" and row["users"] == k
    )
    ablation_row = next(
        row for row in rows
        if row["method"] == "Trajectory ablation" and row["users"] == k
    )
    dqn_row = next(
        row for row in rows if row["method"] == "DQN" and row["users"] == k
    )
    ppo_run = Path(ppo_row["source_run"])
    ablation_run = Path(ablation_row["source_run"])
    dqn_run = Path(dqn_row["source_run"])
    histories = {
        "PPO": ppo_run / "logs" / "convergence.csv",
        "Trajectory ablation": ablation_run / "logs" / "convergence.csv",
        "DQN": dqn_run / "logs" / "convergence.csv",
    }
    if not all(path.is_file() for path in histories.values()):
        return
    styles = {
        "PPO": ("black", "-"),
        "Trajectory ablation": ("#9b4db1", ":"),
        "DQN": ("#2f7fc1", "-."),
        "Random action": ("#ff2020", "--"),
    }
    plt.rcParams.update({"font.family": "serif", "font.size": 13})
    fig, ax = plt.subplots(figsize=(9.2, 6.7))
    maximum_episode = 0.0
    for method, path in histories.items():
        episodes, rewards = read_validation(path)
        maximum_episode = max(maximum_episode, float(episodes[-1]))
        color, linestyle = styles[method]
        ax.plot(episodes, rewards, color=color, linestyle=linestyle,
                linewidth=2.2, label=method)
    random_row = next(
        row for row in rows
        if row["method"] == "Random action" and row["users"] == k
    )
    color, linestyle = styles["Random action"]
    ax.plot([0.0, maximum_episode],
            [random_row["mean_total_reward"]] * 2,
            color=color, linestyle=linestyle, linewidth=2.0,
            label="Random action (test mean)")
    ax.set_xlabel("Episode", fontsize=16, fontweight="bold")
    ax.set_ylabel("Total reward", fontsize=16, fontweight="bold")
    ax.set_xlim(0.0, maximum_episode)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right", fontsize=13, frameon=True, fancybox=False,
              edgecolor="black", framealpha=1.0)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    save_scheme_figure(fig, output_dir / "five_user_episode_reward_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor_lr", type=float, help="Override the PPO and FUT actor learning rate for this run")
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42, help="Training seed. Test episodes always start at seed 30000.")
    parser.add_argument("--user_counts", nargs="+", type=int,
                        default=list(range(3, 9)))
    parser.add_argument(
        "--methods", nargs="+",
        choices=("all", "ppo", "trajectory_ablation", "dqn", "random"),
        default=("all",),
        help="Methods to train and evaluate. random runs evaluation-only standard-normal RAS.",
    )
    parser.add_argument("--resume_ppo", action="store_true",
                        help="reuse the latest matching proposed PPO run")
    parser.add_argument("--resume_ablation", action="store_true",
                        help="reuse the latest matching trajectory-ablation run")
    parser.add_argument("--resume_dqn", action="store_true",
                        help="reuse an existing DQN model")
    args = parser.parse_args(argv)
    if args.eval_episodes < 1 or args.seed < 0:
        parser.error("Use a positive evaluation count and a nonnegative seed.")
    if args.actor_lr is not None:
        if not np.isfinite(args.actor_lr) or args.actor_lr <= 0:
            parser.error("--actor_lr must be finite and positive")
        config.ppo = replace(config.ppo, actor_lr=args.actor_lr)
    args.training_episodes = config.num_episodes
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    EVALUATES_ROOT.mkdir(parents=True, exist_ok=True)
    selected_methods = {"ppo", "trajectory_ablation", "dqn", "random"}
    if "all" not in args.methods:
        selected_methods = set(args.methods)
    rows = []
    trained_methods = set()
    source_runs = {}
    for k in args.user_counts:
        cfg = env_config(k, seed=args.seed)
        ppo = None
        ppo_run = (latest_training_run("ppo", k, cfg, args)
                   if "ppo" in selected_methods and args.resume_ppo else None)
        if "ppo" in selected_methods and args.resume_ppo and ppo_run is not None:
            env = PSCUAVLACEnv(cfg)
            ppo = PPOAgent(env.state_dim, env.action_dim,
                           effective_ppo_config(args.seed))
            print(f"K={k}: evaluating saved PPO", flush=True)
            ppo.load(str(training_paths(ppo_run)["model"]))
        elif "ppo" in selected_methods:
            print(f"K={k}: training PPO", flush=True)
            trained_methods.add("ppo")
            ppo_run = make_training_run("ppo", cfg, k, args)
            ppo_paths = training_paths(ppo_run)
            ppo = train_ppo(
                cfg, args.training_episodes, False,
                ppo_paths["model"], args.seed,
            )
            (ppo_run / "manifest.json").write_text(
                json.dumps({
                    "reference_ras": ras_spec(),
                    "mode": "train", "method": "ppo", "model_version": config.model_version,
                    "users": k, "user_positions": USER_POOL[:k], "seed": args.seed,
                    "actor_lr": config.ppo.actor_lr,
                    "critic_lr": config.ppo.critic_lr,
                    "ppo_config": asdict(effective_ppo_config(args.seed)),
                    "initialization": (
                        "physics_prior" if config.use_physics_prior else "random"
                    ),
                    "episodes": args.training_episodes,
                    "episode_source": "config.ExperimentConfig.num_episodes",
                    "resource_blocks_per_band": cfg.n_rbs,
                    "bandwidth_Hz": cfg.bandwidth, "environment": asdict(cfg),
                }, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        results = {}
        if "trajectory_ablation" in selected_methods:
            ablation_run = latest_training_run(
                "trajectory_ablation", k, cfg, args
            )
            env = PSCUAVLACEnv(cfg)
            ablation = PPOAgent(
                env.state_dim, env.action_dim - 1,
                effective_ppo_config(args.seed),
            )
            if args.resume_ablation and ablation_run is not None:
                print(f"K={k}: evaluating saved FUT", flush=True)
                ablation.load(str(training_paths(ablation_run)["model"]))
            else:
                print(f"K={k}: training FUT", flush=True)
                trained_methods.add("trajectory_ablation")
                ablation_run = make_training_run(
                    "trajectory_ablation", cfg, k, args
                )
                ablation = train_ppo(
                    cfg, args.training_episodes, True,
                    training_paths(ablation_run)["model"], args.seed,
                )
                (ablation_run / "manifest.json").write_text(
                    json.dumps({
                        "reference_ras": ras_spec(),
                        "mode": "train", "method": "trajectory_ablation",
                        "model_version": config.model_version,
                        "users": k, "user_positions": USER_POOL[:k],
                        "seed": args.seed,
                        "actor_lr": config.ppo.actor_lr,
                        "critic_lr": config.ppo.critic_lr,
                        "ppo_config": asdict(effective_ppo_config(args.seed)),
                        "initialization": (
                            "physics_prior" if config.use_physics_prior else "random"
                        ),
                        "episodes": args.training_episodes,
                        "episode_source": "config.ExperimentConfig.num_episodes",
                        "resource_blocks_per_band": cfg.n_rbs,
                        "bandwidth_Hz": cfg.bandwidth,
                        "trajectory_action": "learned output removed, motion logit fixed at -20",
                        "environment": asdict(cfg),
                    }, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            results["Trajectory ablation"] = evaluate_ppo(
                ablation, cfg, True, args.eval_episodes, 30000,
                include_ee=True,
            )
            source_runs["Trajectory ablation", k] = ablation_run
        if "ppo" in selected_methods:
            results["PPO"] = evaluate_ppo(
                ppo, cfg, False, args.eval_episodes, 30000,
                include_ee=True,
            )
            source_runs["PPO", k] = ppo_run
        if "dqn" in selected_methods:
            dqn_run = latest_training_run("dqn", k, cfg, args)
            env = PSCUAVLACEnv(cfg)
            dqn = DQNAgent(
                env.state_dim, seed=args.seed + 101, dqn_cfg=config.dqn
            )
            if args.resume_dqn and dqn_run is not None:
                print(f"K={k}: evaluating saved DQNO", flush=True)
                dqn.load(str(training_paths(dqn_run)["model"]))
            else:
                print(f"K={k}: training DQNO", flush=True)
                trained_methods.add("dqn")
                dqn_run = make_training_run("dqn", cfg, k, args)
                dqn = train_dqn(
                    cfg, args.training_episodes,
                    training_paths(dqn_run)["model"], args.seed
                )
                (dqn_run / "manifest.json").write_text(
                    json.dumps({
                        "reference_ras": ras_spec(),
                        "mode": "train", "method": "dqn", "model_version": config.model_version,
                        "users": k, "user_positions": USER_POOL[:k], "seed": args.seed,
                        "learning_rate": config.dqn.learning_rate,
                        "discrete_actions": config.dqn.action_count,
                        "dqn_config": asdict(config.dqn),
                        "episodes": args.training_episodes,
                        "episode_source": "config.ExperimentConfig.num_episodes",
                        "resource_blocks_per_band": cfg.n_rbs,
                        "bandwidth_Hz": cfg.bandwidth, "environment": asdict(cfg),
                    }, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            results["DQN"] = evaluate_dqn(
                dqn, cfg, args.eval_episodes, 30000,
                include_ee=True,
            )
            source_runs["DQN", k] = dqn_run
        if "random" in selected_methods:
            results["Random action"] = evaluate_random(
                cfg, args.eval_episodes, 30000,
                include_ee=True,
            )
            source_runs["Random action", k] = None
        for method, (mean, std, system_ee, mean_user_ee, timeout_rate) in results.items():
            rows.append({
                "method": method, "users": k, "mean_total_reward": mean,
                "reward_std": std, "eval_episodes": args.eval_episodes,
                "system_energy_efficiency_Mbit_per_J": system_ee,
                "mean_user_slot_energy_efficiency_Mbit_per_J": mean_user_ee,
                "timeout_rate": timeout_rate,
                "evaluation_seed_start": 30000,
                "source_run": source_runs[method, k].as_posix()
                if source_runs[method, k] is not None else "",
            })
        print(
            f"K={k}: "
            + "; ".join(
                f"{method}={values[0]:.3f} | D/E={values[2]:.4f} Mbit/J"
                for method, values in results.items()
            ),
            flush=True,
        )
    eval_dir = make_evaluation_dir(selected_methods, args.user_counts, args)
    save_rows(eval_dir / "evaluation_results.csv", rows)
    plot(rows, eval_dir / "plots" / "user_count_comparison.png")
    plot_energy_efficiency(
        rows, eval_dir / "plots" / "system_energy_efficiency.png",
        "system_energy_efficiency_Mbit_per_J", "System energy efficiency (Mbit/J)",
    )
    plot_energy_efficiency(
        rows, eval_dir / "plots" / "mean_user_slot_energy_efficiency.png",
        "mean_user_slot_energy_efficiency_Mbit_per_J", "Average per-user per-slot EE (Mbit/J)",
    )
    have_k5 = {
        row["method"] for row in rows if row["users"] == 5
    }
    if set(METHOD_ORDER).issubset(have_k5):
        plot_five_user_episode_comparison(eval_dir / "plots", rows, k=5)
    manifest = {
        "artifact_schema_version": 4,
        "ras": ras_spec(),
        "validation_seed_start": 20000,
        "ppo_agent_seed": args.seed + 1,
        "dqn_agent_seed": args.seed + 101,
        "reference_seed_start": 40000,
        "training_reference_ras": "See each training manifest. Earlier runs may use a different reference.",
        "metric_definitions": {
            "reward": "reward_scale * mean_k(completed_bits_k / slot_energy_k) - timeout_penalty * timeout_rate",
            "system_energy_efficiency": "pooled completed original bits / pooled slot energy across evaluation episodes; Mbit/J",
            "mean_user_slot_energy_efficiency": "arithmetic mean over users, slots and evaluation episodes; Mbit/J",
            "energy_accounting": "execution stops at the arrival-slot deadline; failed-task energy is included",
        },
        "experiment_signature": experiment_signature(args.seed),
        "training_seed": args.seed,
        "training_episodes": args.training_episodes,
        "training_episode_source": "config.ExperimentConfig.num_episodes",
        "early_stopping": False,
        "progress_plot_interval_episodes": config.plot_interval,
        "progress_terminal_interval_episodes": config.plot_interval,
        "moving_average_window_episodes": config.moving_average_window,
        "ppo_exploration_decay_episodes": config.ppo.exploration_decay_episodes,
        "reference_baselines_evaluated_before_training": [
            "Random Strategy", "Fixed Strategy", "Greedy Strategy",
            "Full Offloading",
        ] if trained_methods else [],
        "methods_trained_this_invocation": sorted(trained_methods),
        "ppo_checkpoint_validation_interval": config.eval_interval,
        "ppo_checkpoint_validation_episodes": config.eval_episodes,
        "baseline_evaluation_episodes": config.baseline_eval_episodes,
        "evaluation_episodes": args.eval_episodes,
        "evaluation_seed_start": 30000,
        "user_counts": args.user_counts,
        "methods_run_this_invocation": sorted(selected_methods),
        "bandwidth_MHz": USER_COUNT_BANDWIDTH_HZ / 1e6,
        "fixed_resource_blocks_per_link": config.env.n_rbs,
        "bs_position_m": config.env.bs_position,
        "bs_frequency_GHz": config.env.bs_frequency / 1e9,
        "uav_frequency_GHz": config.env.uav_frequency / 1e9,
        "maximum_uav_deviation_m": config.env.max_uav_deviation,
        "user_position_pool": USER_POOL,
        "user_position_ordering": (
            "First K entries of the fixed user position pool"
        ),
        "dqn_discrete_macro_actions": config.dqn.action_count,
        "dqn_config": asdict(config.dqn),
        "dqn_action_set": [
            "local only", "balanced with rho=0.4",
            "balanced with rho=0.7",
            (
                f"partial offloading with local share="
                f"{config.dqn.partial_local_share:g} and "
                f"rho={config.dqn.full_offload_rho:g}"
            ),
            f"near-full offloading with rho={config.dqn.full_offload_rho:g}"
        ],
        "trajectory_ablation": (
            "Independently trained PPO with the motion action removed; all other "
            "training and environment settings match the proposed PPO, and the "
            "motion logit is fixed at -20 for a near-zero tracking gain"
        ),
    }
    (eval_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Evaluation saved: {eval_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
