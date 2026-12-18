"""Dependency-light PPO with tanh MLPs and a diagonal Gaussian policy."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class PPOConfig:
    hidden_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    train_epochs: int = 10
    minibatch_size: int = 128
    max_grad_norm: float = 0.5
    target_kl: float = 0.5
    initial_log_std: float = 0.4700036292  # std = 1.60
    final_log_std: float = -1.897119985  # std = 0.15
    exploration_decay_episodes: int = 2500
    seed: int = 11


class Adam:
    def __init__(self, params: List[np.ndarray], lr: float):
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params: List[np.ndarray], grads: List[np.ndarray], max_norm: float) -> None:
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g * scale
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * (g * g)
            mh = self.m[i] / (1.0 - 0.9**self.t)
            vh = self.v[i] / (1.0 - 0.999**self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class MLP:
    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator):
        def ortho_like(shape, gain):
            a = rng.normal(size=shape)
            u, _, vt = np.linalg.svd(a, full_matrices=False)
            q = u if u.shape == shape else vt
            return (gain * q).astype(np.float64)

        self.params = [
            ortho_like((in_dim, hidden), np.sqrt(2.0)),
            np.zeros(hidden),
            ortho_like((hidden, hidden), np.sqrt(2.0)),
            np.zeros(hidden),
            ortho_like((hidden, out_dim), 0.01),
            np.zeros(out_dim),
        ]

    def forward(self, x: np.ndarray, cache: bool = False):
        w1, b1, w2, b2, w3, b3 = self.params
        z1 = x @ w1 + b1
        h1 = np.tanh(z1)
        z2 = h1 @ w2 + b2
        h2 = np.tanh(z2)
        y = h2 @ w3 + b3
        return (y, (x, h1, h2)) if cache else y

    def backward(self, grad_y: np.ndarray, cache) -> List[np.ndarray]:
        x, h1, h2 = cache
        w1, _, w2, _, w3, _ = self.params
        gw3 = h2.T @ grad_y
        gb3 = grad_y.sum(axis=0)
        gh2 = grad_y @ w3.T
        gz2 = gh2 * (1.0 - h2 * h2)
        gw2 = h1.T @ gz2
        gb2 = gz2.sum(axis=0)
        gh1 = gz2 @ w2.T
        gz1 = gh1 * (1.0 - h1 * h1)
        gw1 = x.T @ gz1
        gb1 = gz1.sum(axis=0)
        return [gw1, gb1, gw2, gb2, gw3, gb3]


class PPOAgent:
    def __init__(self, state_dim: int, action_dim: int, config: PPOConfig = None):
        self.cfg = config or PPOConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.actor = MLP(state_dim, self.cfg.hidden_size, action_dim, self.rng)
        self.critic = MLP(state_dim, self.cfg.hidden_size, 1, self.rng)
        self.log_std = np.full(action_dim, self.cfg.initial_log_std, dtype=np.float64)
        # Exploration is controlled exclusively by the episode schedule below.
        # Training log_std as well would make two controllers overwrite the same
        # variable and causes large KL jumps late in training.
        self.actor_opt = Adam(self.actor.params, self.cfg.actor_lr)
        self.critic_opt = Adam(self.critic.params, self.cfg.critic_lr)

    def set_exploration_by_episode(self, episode: int) -> float:
        """Cosine-anneal log standard deviation over exploration_decay_episodes.

        Call this only at rollout boundaries, so all samples in an on-policy PPO
        batch use one behavior-distribution scale.
        """
        horizon = max(1, int(self.cfg.exploration_decay_episodes))
        progress = float(np.clip(episode / horizon, 0.0, 1.0))
        cosine_progress = 0.5 * (1.0 - np.cos(np.pi * progress))
        target_log_std = self.cfg.initial_log_std + (
            self.cfg.final_log_std - self.cfg.initial_log_std
        ) * cosine_progress
        self.log_std.fill(target_log_std)
        return float(np.exp(target_log_std))

    @staticmethod
    def _log_prob(action: np.ndarray, mean: np.ndarray, log_std: np.ndarray) -> np.ndarray:
        z = (action - mean) / np.exp(log_std)
        return -0.5 * np.sum(z * z + 2.0 * log_std + np.log(2.0 * np.pi), axis=1)

    def act(self, state: np.ndarray, deterministic: bool = False):
        x = np.asarray(state, dtype=np.float64)[None, :]
        mean = self.actor.forward(x)[0]
        action = mean if deterministic else mean + np.exp(self.log_std) * self.rng.normal(size=mean.shape)
        logp = self._log_prob(action[None, :], mean[None, :], self.log_std)[0]
        value = float(self.critic.forward(x)[0, 0])
        return action.astype(np.float32), float(logp), value

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        states = batch["states"].astype(np.float64)
        actions = batch["actions"].astype(np.float64)
        old_logp = batch["logp"].astype(np.float64)
        returns = batch["returns"].astype(np.float64)
        adv = batch["advantages"].astype(np.float64)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(states)
        actor_losses, critic_losses, kls = [], [], []
        epochs_ran = 0
        for _ in range(self.cfg.train_epochs):
            epoch_kls = []
            order = self.rng.permutation(n)
            for start in range(0, n, self.cfg.minibatch_size):
                ids = order[start : start + self.cfg.minibatch_size]
                x, ac, olp, ad, ret = states[ids], actions[ids], old_logp[ids], adv[ids], returns[ids]
                mean, cache = self.actor.forward(x, cache=True)
                logp = self._log_prob(ac, mean, self.log_std)
                ratio = np.exp(np.clip(logp - olp, -20.0, 20.0))
                clipped = np.clip(ratio, 1.0 - self.cfg.clip_ratio, 1.0 + self.cfg.clip_ratio)
                s1, s2 = ratio * ad, clipped * ad
                actor_losses.append(float(-np.mean(np.minimum(s1, s2))))
                minibatch_kl = float(np.mean(olp - logp))
                kls.append(minibatch_kl)
                epoch_kls.append(minibatch_kl)

                # PPO's clipped branch has zero derivative only outside the clip range.
                blocked = ((ad >= 0.0) & (ratio > 1.0 + self.cfg.clip_ratio)) | (
                    (ad < 0.0) & (ratio < 1.0 - self.cfg.clip_ratio)
                )
                coeff = np.where(blocked, 0.0, -ad * ratio) / len(ids)
                inv_var = np.exp(-2.0 * self.log_std)
                grad_mean = coeff[:, None] * (ac - mean) * inv_var
                actor_grads = self.actor.backward(grad_mean, cache)
                self.actor_opt.step(
                    self.actor.params, actor_grads, self.cfg.max_grad_norm
                )

                value, vcache = self.critic.forward(x, cache=True)
                error = value[:, 0] - ret
                critic_losses.append(float(0.5 * np.mean(error * error)))
                grad_value = (error / len(ids))[:, None]
                self.critic_opt.step(
                    self.critic.params,
                    self.critic.backward(grad_value, vcache),
                    self.cfg.max_grad_norm,
                )
            epochs_ran += 1
            if epoch_kls and np.mean(epoch_kls) > self.cfg.target_kl:
                break
        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "approx_kl": float(np.mean(kls)),
            "update_epochs": float(epochs_ran),
        }

    def save(self, path: str) -> None:
        arrays = {f"actor_{i}": p for i, p in enumerate(self.actor.params)}
        arrays.update({f"critic_{i}": p for i, p in enumerate(self.critic.params)})
        arrays["log_std"] = self.log_std
        np.savez_compressed(path, **arrays)

    def load(self, path: str) -> None:
        data = np.load(path)
        for i, p in enumerate(self.actor.params):
            p[...] = data[f"actor_{i}"]
        for i, p in enumerate(self.critic.params):
            p[...] = data[f"critic_{i}"]
        self.log_std[...] = data["log_std"]


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float64)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        advantages[t] = gae
    return advantages, advantages + values
