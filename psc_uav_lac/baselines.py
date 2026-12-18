"""Simple interpretable baselines for sanity checks and comparisons."""

import numpy as np


def local_only_action(env) -> np.ndarray:
    """Nearly all-local processing, no RBs, maximum local CPU scheduling."""
    a = np.zeros(env.action_dim, dtype=np.float32)
    a[env.slices["alpha"]] = np.tile([8.0, -8.0, -8.0], env.k)
    a[env.slices["lambda"]] = 8.0
    rb = a[env.slices["rb"]].reshape(2, env.m, env.k + 1)
    rb[:, :, : env.k] = -8.0
    rb[:, :, -1] = 8.0
    return a


def balanced_action(env) -> np.ndarray:
    """Fixed split logits, power logit 2 and cyclic RB assignment by channel gain."""
    a = np.zeros(env.action_dim, dtype=np.float32)
    a[env.slices["alpha"]] = np.tile([0.3, 0.0, 0.0], env.k)
    a[env.slices["rho"]] = -0.7
    a[env.slices["lambda"]] = 1.5
    a[env.slices["power"]] = 2.0
    rb = a[env.slices["rb"]].reshape(2, env.m, env.k + 1)
    for band in range(2):
        quality = env.g_bs if band == 0 else env.g_uav
        order = np.argsort(quality)[::-1]
        rb[band, :, :] = -3.0
        for resource_block in range(env.m):
            rb[band, resource_block, order[resource_block % env.k]] = 3.0
        rb[band, :, -1] = -4.0
    return a


def full_offload_action(env) -> np.ndarray:
    """Near-full offloading with a near-unit compression ratio before overrides."""
    a = np.zeros(env.action_dim, dtype=np.float32)
    a[env.slices["alpha"]] = np.tile([-8.0, 2.0, 2.0], env.k)
    a[env.slices["rho"]] = 8.0
    a[env.slices["lambda"]] = 0.0
    a[env.slices["power"]] = 8.0
    a[env.slices["eta"]] = 3.0
    rb = a[env.slices["rb"]].reshape(2, env.m, env.k + 1)
    rb[:, :, :] = -2.0
    for band in range(2):
        for resource_block in range(env.m):
            rb[band, resource_block, resource_block % env.k] = 3.0
    rb[:, :, -1] = -8.0
    return a


def partial_offload_action(env, local_share: float = 0.20) -> np.ndarray:
    """Fixed partial-local split with the full-offloading resource template."""
    if not 0.0 < local_share < 1.0:
        raise ValueError("local_share must lie strictly between zero and one")
    a = full_offload_action(env)
    remote_share = (1.0 - local_share) / 2.0
    # decode_action applies a softmax, so log-probabilities recover the exact
    # requested local/BS/UAV fractions without special-case environment code.
    logits = np.log([local_share, remote_share, remote_share])
    a[env.slices["alpha"]] = np.tile(logits, env.k)
    return a


RAS_SEED_OFFSET = 991


def ras_rng(episode_seed: int) -> np.random.Generator:
    """Use an action stream separate from that episode's task and channel draws."""
    return np.random.default_rng(episode_seed + RAS_SEED_OFFSET)


def ras_spec():
    """Machine-readable definition for experiment manifests and matching."""
    return {
        "policy": "independent_standard_normal_v1",
        "action_space": "full raw vector before env.decode_action, including motion",
        "draw": "independent N(0,1) per component and slot, cast to float32",
        "action_seed_offset": RAS_SEED_OFFSET,
        "seed_rule": "environment episode seed + action_seed_offset",
    }


def random_offload_action(env, rng: np.random.Generator) -> np.ndarray:
    """RAS samples raw scores. The environment handles feasibility as for PPO."""
    return rng.normal(0.0, 1.0, env.action_dim).astype(np.float32)


def physics_informed_ppo_prior(env) -> np.ndarray:
    """Safe initial policy around which PPO learns residual improvements.

    The prior routes most data to the higher-capacity BS, starts with conservative
    resource settings. It is not a final solution: PPO remains responsible for
    state-dependent splitting, compression, resource utilization, and power.
    """
    a = np.zeros(env.action_dim, dtype=np.float64)
    a[env.slices["alpha"]] = np.tile([-3.0, 3.0, -3.0], env.k)
    a[env.slices["rho"]] = 4.0
    a[env.slices["lambda"]] = 4.0
    power = a[env.slices["power"]].reshape(2, env.k, env.m)
    power[0, :, :], power[1, :, :] = 3.0, -3.0
    eta = a[env.slices["eta"]].reshape(env.k, 2)
    eta[:, 0], eta[:, 1] = 4.0, -4.0
    rb = a[env.slices["rb"]].reshape(2, env.m, env.k + 1)
    rb[:, :, :] = -3.5
    for resource_block in range(env.m):
        rb[0, resource_block, resource_block % env.k] = 1.5
    rb[0, :, -1] = -3.5
    rb[1, :, -1] = 3.5
    return a


def greedy_action(env) -> np.ndarray:
    """Choose the best immediate action among interpretable fixed templates.

    This is a model-aware, myopic baseline: it observes the current arrivals and
    channels but does not optimize future return or learn across time slots.
    """
    candidates = [
        local_only_action(env),
        balanced_action(env),
        full_offload_action(env),
        physics_informed_ppo_prior(env),
    ]
    scores = []
    for action in candidates:
        metrics = env.evaluate_decision(env.decode_action(action))
        score = sum(env.reward_components(metrics))
        scores.append(score)
    return candidates[int(np.argmax(scores))]


def fixed_rho_greedy_action(env, rho: float) -> np.ndarray:
    """Channel-aware greedy baseline with a prescribed semantic ratio.

    Every candidate is projected to the same ``rho`` *before* it is scored.
    Unlike the adaptive PPO policy, this baseline selects resources greedily.
    Its performance difference therefore includes both design choices.
    """
    rho = float(np.clip(rho, env.cfg.rho_min, 1.0))
    probability = (rho - env.cfg.rho_min) / (1.0 - env.cfg.rho_min)
    probability = float(np.clip(probability, 1e-7, 1.0 - 1e-7))
    rho_logit = np.log(probability / (1.0 - probability))
    candidates = [
        local_only_action(env),
        balanced_action(env),
        full_offload_action(env),
        physics_informed_ppo_prior(env),
    ]
    scores = []
    for action in candidates:
        action = action.copy()
        action[env.slices["rho"]] = rho_logit
        metrics = env.evaluate_decision(env.decode_action(action))
        score = sum(env.reward_components(metrics))
        scores.append(score)
        candidates[len(scores) - 1] = action
    return candidates[int(np.argmax(scores))]
