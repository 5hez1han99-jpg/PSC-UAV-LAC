from dataclasses import asdict, replace

from config import config
from run_user_count_comparison import (
    DQNAgent,
    USER_COUNT_BANDWIDTH_HZ,
    effective_ppo_config,
    env_config,
)


def test_user_count_environment_inherits_model_parameters_and_cli_seed():
    derived = env_config(6, seed=17)
    assert derived.k_users == 6
    assert derived.seed == 17
    assert derived.bandwidth == USER_COUNT_BANDWIDTH_HZ
    assert derived.bs_position == config.env.bs_position
    assert derived.bs_frequency == config.env.bs_frequency
    assert derived.uav_frequency == config.env.uav_frequency
    assert derived.reward_scale == config.env.reward_scale
    assert derived.timeout_penalty == config.env.timeout_penalty


def test_optimizer_parameters_are_sourced_from_config():
    ppo = effective_ppo_config(seed=17)
    assert ppo.actor_lr == config.ppo.actor_lr
    assert ppo.critic_lr == config.ppo.critic_lr
    assert ppo.seed == 18

    dqn_cfg = replace(config.dqn, learning_rate=7e-5, hidden_size=32)
    dqn = DQNAgent(state_dim=9, seed=18, dqn_cfg=dqn_cfg)
    assert dqn.optimizer.lr == 7e-5
    assert dqn.actions == dqn_cfg.action_count
    assert dqn.online.params[0].shape == (9, 32)
    assert asdict(dqn.cfg) == asdict(dqn_cfg)
