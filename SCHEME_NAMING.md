# Scheme names and serialized identifiers

| CLI method | Evaluation identifier | Legend | Description |
|---|---|---|---|
| `ppo` | PPO | Proposed Scheme | Joint resource and motion control |
| `trajectory_ablation` | Trajectory ablation | FUT Scheme | Fixed UAV Trajectory |
| `dqn` | DQN | DQNO Scheme | DQN-based Optimization |
| `random` | Random action | RAS Scheme | Random Action Selection |

`scheme_naming.py` converts method identifiers to display names. DQNO chooses
one template per slot. RAS samples independent standard-normal raw scores.
Historical files labeled “Random strategy” may contain a uniform template
control. Inspect the experiment signature before comparing archived data.
The current RAS signature is `independent_standard_normal_v1`.
