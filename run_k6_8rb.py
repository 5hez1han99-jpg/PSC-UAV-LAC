"""Six UEs and eight RBs per band. Use --all for the four-scheme comparison."""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def configure(seed):
    import run_user_count_comparison as runner
    from psc_uav_lac import PPOConfig

    # Parameter-only reference. No model weights or previous runs are needed.
    ref = json.loads((ROOT / "k6_8rb_reference.json").read_text(encoding="utf-8"))
    env = ref["environment"]
    if (env["k_users"], env["n_rbs"], env["bandwidth"], ref["episodes"]) != (6, 8, 2.6e6, 10000):
        raise ValueError("Unexpected reference experiment")
    cfg = runner.config
    if cfg.model_version != ref["model_version"] or ref["initialization"] != "random":
        raise ValueError("Check model version and initialization")
    # Overrides are local to this process. The runner sets the PPO seed to seed + 1.
    if asdict(cfg.dqn) != ref["dqn_config"]:
        raise ValueError("DQN settings differ from the six-UE reference")
    cfg.seed = seed
    cfg.use_physics_prior = False
    cfg.num_episodes = ref["episodes"]
    cfg.ppo = PPOConfig(**dict(ref["ppo_config"], seed=seed+1))
    cfg.env.n_rbs = env["n_rbs"]
    cfg.user_count_bandwidth = runner.USER_COUNT_BANDWIDTH_HZ = env["bandwidth"]
    cfg.validate()
    actual = runner.json_ready(asdict(runner.env_config(6, seed)))
    if actual != dict(env, seed=seed):
        raise ValueError("Current environment differs from the original 6-UE run")
    print(f"Training seed {seed}, PPO seed {seed+1}, 6 UEs, 8 RBs/band, 2.6 MHz, "
          f"actor LR {cfg.ppo.actor_lr}, critic LR {cfg.ppo.critic_lr}, "
          f"{cfg.num_episodes} episodes per method, test seeds 30000-30099", flush=True)
    return runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--check-only", action="store_true")
    methods_group = parser.add_mutually_exclusive_group()
    methods_group.add_argument("--ppo-only", action="store_true")
    methods_group.add_argument("--all", action="store_true",
                               help="Train PPO, FUT and DQNO and evaluate Gaussian RAS")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    os.chdir(ROOT)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    runner = configure(args.seed)
    methods = ["ppo"] if args.ppo_only else ["ppo", "trajectory_ablation"]
    if args.all:
        methods = ["ppo", "trajectory_ablation", "dqn", "random"]
    print("Methods:", ", ".join(methods), flush=True)
    if args.check_only:
        return
    runner.main(["--user_counts", "6", "--methods", *methods,
                 "--eval_episodes", "100", "--seed", str(args.seed)])


if __name__ == "__main__":
    main()
