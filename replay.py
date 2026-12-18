"""Evaluate archived checkpoints without training or changing any weights."""
from pathlib import Path
import csv
import json
import numpy as np
from config import DQNConfig
from psc_uav_lac import PPOAgent, PSCUAVLACEnv
from psc_uav_lac.env import EnvConfig
from psc_uav_lac.ppo_numpy import PPOConfig
from run_user_count_comparison import DQNAgent, evaluate_dqn, evaluate_ppo, evaluate_random
from plot_shared_policy_bandwidth_comparison import evaluate

ROOT = Path(__file__).resolve().parent

def load_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def table(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def experiment(name):
    base = ROOT / "experiments" / name
    meta = load_file(base / "manifest.json")
    return meta, EnvConfig(**meta["environment"]), base / "models/best_model.npz"

def check_bars():
    for row in table("fig6_7.csv"):
        name = row["Data origin"]
        k = int(row["Users"])
        ras = row["Scheme"] == "RAS"
        if ras:
            name = f"k{k}_s{62 if k == 6 else 42}_ppo"
        meta, cfg, model = experiment(name)
        env = PSCUAVLACEnv(cfg)
        if ras:
            values = evaluate_random(cfg, 100, 30000, True)
        elif meta["method"] == "dqn":
            agent = DQNAgent(env.state_dim, seed=meta["seed"]+101, dqn_cfg=DQNConfig(**meta["dqn_config"]))
            agent.load(str(model))
            values = evaluate_dqn(agent, cfg, 100, 30000, True)
        else:
            fixed = meta["method"] == "trajectory_ablation"
            agent = PPOAgent(env.state_dim, env.action_dim-int(fixed), PPOConfig(**meta["ppo_config"]))
            agent.load(str(model))
            values = evaluate_ppo(agent, cfg, fixed, 100, 30000, True)
        expected = [float(row["Mean total reward"]), float(row["System energy efficiency (Mbit/J)"])]
        print(k, row["Scheme"], values[0], values[2], flush=True)
        np.testing.assert_allclose([values[0], values[2]], expected, rtol=1e-6, atol=1e-7)

def check_bandwidth():
    meta, cfg, model = experiment("k5_s42_ppo")
    for row in table("fig4.csv"):
        rho = None if row["fixed_rho"] == "adaptive" else float(row["fixed_rho"])
        values = evaluate(model, float(row["bandwidth_MHz"])*1e6, rho, int(row["episodes"]),
                          int(row["seed_start"]), cfg, PPOConfig(**meta["ppo_config"]))
        print(row["bandwidth_MHz"], rho, values[0], flush=True)
        np.testing.assert_allclose(values,[float(row["mean_total_reward"]), float(row["reward_std"])], rtol=1e-6, atol=1e-7)

if __name__ == "__main__":
    check_bars()
    check_bandwidth()
    print("All reward and energy efficiency checks passed.")
