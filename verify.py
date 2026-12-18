"""Check the saved models, training logs and figure inputs without training."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def verify_models():
    index = read_rows(ROOT / "data/experiments.csv")
    logs = {}
    for row in index:
        name = row["id"]
        base = ROOT / "experiments" / name
        model = base / "models/best_model.npz"
        require(hashlib.sha256(model.read_bytes()).hexdigest() == row["model_sha256"], name)
        with np.load(model, allow_pickle=False) as arrays:
            require(bool(arrays.files), name)
            for key in arrays.files:
                require(np.isfinite(arrays[key]).all(), (name, key))
        meta = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        for col, field in [("users", "users"), ("seed", "seed"), ("episodes", "episodes"),
                           ("RBs_per_band", "resource_blocks_per_band")]:
            require(int(row[col]) == meta[field], (name, col))
        require(meta["method"] == row["method"], name)
        train = read_rows(base / "logs/training_rewards.csv")
        require(len(train) == meta["episodes"], name)
        require(all(int(t["episode"]) == i for i, t in enumerate(train, 1)), name)
        logs[name] = np.array([float(t["total_reward"]) for t in train])
        valid = read_rows(base / "logs/convergence.csv")
        require(valid and np.isfinite(logs[name]).all(), name)
        require(all(np.isfinite(float(t["validation_reward"])) for t in valid), name)
    require(len(logs) == len(index) == 15, "Unexpected experiment index")
    print("Verified 15 model files and their training and validation logs.")
    return logs


def verify_curves(logs):
    for figure, field, length, mapping in [
        (2, "actor_lr", 10000, {"1e-05": "lr_1e-5", "0.0001": "lr_1e-4", "0.0006": "lr_6e-4"}),
        (5, "method", 9000, {"Proposed PPO": "k5_s42_ppo", "Trajectory ablation": "k5_s42_fut",
                             "DQN": "k5_s42_dqn"}),
    ]:
        rows = read_rows(ROOT / f"data/fig{figure}.csv")
        require(len(rows) == length * len(mapping), figure)
        for value, name in mapping.items():
            series = [row for row in rows if row[field] == value]
            np.testing.assert_array_equal([int(x["episode"]) for x in series], np.arange(1, length+1))
            np.testing.assert_allclose([float(x["raw_total_reward"]) for x in series],
                                       logs[name][:length], rtol=1e-12, atol=1e-12)
        print(f"Figure {figure}: verified {len(rows)} training samples.")


def verify_evaluations(logs):
    sweep = read_rows(ROOT / "data/fig4.csv")
    bars = read_rows(ROOT / "data/fig6_7.csv")
    grid = {(r["fixed_rho"], float(r["bandwidth_MHz"])) for r in sweep}
    require(len(sweep) == 24 and grid == {(rho, b) for rho in ["adaptive", "0.4", "0.7", "1.0"]
                                         for b in [2, 2.2, 2.4, 2.6, 2.8, 3]}, "Bandwidth grid")
    methods = {"Proposed": "ppo", "FUT": "fut", "DQNO": "dqn", "RAS": None}
    require(len(bars) == 16 and {(int(r["Users"]), r["Scheme"]) for r in bars} ==
            {(k, m) for k in range(3, 7) for m in methods}, "User-count grid")
    for row in bars:
        k = int(row["Users"])
        name = methods[row["Scheme"]]
        require(int(row["RBs per band"]) == 8, row)
        if name:
            origin = f"k{k}_s{62 if k == 6 else 42}_{name}"
            require(origin in logs and origin == row["Data origin"], row)
    print("Checked the grids for Figures 4, 6 and 7. Run replay.py for numerical evaluation.")


if __name__ == "__main__":
    training_logs = verify_models()
    verify_curves(training_logs)
    verify_evaluations(training_logs)
