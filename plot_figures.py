"""Render Figures 2 and 4 through 7 directly from the archived tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from verify import read_rows

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
COLORS = ["#0072BD", "#D95319", "#EDB120", "#77AC30"]


def save(fig, number):
    target = OUT / f"fig{number}.svg"
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    print(target.name)


def training(number):
    rows = read_rows(ROOT / f"data/fig{number}.csv")
    if number == 2:
        field, mean = "actor_lr", "smoothed_reward"
        series = [("1e-05", "LR = 1e-5"), ("0.0001", "LR = 1e-4"), ("0.0006", "LR = 6e-4")]
        end, limits = 10000, (115, 180)
        colors = ["#24a032", "#1b76b5", "#e94c36"]
        styles = ["--", "-", ":"]
    else:
        field, mean = "method", "smoothed_total_reward"
        series = [("Proposed PPO", "Proposed Scheme"), ("Trajectory ablation", "FUT Scheme"),
                  ("DQN", "DQNO Scheme")]
        end, limits = 9000, (15, 160)
        colors = ["#1b76b5", "#e94c36", "#24a032"]
        styles = ["-", ":", "--"]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    inset = ax.inset_axes([0.54, 0.075, 0.43, 0.30])
    for i, (value, label) in enumerate(series):
        x, y, sd = np.array([[float(r["episode"]), float(r[mean]), float(r["local_std"])]
                             for r in rows if r[field] == value]).T
        for panel in [ax, inset]:
            keep = x >= (end - 1000 if panel is inset else 1)
            panel.fill_between(x[keep], (y-sd)[keep], (y+sd)[keep], color=colors[i], alpha=0.18)
            panel.plot(x[keep], y[keep], styles[i], color=colors[i], lw=1.2, label=label)
    ax.set(xlabel="Episode", ylabel="Total reward", xlim=(0, end), ylim=(-200, 200))
    inset.set(xlim=(end-1000, end), ylim=limits, xticks=[end-1000, end-500, end])
    inset.tick_params(labelsize=8)
    ax.indicate_inset_zoom(inset, edgecolor="0.4")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)
    save(fig, number)


def bandwidth():
    rows = read_rows(ROOT / "data/fig4.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for i, ratio in enumerate(["adaptive", "0.7", "0.4", "1.0"]):
        points = sorted((float(r["bandwidth_MHz"]), float(r["mean_total_reward"]))
                        for r in rows if r["fixed_rho"] == ratio)
        x, y = zip(*points)
        label = "Adaptive PPO" if i == 0 else f"Greedy, fixed ratio = {ratio}"
        ax.plot(x, y, marker="os^D"[i], color=COLORS[i], label=label)
    ax.set(xlabel="Total bandwidth (MHz)", ylabel="Mean total reward", xticks=x)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    save(fig, 4)


def bars(number):
    rows = read_rows(ROOT / "data/fig6_7.csv")
    metric = "Mean total reward" if number == 6 else "System energy efficiency (Mbit/J)"
    values = {(r["Scheme"], int(r["Users"])): float(r[metric]) for r in rows}
    users = np.arange(3, 7)
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for i, scheme in enumerate(["Proposed", "FUT", "DQNO", "RAS"]):
        ax.bar(users + (i-1.5)*0.156, [values[scheme, k] for k in users], width=0.132,
               color=COLORS[i], edgecolor="0.25", linewidth=0.55, label=scheme+" Scheme")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set(xlabel="Number of users", ylabel=metric, xticks=users,
           ylim=(-200, 280) if number == 6 else (0, 8))
    if number == 6:
        ax.set_yticks(np.arange(-200, 281, 40))
    ax.legend(loc="upper right" if number == 6 else "upper left", fontsize=9)
    save(fig, number)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    training(2)
    bandwidth()
    training(5)
    bars(6)
    bars(7)
