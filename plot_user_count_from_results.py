"""Plot a user-count comparison from saved experiment artifacts.

This script never trains or re-evaluates a policy.  For PPO, trajectory
ablation, and DQN it selects the newest matching individual evaluation.  The
random-action value is read from a matching saved random-policy evaluation.
Historical E/D results and mismatched experiment signatures are rejected.
"""
from scheme_naming import save_scheme_figure

import argparse
from dataclasses import replace
import csv
import json
import re
from pathlib import Path
from config import config

from run_user_count_comparison import (
    EVALUATES_ROOT,
    METHOD_ORDER,
    RUNS_ROOT,
    save_rows,
    timestamp,
    user_count_tag,
    experiment_signature,
)


TRAINED_METHODS = ("PPO", "Trajectory ablation", "DQN")
RANDOM_METHOD = "Random action"


def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_evaluation_rows(path):
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return []


def seed_from_artifact(manifest, directory_name):
    signature = manifest.get("experiment_signature", {})
    value = manifest.get("training_seed", signature.get("training_seed"))
    if value is not None:
        return int(value)
    match = re.search(r"_seed(\d+)(?:_|$)", directory_name)
    return int(match.group(1)) if match else None


def is_individual_evaluation(eval_dir, manifest):
    name = eval_dir.name.lower()
    if "evaluate_saved_user_count" in name:
        return False
    return manifest.get("mode") != "plot_from_saved_artifacts"


def collect_latest_evaluations(user_counts, seed, eval_episodes):
    """Accept direct single- or multi-method runs with matching RAS and configuration."""
    selected = {}
    for result_file in sorted(EVALUATES_ROOT.glob("*/evaluation_results.csv")):
        eval_dir = result_file.parent
        manifest = read_json(eval_dir / "manifest.json")
        if manifest.get("experiment_signature") != experiment_signature(seed):
            continue
        if not is_individual_evaluation(eval_dir, manifest):
            continue
        artifact_seed = seed_from_artifact(manifest, eval_dir.name)
        if artifact_seed is not None and artifact_seed != seed:
            continue

        for raw in read_evaluation_rows(result_file):
            try:
                method = raw["method"]
                users = int(raw["users"])
                episodes = int(raw["eval_episodes"])
                mean = float(raw["mean_total_reward"])
                std = float(raw.get("reward_std", 0.0) or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            if (
                method not in METHOD_ORDER
                or users not in user_counts
                or episodes != eval_episodes
            ):
                continue

            # Directory names begin with a sortable YYYYMMDD_HHMMSS timestamp.
            key = (method, users)
            selected[key] = {
                "method": method,
                "users": users,
                "mean_total_reward": mean,
                "reward_std": std,
                "eval_episodes": episodes,
                "evaluation_seed_start": raw.get("evaluation_seed_start", ""),
                "source_run": raw.get("source_run", ""),
                "source_artifact": result_file.as_posix(),
            }
    return selected


def apply_evaluation_overrides(selected, overrides, seed, eval_episodes):
    """Replace selected points with evaluations tied to explicitly named runs."""
    for method, users_text, run_reference in overrides:
        users = int(users_text)
        if method not in TRAINED_METHODS:
            raise ValueError(
                f"Unsupported override method {method!r}; choose one of "
                f"{', '.join(TRAINED_METHODS)}."
            )
        prefix = timestamp_prefix(Path(run_reference).name)
        if prefix is None:
            raise ValueError(
                f"Override run must begin with YYYYMMDD_HHMMSS: {run_reference}"
            )

        matches = []
        reference_name = Path(run_reference).name
        reference_is_evaluation = "_evaluate_" in reference_name
        for result_file in sorted(EVALUATES_ROOT.glob("*/evaluation_results.csv")):
            manifest = read_json(result_file.parent / "manifest.json")
            if manifest.get("experiment_signature") != experiment_signature(seed):
                continue
            if not is_individual_evaluation(result_file.parent, manifest):
                continue
            artifact_seed = seed_from_artifact(manifest, result_file.parent.name)
            if artifact_seed is not None and artifact_seed != seed:
                continue
            for raw in read_evaluation_rows(result_file):
                try:
                    same_point = (
                        raw["method"] == method
                        and int(raw["users"]) == users
                        and int(raw["eval_episodes"]) == eval_episodes
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                source_prefix = timestamp_prefix(Path(raw.get("source_run", "")).name)
                artifact_prefix = timestamp_prefix(result_file.parent.name)
                matched_reference = (
                    artifact_prefix == prefix if reference_is_evaluation
                    else source_prefix == prefix
                )
                if same_point and matched_reference:
                    matches.append((result_file, raw))

        if not matches:
            raise RuntimeError(
                f"No saved {method} evaluation for K={users} was found for "
                f"run {run_reference}."
            )
        result_file, raw = matches[-1]
        selected[(method, users)] = {
            "method": method,
            "users": users,
            "mean_total_reward": float(raw["mean_total_reward"]),
            "reward_std": float(raw.get("reward_std", 0.0) or 0.0),
            "eval_episodes": int(raw["eval_episodes"]),
            "evaluation_seed_start": raw.get("evaluation_seed_start", ""),
            "source_run": raw.get("source_run", ""),
            "source_artifact": result_file.as_posix(),
        }
    return selected


def timestamp_prefix(name):
    match = re.match(r"(\d{8}_\d{6})", name)
    return match.group(1) if match else None


def resolve_run(source_run):
    """Resolve a run even if the user renamed its folder after evaluation."""
    if source_run:
        source = Path(source_run)
        if source.is_dir():
            return source
        local = RUNS_ROOT / source.name
        if local.is_dir():
            return local
        prefix = timestamp_prefix(source.name)
        if prefix:
            matches = sorted(path for path in RUNS_ROOT.glob(f"{prefix}*") if path.is_dir())
            if matches:
                return matches[-1]
    return None


def assemble_rows(user_counts, seed, eval_episodes, overrides=()):
    selected = collect_latest_evaluations(user_counts, seed, eval_episodes)
    selected = apply_evaluation_overrides(
        selected, overrides, seed, eval_episodes
    )
    missing = [
        (method, users)
        for method in METHOD_ORDER
        for users in user_counts
        if (method, users) not in selected
    ]
    if missing:
        formatted = ", ".join(f"{method}/K={users}" for method, users in missing)
        raise RuntimeError(
            "Cannot draw a complete comparison because saved evaluations are "
            f"missing: {formatted}"
        )

    return [
        selected[(method, users)]
        for users in user_counts
        for method in METHOD_ORDER
    ]


def plot_comparison(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "PPO": ("black", "-", "o", "Proposed PPO"),
        "Trajectory ablation": ("#9b4db1", ":", "D", "Trajectory ablation"),
        "DQN": ("#2f7fc1", "-.", "^", "DQN"),
        "Random action": ("#ff2020", "--", "s", "Random action"),
    }
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 13,
        "axes.labelweight": "bold",
    })
    fig, ax = plt.subplots(figsize=(9.2, 6.7))
    for method in METHOD_ORDER:
        points = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: int(row["users"]),
        )
        color, linestyle, marker, label = styles[method]
        ax.plot(
            [int(row["users"]) for row in points],
            [float(row["mean_total_reward"]) for row in points],
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=2.2,
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=1.8,
            label=label,
        )

    user_counts = sorted({int(row["users"]) for row in rows})
    ax.set_xticks(user_counts)
    ax.set_xlim(min(user_counts) - 0.18, max(user_counts) + 0.18)
    ax.set_xlabel("Number of users", fontsize=16)
    ax.set_ylabel("Total reward", fontsize=16)
    ax.grid(True, alpha=0.28)
    ax.legend(
        loc="best",
        fontsize=13,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
    )
    fig.tight_layout()
    save_scheme_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_table(rows, user_counts):
    lookup = {(row["method"], int(row["users"])): row for row in rows}
    print("\nSaved-result comparison (total reward)")
    print("K  " + "  ".join(f"{method:>21}" for method in METHOD_ORDER))
    for users in user_counts:
        values = "  ".join(
            f"{float(lookup[(method, users)]['mean_total_reward']):21.3f}"
            for method in METHOD_ORDER
        )
        print(f"{users}  {values}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the complete user-count comparison from saved results only."
    )
    parser.add_argument("--user_counts", nargs="+", type=int, default=[3, 4, 5, 6, 7, 8])
    parser.add_argument("--eval_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--actor_lr", type=float, help="Match the comparison runner actor learning rate")
    parser.add_argument(
        "--override",
        nargs=3,
        action="append",
        default=[],
        metavar=("METHOD", "K", "RUN"),
        help=(
            "Use the saved evaluation associated with a specific training run. "
            "Repeat for additional points."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.actor_lr is not None:
        config.ppo = replace(config.ppo, actor_lr=args.actor_lr)
    user_counts = sorted(set(args.user_counts))
    rows = assemble_rows(
        user_counts, args.seed, args.eval_episodes, args.override
    )
    expected = len(user_counts) * len(METHOD_ORDER)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} points, assembled {len(rows)}.")

    output_dir = EVALUATES_ROOT / (
        f"{timestamp()}_evaluate_saved_user_count_{user_count_tag(user_counts)}"
    )
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=False)
    save_rows(output_dir / "evaluation_results.csv", rows)
    plot_path = plot_dir / "user_count_comparison.png"
    plot_comparison(rows, plot_path)

    manifest = {
        "artifact_schema_version": 4,
        "experiment_signature": experiment_signature(args.seed),
        "mode": "plot_from_saved_artifacts",
        "user_counts": user_counts,
        "methods": list(METHOD_ORDER),
        "seed": args.seed,
        "eval_episodes": args.eval_episodes,
        "overrides": [[method, k, Path(run).name] for method, k, run in args.override],
        "point_count": len(rows),
        "selection_rule": (
            "Newest matching saved evaluation for PPO, trajectory ablation, "
            "and DQN, plus a directly saved Random action evaluation; "
            "all must match the current complete experiment signature."
        ),
        "warning": (
            "Historical E/D runs and mismatched parameter signatures are excluded."
        ),
        "sources": [
            {
                "method": row["method"],
                "users": row["users"],
                "source_artifact": row["source_artifact"],
                "source_run": row["source_run"],
            }
            for row in rows
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_table(rows, user_counts)
    print(f"\nSaved {expected}-point table: {output_dir / 'evaluation_results.csv'}")
    print(f"Saved comparison plot: {plot_path}")


if __name__ == "__main__":
    main()
