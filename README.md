# Probabilistic semantic communication for UAV–CS collaborative computing

This NumPy simulator compares task offloading, semantic compression, radio and
compute allocation, and lateral UAV motion. The user-count experiment is in
`run_user_count_comparison.py`. No previous results or local checkpoints are
needed for a fresh run. All commands below assume the project root.

## Quick start

Use Python 3.9 or later and a fresh virtual environment. For PowerShell:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pytest -q tests
& $py run_k6_8rb.py --all --seed 62 --check-only
```

On Linux or macOS, use the virtual environment's `bin/python` instead.
The check command validates the six-UE configuration without starting training.

## Reproduce the experimental figures

Run these commands from the repository root after installing the dependencies.
They read the bundled artifacts without retraining or changing the checkpoints.

```powershell
& $py verify.py
& $py plot_figures.py
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $py replay.py
```

On Linux or macOS use the same scripts with Python from your environment.
The plot script writes five SVG files to `outputs/`. Replay evaluates
the saved policies and checks the numerical values for Figures 4, 6 and 7.
The verifier compares the raw training curves for Figures 2 and 5 with the
original logs and checks every model against its SHA-256 digest.

| Figure | Data under `data/` | Experiment |
|---|---|---|
| 2 | fig2.csv | Four UEs, 12 RBs per band. Three actor learning rates, 10,000 episodes each. |
| 4 | fig4.csv | Five UEs, six bandwidths. One adaptive PPO policy and three fixed-ratio greedy controls. |
| 5 | fig5.csv | Five UEs. The first 9,000 episodes of each of the PPO, FUT and DQNO training runs. |
| 6 | fig6_7.csv | Mean episode reward by UE count and scheme. |
| 7 | fig6_7.csv | System energy efficiency in Mbit/J for the same runs. |

The curve tables include the original reward, the plotted smoothed series
and the local standard deviation. The shading describes local variation
within a run. Figures 6 and 7 use eight RBs per band and one training seed
per user count. The three- to five-UE cases use seed 42. The six-UE case
uses seed 62, selected after inspecting multiple training runs. These
comparisons do not measure variability across training seeds. Evaluation
uses 100 episodes with seeds 30000 through 30099.

The experiment index (`data/experiments.csv`) maps figures to 15 training runs.
Each folder under `experiments/` contains the configuration in `manifest.json`,
a `best_model.npz` checkpoint under `models/` and training and validation logs
under `logs/`. Figures 4 through 7 reuse the five-UE PPO checkpoint. RAS and
the fixed-ratio greedy controls require no trained weights. Use the archived
checkpoints to replay the evaluation. Fresh training can vary across software
versions and numerical libraries.

## Running new experiments

### Evaluate RAS alone

```powershell
& $py run_user_count_comparison.py --methods random --user_counts 3 4 5 6 --actor_lr 1e-4 --eval_episodes 100 --seed 42
```

This command draws actions and evaluates them. It does not train a network.
The learning rate here keeps the experiment signature compatible with the
comparison below and has no effect on RAS. With eight RBs on each band and
test seeds 30000 through 30099, the following rounded values provide a check.

| UEs | Mean episode reward | System efficiency (Mbit/J) |
|---:|---:|---:|
| 3 | −148.84 | 1.42 |
| 4 | −161.82 | 1.52 |
| 5 | −171.27 | 1.58 |
| 6 | −178.22 | 1.48 |

### Train and compare all four schemes

The following commands start long experiments. Run only the scenario you need.

```powershell
# Training seeds used for the user-count plots.
& $py run_user_count_comparison.py --user_counts 3 4 5 --methods all --actor_lr 1e-4 --eval_episodes 100 --seed 42
& $py run_k6_8rb.py --all --seed 62
```

The six-UE launcher reads only numerical settings from `k6_8rb_reference.json`
and checks them against the simulator. Without `--all` it runs PPO and FUT.
Use `--ppo-only` for PPO alone. Each trained method runs for 10,000 episodes.
Use the same prespecified seeds for all trained schemes. Since RAS is fixed
across training seeds, repeated RAS evaluations on the same test episodes
do not provide independent samples.

## Configuration and reproducibility

| Parameter | User-count comparison |
|---|---|
| UE deployment | First K positions from `user_count_user_pool` in `config.py` |
| Time | 20 slots of 0.5 s, 19 position transitions |
| UAV | (40, 110) to (180, 30) m, altitude 60 m, lateral limit 22 m |
| Speed and acceleration limits | 22 m/s and 5 m/s² |
| Ground CS | (280, 170) m |
| Total bandwidth | 2.6 MHz across two orthogonal bands, 8 RBs per band |
| UE, CS and UAV CPU frequencies | 1.2, 14 and 12 GHz |
| Task input | 0.55–1.25 Mbit per UE per slot, 800 cycles per bit |
| Power limit | 0.2 W per UE per link |
| Compression | Payload fraction retained, lower bound 0.30 |
| Reference learning rates | PPO actor 0.0001, critic 0.0008, DQN 0.0003 |

The general configuration keeps its actor learning rate of 0.0006. Pass
`--actor_lr 1e-4` for the reference comparison. The six-UE launcher sets it
automatically. The independent single-scenario examples in `main.py`,
`train.py` and `evaluate.py` use the standalone environment (4 MHz and a
different five-UE layout). Do not pool these examples with the user-count
experiment. In source identifiers, `gd` denotes a UE and `bs` the ground CS.

For the user-count runner, the training environment uses seed S, PPO and FUT
use S+1, and DQNO uses S+101. Validation starts at 20000 and uses ten episodes
every 100 training episodes. Each method saves its initial policy. PPO and FUT
replace the checkpoint when mean validation reward exceeds the saved score
by more than 0.1. DQNO replaces it on any strict improvement. Neither rule
terminates training. Final tests start at 30000. Pre-training diagnostic
curves use separate reference episodes starting at 40000. The single-scenario
entry point uses its own evaluation seed ranges.

## Methods

- **Proposed** uses PPO for joint resource and motion decisions. PPO collects
  200 transitions per rollout. The log standard deviation follows a cosine
  schedule over 8,000 episodes, taking the standard deviation from 1.60 to 0.15.
- **FUT** trains a separate PPO with the motion output removed. The decoder
  inserts a motion logit of −20, giving a tracking gain near zero and a
  numerically straight trajectory.
- **DQNO** learns five Q-values. At evaluation it chooses one template for the
  entire slot. The templates are local processing, two balanced splits at
  compression ratios 0.4 and 0.7, a 20/40/40 split at 0.5, and near-full
  offloading at 0.5. Resource feasibility rules can change the nominal split.
  Training uses epsilon-greedy exploration, decaying to 0.05 over 8,000 episodes.
- **RAS** draws every entry of the full raw action vector independently from
  a standard normal distribution at each slot, including the motion entry.
  The generator is reset to the environment episode seed plus 991. The raw
  scores pass through the same decoder and motion filter as PPO. Consequently
  the decoded shares need not be independent or normally distributed.
  Uniform sampling from the DQNO templates is a separate historical control.
  See `psc_uav_lac/baselines.py` and `tests/test_ras.py`.

## Resource decisions

Each RB has K user scores and an inactivity score. The decoder adds
\`inactive_rb_score\` (−0.15 by default) to the last score before taking the
maximum. This shared bias slightly discourages idle RBs. A UE without an RB
on a given band receives zero offloading share on that link. The remaining
shares, including local processing, are renormalized. If both links are
inactive, the whole task stays local. Each active server allocates its
minimum CPU shares first and uses a learned fraction of the residual budget.
The same feasibility checks apply to each method. They do not guarantee that
all tasks meet the deadline.

## Timing, motion and metrics

Local computation precedes semantic compression. The two active offloading
links operate in parallel. Remote processing starts after the slower link
finishes and ends with the slower active server. An unfinished task stops at
the slot boundary. It contributes zero completed bits and retains the energy
spent up to that boundary. Each link and processor has its own active time.

The simulator multiplies the lateral displacement of the task-weighted UE
centroid by 4 and clips the target to the corridor. The raw acceleration in
SI units is `xi * (target_offset - offset) - 1.5 * lateral_velocity`, with a
unit position gain in s⁻² and a damping gain of 1.5 s⁻¹. The scalar filter
bounds acceleration, speed and displacement, checks terminal reachability,
and screens candidate accelerations for braking distance. It does not invoke
a full-horizon QP solver. The position feedback uses metres directly.
Replacing it with a normalized position error changes the controller unless
the gain is converted accordingly.

The slot reward is the mean per-UE efficiency in Mbit/J minus 10.5 times the
fraction of UEs missing the deadline. Episode reward sums the 20 slot rewards.
The system efficiency divides **all completed original bits by all execution
energy** across test episodes, then converts to Mbit/J. Propulsion and hovering
energy are excluded. A larger reward need not imply a larger system efficiency.

## Files and outputs

- `results/runs/` contains a directory per trained model with weights, logs,
  plots and a training manifest. `logs/training_rewards.csv` contains training
  returns. `logs/convergence.csv` contains validation scores.
- `results/evaluates/` contains evaluation CSV and JSON tables, plots and a
  manifest. Use `mean_total_reward` for the reward comparison and
  `system_energy_efficiency_Mbit_per_J` for the pooled energy comparison.
  `mean_user_slot_energy_efficiency_Mbit_per_J` averages individual ratios.
- `--resume_ppo`, `--resume_ablation` and `--resume_dqn` reuse matching
  checkpoints for evaluation. A missing match triggers fresh training.
  Use `plot_user_count_from_results.py` for a saved-only reward comparison
  with the same user counts, seed, actor learning rate and evaluation length.
  It rejects old signatures that lack the RAS definition. Pre-existing
  checkpoint logs can still contain a historical template-based reference.
- See [scheme names](SCHEME_NAMING.md) for the correspondence between CSV
  identifiers and plot legends.
