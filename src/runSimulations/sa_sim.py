import os
import numpy as np
import pandas as pd
import sys
import yaml

# Ensure project root is importable when running as a script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model.simulator import Simulator
from src.runSimulations.utils import *

Ns = list(range(4,31))


def load_mh_config(path="src/runSimulations/configs/sa_config.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    betas0 = {int(k): float(v) for k, v in cfg["beta0s"].items()}
    alphas = {int(k): float(v) for k, v in cfg["alphas"].items()}
    updateIntervals = {int(k): int(v) for k, v in cfg["update_intervals"].items()}
    move_probs = {int(k): float(v) for k, v in cfg["move_probs"].items()}
    return betas0, alphas, updateIntervals, move_probs

n = int(sys.argv[1])
betas0,alphas, updateIntervals, move_probs = load_mh_config()
beta0 = betas0[n] if n in betas0 else 2.0
move_prob = move_probs[n] if n in move_probs else 0.8
alpha = alphas[n] if n in alphas else 1.001
updateInterval = updateIntervals[n] if n in updateIntervals else 1000

B = 2
its = int(1e3)


def run_sa_chains(
    N,
    its,
    B,
    beta0,
    alpha,
    update_interval,
    move_prob,
    seed_base=123,
):
    final_energies = []
    conv_iters     = []
    histories      = []

    for b in range(B):
        seed = seed_base + b

        sim = Simulator(
            N=N,
            simulated_annealing=True,
            cooling_schedule="exponential",
            beta0=beta0,
            alpha=alpha,
            update_interval=update_interval,
            seed=seed,
        )

        history = sim.run_simulation(
            its=its,
            move_prob=move_prob,
        )

        histories.append(history)
        final_energy = history[-1]
        final_energies.append(final_energy)

        if 0 in history:
            conv_iters.append(history.index(0))
        else:
            conv_iters.append(None)

    return final_energies, conv_iters, histories


def compute_metrics(final_energies, conv_iters):
    B = len(final_energies)

    avg_final_energy = float(np.mean(final_energies))
    std_final_energy = float(np.std(final_energies))
    min_final_energy = int(np.min(final_energies))
    max_final_energy = int(np.max(final_energies))

    # convergence statistics
    converged_mask = [e == 0 for e in final_energies]
    num_converged = sum(converged_mask)
    prop_converged = num_converged / B

    # mean convergence iteration (for converged chains)
    conv_times = [c for c, ok in zip(conv_iters, converged_mask) if ok]
    mean_conv_iter = float(np.mean(conv_times)) if len(conv_times) > 0 else None

    return {
        "avg_final_energy": avg_final_energy,
        "std_final_energy": std_final_energy,
        "min_final_energy": min_final_energy,
        "max_final_energy": max_final_energy,
        "num_converged": num_converged,
        "prop_converged": prop_converged,
        "mean_convergence_iter": mean_conv_iter
    }

def store_histories(histories, n):
    h = np.array(histories)
    np.save(f"results/simulation/SA/hist/{n}.npy", h)



# execution
final_energies, conv_iters, histories = run_sa_chains(
    n,
    its,
    B,
    beta0,
    alpha,
    updateInterval,
    move_prob,
)
metrics = compute_metrics(final_energies, conv_iters)

from runSimulations.plotting.plot import plot_energy_histories_piecewise_connected
plot_energy_histories_piecewise_connected(histories, n, "SA","results/simulation/SA/plot")
store_histories(histories, n)


row = {
    "N": n,
    "B": B,
    "iterations": its,
    "beta0": beta0,
    "alpha": alpha,
    "update_interval": updateInterval,
    "move_prob": move_prob,
    **metrics,
}

pd.DataFrame([row]).to_csv(f"./results/simulation/SA/csv/results{n}.csv", index=False)