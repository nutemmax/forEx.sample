import numpy as np
import pandas as pd
import sys
import os
import yaml

# Ensure project root is importable when running as a script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.model.simulator import Simulator
from src.runSimulations.utils import *

Ns = list(range(4,31))

def load_mh_config(path="src/runSimulations/configs/mh_config.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    betas = {int(k): float(v) for k, v in cfg["betas"].items()}
    move_probs = {int(k): float(v) for k, v in cfg["move_probs"].items()}

    return betas, move_probs


n = int(sys.argv[1])
betas, move_probs = load_mh_config()
beta = betas[n] if n in betas else 2.0
move_prob = move_probs[n] if n in move_probs else 0.8

B = 2
its = int(1e3)


def run_mh_chains(
    N,
    its,
    B,
    beta0,
    move_prob,
    seed_base=123
):
    """
    Run B independent MH chains with fixed beta=beta0.
    Returns:
        final_energies: list of length B
        conv_iters: list of convergence iterations (or None)
        histories: list of B energy trajectories
    """
    final_energies = []
    conv_iters     = []
    histories      = []

    for b in range(B):
        seed = seed_base + b    # reproducibility

        sim = Simulator(
            N=N,
            simulated_annealing=False,   # MH only
            beta0=beta0,                # fixed beta
            seed=seed
        )

        history = sim.run_simulation(
            its=its,
            move_prob=move_prob,
        )

        histories.append(history)

        final_energy = history[-1]
        final_energies.append(final_energy)

        # convergence iteration (first time energy hits zero)
        if 0 in history:
            conv_iters.append(history.index(0))
        else:
            conv_iters.append(None)

    return final_energies, conv_iters, histories

def store_histories(histories, n):
    h = np.array(histories)
    np.save(f"results/simulation/MH/hist/{n}.npy", h)

final_energies, conv_iters, histories = run_mh_chains(
    n,
    its,
    B,
    beta,
    move_prob,
)

from runSimulations.plotting.plot import plot_energy_histories_piecewise_connected
plot_energy_histories_piecewise_connected(histories, n, "MH","results/simulation/MH/plot")
store_histories(histories, n)

metrics = compute_metrics(final_energies, conv_iters)
row = {
    "N": n,
    "B": B,
    "iterations": its,
    "beta0": beta,
    "move_prob": move_prob,
    **metrics
}
pd.DataFrame([row]).to_csv(f"./results/simulation/MH/csv/results{n}.csv", index=False)