import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import sys

import importlib
from src import simulator
importlib.reload(simulator)
from src.simulator import Simulator

Ns = list(range(4,21))
Ns, len(Ns)

betas = {
    4: 5.0,
    5: 3.0,
    6: 5.0,
    7: 5.0,
    8: 3.0,
    9: 3.0,
    10: 2.0,
    11: 2.0,
    12: 3.0,
    13: 2.0,
    14: 2.0,
    15: 2.0,
    16: 2.0,
    17: 2.0,
    18: 2.0,
    19: 2.0,
    20: 2.0,
    100: 2.0,
    101: 2.0,
}

move_probs = {
    4: 0.8,
    5: 0.5,
    6: 0.8,
    7: 0.5,
    8: 1.0,
    9: 0.8,
    10: 0.5,
    11: 0.5,
    12: 0.8,
    13: 0.8,
    14: 0.8,
    15: 0.8,
    16: 0.8,
    17: 1.0,
    18: 0.8,
    19: 0.8,
    20: 0.8,
    100: 0.8,
    101: 0.8,
}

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
            init_space_size="big"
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

def plot_energy_histories(histories, N, beta0, move_prob, its, save_dir):
    """
    histories: list of B energy trajectories (lists)
    """
    plt.figure(figsize=(10,5))

    chains = np.array(histories)

    # Plot each chain in gray
    for chain in chains:
        plt.plot(chain, color="gray", alpha=0.3, linewidth=1)

    # Plot average energy
    avg_energy = chains.mean(axis=0)
    plt.plot(avg_energy, color="red", linewidth=2, label="Average energy")

    plt.xlabel("Iteration (log scale)",fontsize=12)
    plt.ylabel("Energy",fontsize=12)
    plt.xscale("log")
    plt.title(f"MH Energy Chains for N = {N}",fontsize=12)
    plt.legend()
    plt.tight_layout()

    filename = f"plot_N{N}_its{its}_beta{beta0}_move{move_prob}_avg_energy.png"
    filepath = os.path.join(save_dir, filename)

    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

def store_histories(histories, n):
    h = np.array(histories)
    np.save(f"results/leaf/MC/hist/{n}.npy", h)

res = {}
all_rows = []

B = 20
its = int(1e9)

n = int(sys.argv[1])

final_energies, conv_iters, histories = run_mh_chains(
    n,
    its,
    B,
    betas[n],
    move_probs[n]
)
res[n] = final_energies, conv_iters, histories

metrics = compute_metrics(final_energies, conv_iters)

plot_energy_histories(histories, n, betas[n], move_probs[n], its, "results/leaf/MC/plot")
store_histories(histories, n)


row = {
    "N": n,
    "B": B,
    "iterations": its,
    "beta0": betas[n],
    "move_prob": move_probs[n],
    **metrics
}

all_rows.append(row)

pd.DataFrame(all_rows).to_csv(f"./results/leaf/MC/csv/results{n}.csv", index=False)



data = pd.DataFrame(all_rows)


