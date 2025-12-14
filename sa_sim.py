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

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

# params
Ns = list(range(4,21))
B = 20
its = int(1e7)
n = int(sys.argv[1])

PLOT_DIR = f"results/leaf/SA/its_{its}/plot"
HIST_DIR = f"results/leaf/SA/its_{its}/hist"
CSV_DIR  = f"results/leaf/SA/its_{its}/csv"

for d in [PLOT_DIR, HIST_DIR, CSV_DIR]:
    ensure_dir(d)

beta0s = {
    4: 2.0,  
    5: 2.0,  
    6: 2.0,  
    7: 2.0,  
    8: 2.0,
    9: 2.0, 
    10: 1.0, 
    11: 1.0, 
    12: 1.0, 
    13: 2.0,
    14: 2.0, 
    15: 2.0, 
    16: 2.0, 
    17: 2.0, 
    18: 2.0,
    19: 2.0, 
    20: 2.0,
}

alphas = {
    4: 1.001,  
    5: 1.001,  
    6: 1.001,  
    7: 1.001,  
    8: 1.001,
    9: 1.001, 
    10: 1.0005, 
    11: 1.0005, 
    12: 1.0005, 
    13: 1.001,
    14: 1.001, 
    15: 1.001, 
    16: 1.001, 
    17: 1.001, 
    18: 1.001,
    19: 1.001, 
    20: 1.001,
}

update_intervals = {
    4: 1000,  
    5: 1000,  
    6: 1000,  
    7: 1000,  
    8: 1000,
    9: 1000, 
    10: 1000, 
    11: 1000, 
    12: 1000, 
    13: 5000,
    14: 1000, 
    15: 1000, 
    16: 1000, 
    17: 1000, 
    18: 1000,
    19: 1000, 
    20: 1000,
}

move_probs = {
    4: 0.8,  
    5: 0.3,  
    6: 0.8,  
    7: 0.8,  
    8: 0.3,
    9: 0.8, 
    10: 0.8, 
    11: 0.8, 
    12: 0.8, 
    13: 0.5,
    14: 0.8, 
    15: 0.8, 
    16: 0.8, 
    17: 0.8, 
    18: 0.8,
    19: 0.8, 
    20: 0.8,
}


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
            init_space_size="big",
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

def plot_energy_histories(histories, N, its, save_dir):
    plt.figure(figsize=(10,5))

    chains = np.array(histories)

    for chain in chains:
        plt.plot(chain, color="gray", alpha=0.3, linewidth=1)

    avg_energy = chains.mean(axis=0)
    plt.plot(avg_energy, color="red", linewidth=2)

    plt.xlabel("Iteration (log scale)", fontsize=12)
    plt.ylabel("Energy", fontsize=12)
    plt.xscale("log")
    plt.title(f"SA Energy Chains for N={N}", fontsize=12)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/sa_N{N}.png", dpi=150)
    plt.close()


def store_histories(histories, n, hist_dir):
    h = np.array(histories)
    np.save(os.path.join(hist_dir, f"{n}.npy"), h)



# execution
final_energies, conv_iters, histories = run_sa_chains(
    n,
    its,
    B,
    beta0s[n],
    alphas[n],
    update_intervals[n],
    move_probs[n],
)
metrics = compute_metrics(final_energies, conv_iters)
plot_energy_histories(histories, n, its, PLOT_DIR)
store_histories(histories, n, HIST_DIR)


row = {
    "N": n,
    "B": B,
    "iterations": its,
    "beta0": beta0s[n],
    "alpha": alphas[n],
    "update_interval": update_intervals[n],
    "move_prob": move_probs[n],
    **metrics,
}

pd.DataFrame([row]).to_csv(
    os.path.join(CSV_DIR, f"results{n}.csv"),
    index=False,
)