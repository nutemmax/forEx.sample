import numpy as np
import matplotlib.pyplot as plt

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