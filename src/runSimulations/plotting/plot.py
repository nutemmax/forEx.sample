import matplotlib.pyplot as plt
import numpy as np
import os

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def plot_energy_histories_piecewise_connected(
    histories,
    N,
    method,
    save_dir,
    full_until=10_000,
    stride=1000,
):
    chains = np.array(histories)   # shape (B, T)
    B, T = chains.shape

    def build_iteration_axis_piecewise(length, full_until=10_000, stride=1000):
        if length <= full_until:
            return np.arange(length)

        first = np.arange(full_until)
        remaining = length - full_until
        second = full_until + stride * np.arange(remaining)

        return np.concatenate([first, second])
    
    iters = build_iteration_axis_piecewise(T, full_until, stride)

    early_mask = iters < full_until
    late_mask  = iters >= full_until

    # statistics over chains
    avg_energy = chains.mean(axis=0)
    min_energy_t = chains.min(axis=0)
    global_min_energy = chains.min()

    # figure
    plt.figure(figsize=(15, 7.75))

    for chain in chains:
        plt.plot(
            iters[early_mask],
            chain[early_mask],
            color="gray",
            alpha=0.40,
            linewidth=2
        )
        plt.plot(
            iters[late_mask],
            chain[late_mask],
            color="gray",
            alpha=0.40,
            linewidth=1.5,
        )

    # average energy
    plt.plot(
        iters[early_mask],
        avg_energy[early_mask],
        color="blue",
        alpha=0.85,
        linewidth=3,
        label="Average energy",
    )
    plt.plot(
        iters[late_mask],
        avg_energy[late_mask],
        color="blue",
        alpha=0.85,
        linewidth=3.5,
    )

    # minimum energy over chains
    plt.plot(
        iters[early_mask],
        min_energy_t[early_mask],
        color="red",
        alpha=0.85,
        linewidth=3,
        label="Minimum energy",
    )
    plt.plot(
        iters[late_mask],
        min_energy_t[late_mask],
        color="red",
        alpha=0.85,
        linewidth=3.5,
    )

    # global minimum horizontal line
    plt.axhline(
        y=global_min_energy,
        color="green",
        linestyle=":",
        linewidth=3.5,
        label=r"Global minimum E reached",
    )

    plt.xlabel("Iteration", fontsize=28)
    plt.ylabel("Energy (E)", fontsize=28)
    plt.xscale("log")
    plt.title(f"{method} Energy Trajectories (N = {N})", fontsize=35)

    plt.tick_params(axis="both", which="major", labelsize=24)
    plt.tick_params(axis="both", which="minor", labelsize=24)

    plt.legend(fontsize=28, frameon=False)
    plt.tight_layout()

    # save
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{method}_energy_N_{N}.png"
    plt.savefig(
        os.path.join(save_dir, filename),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def plot_final_energy_vs_N_MH_SA(
    Ns,
    mh_min,
    mh_mean,
    mh_std,
    sa_min,
    sa_mean,
    sa_std,
    save_path=None,
):
    plt.figure(figsize=(18, 11))

    Ns = np.array(Ns)

    # MH
    # average
    plt.errorbar(
        Ns,
        mh_mean,
        yerr=mh_std,
        fmt="o",
        markersize=18,
        color="tab:blue",
        alpha=0.5,
        ecolor="tab:blue",
        elinewidth=3,
        capsize=3,
        capthick=3,
        zorder=1,
        label=r"MH average $\pm \sigma$",
    )

    # Minimum 
    plt.plot(
        Ns,
        mh_min,
        linestyle="--",
        marker="s",
        markersize=10,
        linewidth=3,
        color="navy",
        zorder=3,
        label="MH minimum",
    )

    # SA
    # Average 
    plt.errorbar(
        Ns,
        sa_mean,
        yerr=sa_std,
        fmt="o",
        markersize=18,
        color="tab:red",
        alpha=0.5,
        ecolor="tab:red",
        elinewidth=3,
        capsize=3,
        capthick=3,
        zorder=1,
        label=r"SA average $\pm \sigma$",
    )

    # Minimum
    plt.plot(
        Ns,
        sa_min,
        linestyle="--",
        marker="s",
        markersize=10,
        linewidth=3,
        color="maroon",
        zorder=3,
        label="SA minimum",
    )

    plt.axhline(
    y=0,
    color="green",
    linestyle=":",
    linewidth=4,
    alpha=0.9,
    zorder=0,
    label="Zero energy",
    )

    # labels and title
    plt.xlabel("N", fontsize=35)
    plt.ylabel("Final energy", fontsize=35)
    plt.title("Final Energy vs System Size: MH vs SA", fontsize=40, pad=12)

    # grid
    plt.grid(True, alpha=0.25, linewidth=1)

    # ticks
    plt.xticks(Ns)
    plt.tick_params(axis="x", which="major", labelsize=27, length=7, width=2)
    plt.tick_params(axis="y", which="major", labelsize=35, length=7, width=2)
    plt.tick_params(axis="y", which="minor", labelsize=35, length=7, width=2)
    plt.tick_params(axis="x", which="minor", labelsize=27, length=7)

    # legend
    plt.legend(fontsize=35, frameon=False, loc="best", ncol=2)
    plt.tight_layout()

    if save_path is not None:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()
