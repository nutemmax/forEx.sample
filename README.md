# 3D N-Queens Problem Solver

A Monte Carlo simulation framework for solving the 3D N-Queens problem using Markov Chain Monte Carlo (MCMC) methods, specifically Metropolis-Hastings (MH) and Simulated Annealing (SA).

## Overview

This project implements and compares two stochastic optimization algorithms for the 3D N-Queens problem:
- **Metropolis-Hastings (MH)**: MCMC sampling with fixed inverse temperature (beta)
- **Simulated Annealing (SA)**: MCMC with adaptive cooling schedules

The 3D N-Queens problem extends the classic chess problem to three dimensions: place N queens on an N×N×N board such that no two queens attack each other along any line (horizontal, vertical, or diagonal in any plane or through space).

### State Representation

The solution uses a **height matrix** model where:
- The board is an N×N grid (pillars)
- Each cell contains a height value (0 to N-1) representing the queen's z-coordinate
- Queens are positioned at coordinates (x, y, height[y][x])

## Project Structure

```
├── src/
│   ├── energyFunctions/
│   │   └── countAttackingQueens.py    # Energy function implementations
│   ├── model/
│   │   ├── simulator.py                # Core MCMC simulator
│   │   └── batch_simd_simulator.py     # Batch simulation support
│   ├── runSimulations/
│   │   ├── mh_sim.py                   # Metropolis-Hastings runner
│   │   ├── sa_sim.py                   # Simulated Annealing runner
│   │   ├── utils.py                    # Metrics computation
│   │   ├── configs/
│   │   │   ├── mh_config.yaml          # MH hyperparameters
│   │   │   └── sa_config.yaml          # SA hyperparameters
│   │   └── plotting/
│   │       ├── plot.py                 # Visualization utilities
│   │       └── plots_final.ipynb       # Analysis notebooks
│   └── gridsearch/
│       ├── gridsearch_MH.ipynb         # MH parameter tuning
│       └── gridsearch_SA.ipynb         # SA parameter tuning
├── results/
│   ├── gridsearch/                     # Grid search results
│   └── simulation/                     # Simulation outputs
├── run_mh.sh                           # Batch run MH for N=4..30
├── run_sa.sh                           # Batch run SA for N=4..30
├── requirements.txt                    # Python dependencies
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running Single Simulations

**Metropolis-Hastings:**
```bash
python src/runSimulations/mh_sim.py <N>
```

**Simulated Annealing:**
```bash
python src/runSimulations/sa_sim.py <N>
```

Where `<N>` is the board size (e.g., 4, 8, 11, etc.).

### Batch Simulations

Run multiple problem sizes in parallel:

**Metropolis-Hastings (N=4 to 20):**
```bash
bash run_mh.sh
```

**Simulated Annealing (N=4 to 30):**
```bash
bash run_sa.sh
```

Results are saved to:
- CSV files: `results/simulation/{MH,SA}/csv/resultsN.csv`
- Energy histories: `results/simulation/{MH,SA}/hist/N.npy`
- Plots: `results/simulation/{MH,SA}/plot/`

### Configuration

Algorithm parameters are configured via YAML files in `src/runSimulations/configs/`:

**`mh_config.yaml`** - Metropolis-Hastings parameters:
- `betas`: Inverse temperature for each N
- `move_probs`: Probability of edit_height vs swap move

**`sa_config.yaml`** - Simulated Annealing parameters:
- `beta0s`: Initial inverse temperature
- `alphas`: Cooling rate (exponential schedule)
- `update_intervals`: Steps between temperature updates
- `move_probs`: Probability of edit_height vs swap move

## Algorithm Details

### Energy Function

The energy is the number of attacking queen pairs. Two implementations are provided:

1. **`countAttackingQueensSlow(state)`**: O(N²) brute-force verification
2. **`CounterAttackingQueensFast`**: O(1) incremental updates using attack-line counters

The fast counter tracks queens on:
- Horizontal lines (x and y axes)
- Face diagonals (2D diagonals on xy, xz, yz planes)
- Space diagonals (4 types of 3D diagonals)

### Move Operators

- **`edit_height(pillar, new_height)`**: Change one queen's z-coordinate
- **`swap_heights(pillar1, pillar2)`**: Exchange heights of two queens

### Metropolis-Hastings

Fixed temperature MCMC:
```
Accept probability = min(1, exp(-beta * ΔE))
```

### Simulated Annealing

Temperature cooling schedules:
- **Exponential**: β(t) = β₀ × α^t
- **Linear**: β(t) = β₀ + step × t
- **Logarithmic**: β(t) = β₀ × log(2 + t)

## Output Metrics

Each simulation produces:
- `avg_final_energy`: Mean energy across B independent chains
- `std_final_energy`: Standard deviation of final energies
- `min_final_energy`, `max_final_energy`: Best/worst final states
- `num_converged`: Chains reaching zero energy
- `prop_converged`: Convergence success rate
- `mean_convergence_iter`: Average iterations to reach solution

## Performance Tuning

Grid search notebooks (`src/gridsearch/`) explore hyperparameter spaces:
- **Beta values**: Higher beta = more greedy, lower beta = more exploratory
- **Move probabilities**: Balance between local (edit) and global (swap) moves
- **Cooling schedules**: Trade-off between exploration and exploitation

Results are saved in `results/gridsearch/{MH,SA}/N_<size>/`.

## Visualization

Plotting utilities in `src/runSimulations/plotting/`:
- Energy trajectory plots
- Convergence histograms
- Parameter comparison charts

See `plots_final.ipynb` for analysis examples.

## Contributing

This project was developed for an EPFL Markov Chain course. Contributions welcome via pull requests.

## License

MIT License

## Authors

- Emma Anastassova(@nutemmax)
- Lorenzo Marogna (@MarognaLorenzo)
- Dario Sergo (@SergoDario)

## References

- 3D N-Queens problem formulation
- Metropolis-Hastings algorithm
- Simulated Annealing optimization
