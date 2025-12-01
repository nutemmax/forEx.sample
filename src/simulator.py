import numpy as np
from src.energyFunctions.countAttackingQueens import *
from tqdm import tqdm

class Simulator:
    def __init__(self, N = 11):
        self.N = N
        SEED = 42
        np.random.seed(SEED)

    
    def _apply_new_move(self, counter: CounterAttackingQueensFast, m):

        def sample_edit_height():
            x = np.random.randint(low=0, high=self.N)
            y = np.random.randint(low=0, high=self.N)
            z = np.random.randint(low=0, high=self.N)
            counter.edit_height((y, x), z)

        def sample_swap():
            y1 = np.random.randint(low=0, high=self.N)
            y2 = np.random.randint(low=0, high=self.N)
            x1 = np.random.randint(low=0, high=self.N)
            x2 = np.random.randint(low=0, high=self.N)
            counter.swap_heights(y1, x1, y2, x2)

        if np.random.rand() < m:
            sample_edit_height()
        else:
            sample_swap()

    
    def run_simulation(self, its, beta, m):
        state = np.random.randint(low=0, high=self.N, size=(self.N, self.N))
        counter = CounterAttackingQueensFast(state=state)
        history = [counter.compute_energy()]

        for _ in tqdm(range(its)):

            self._apply_new_move(counter, m)
            delta =  counter.compute_energy() - history[-1]
            ratio = np.exp(-beta * delta)
            threshold = min(1, ratio)

            if np.random.rand() > threshold:
                counter.revert_last_move()
                
            history.append(counter.compute_energy())
        return history