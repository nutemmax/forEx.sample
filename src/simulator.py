import numpy as np
from src.energyFunctions.countAttackingQueens import *
from tqdm import tqdm

class Simulator:
    def __init__(self, N = 11):
        self.N = N
        self.cut_off_time = None
        SEED = 42
        np.random.seed(SEED)
    
    def _initialize_state(self, space_size):
        if space_size == "big":
            return np.random.randint(low=0, high=self.N, size=(self.N, self.N))
        
        if space_size == "small":
            state = np.arange(self.N).repeat(self.N)
            np.random.shuffle(state)
            return state.reshape(self.N, self.N)
    
    def _apply_new_move(self, counter: CounterAttackingQueensFast, alpha):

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

        if np.random.rand() < alpha:
            sample_edit_height()
        else:
            sample_swap()

    
    def run_simulation(self,
                its,
                beta,
                alpha,
                init_space_size = "big",
        ):
        """
        Run a simulation of the Markov Chain and returns the history of energy for each time step
        
        :param its: Number of iterations
        :param alpha: probability of selecting edit_height as a move (1-alpha probability to use swap_queens instead)
        :param init_space_size: select 'big' to keep the default generation, 
            'small' to use a permutation with N queens for each layer.
        """
        self.cut_off_time = None
        state = self._initialize_state(init_space_size)
        counter = CounterAttackingQueensFast(state=state)
        history = [counter.compute_energy()]

        for i in tqdm(range(its)):
            self._apply_new_move(counter, alpha)
            delta =  counter.compute_energy() - history[-1]
            ratio = np.exp(-beta * delta)
            threshold = min(1, ratio)

            if np.random.rand() > threshold:
                counter.revert_last_move()
                
            history.append(counter.compute_energy())
            
            if history[-1] < 50 and self.cut_off_time is None:
                self.cut_off_time = i

        return history