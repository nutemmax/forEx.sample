import numpy as np
from src.energyFunctions.countAttackingQueens import *
from tqdm import tqdm

# cooling schedules
def exponential_schedule(beta0, alpha):
    return lambda t: beta0 * (alpha ** t)

def linear_schedule(beta0, step):
    return lambda t: beta0 + step * t

def log_schedule(beta0):
    return lambda t: beta0 * np.log(2 + t)

class Simulator:
    def __init__(
        self,
        N=11,
        simulated_annealing=False,
        cooling_schedule="exponential",
        beta0=0.1,
        alpha=1.001,    # used only for exponential schedule
        step = 1,       # used for linear schedule
        update_interval=1000,
        seed = None
    ):
        self.N = N
        self.cut_off_time = None

        # SA settings
        self.simulated_annealing = simulated_annealing
        self.cooling_schedule = cooling_schedule
        self.beta0 = beta0
        self.alpha = alpha
        self.step = step
        self.update_interval = update_interval

        # global seeding
        # SEED = 42
        # np.random.seed(SEED)

        # LOCAL RNG - per simulator instance
        if seed is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = np.random.default_rng(seed)
    
    def _initialize_state(self, space_size):
        if space_size == "big":
            # return np.random.randint(low=0, high=self.N, size=(self.N, self.N))
            return self.rng.integers(low=0, high=self.N, size=(self.N, self.N))
        
        if space_size == "small":
            state = np.arange(self.N).repeat(self.N)
            # np.random.shuffle(state)
            self.rng.shuffle(state)
            return state.reshape(self.N, self.N)
    
    def _apply_new_move(self, counter: CounterAttackingQueensFast, move_prob):
        """move_prob : probability of picking an edit_height move. 
        Used to be called alpha but alpha is the cooling schedule parameter for SA."""

        def sample_edit_height():
            # x = np.random.randint(low=0, high=self.N)
            # y = np.random.randint(low=0, high=self.N)
            # z = np.random.randint(low=0, high=self.N)

            x = self.rng.integers(low=0, high=self.N)      
            y = self.rng.integers(low=0, high=self.N)      
            z = self.rng.integers(low=0, high=self.N)
            counter.edit_height((y, x), z)

        def sample_swap():
            # y1 = np.random.randint(low=0, high=self.N)
            # y2 = np.random.randint(low=0, high=self.N)
            # x1 = np.random.randint(low=0, high=self.N)
            # x2 = np.random.randint(low=0, high=self.N)

            y1 = self.rng.integers(low=0, high=self.N)
            y2 = self.rng.integers(low=0, high=self.N)  
            x1 = self.rng.integers(low=0, high=self.N)   
            x2 = self.rng.integers(low=0, high=self.N)  
            counter.swap_heights(y1, x1, y2, x2)

        # if np.random.rand() < move_prob:
        #     sample_edit_height()
        # else:
        #     sample_swap()

        if self.rng.random() < move_prob:
            sample_edit_height()
        else:
            sample_swap()

    
    def run_simulation(self,
                its,
                move_prob,
                init_space_size = "big",
        ):
        """
        Run a simulation of the Markov Chain and returns the history of energy for each time step
        
        :param its: Number of iterations
        :param move_prob: probability of selecting edit_height as a move (1-move_prob probability to use swap_queens instead)
        :param init_space_size: select 'big' to keep the default generation, 
            'small' to use a permutation with N queens for each layer.
        """
        self.cut_off_time = None
        state = self._initialize_state(init_space_size)
        counter = CounterAttackingQueensFast(state=state)
        history = [counter.compute_energy()]

        # cooling schedule
        if self.simulated_annealing:
            if self.cooling_schedule == "exponential":
                schedule = exponential_schedule(self.beta0, self.alpha)
            elif self.cooling_schedule == "linear":
                schedule = linear_schedule(self.beta0, self.step)
            elif self.cooling_schedule == "log":
                schedule = log_schedule(self.beta0)
            else:
                raise ValueError("Unknown cooling schedule.")
        else:
            # Standard MH w fixed beta
            schedule = lambda t: self.beta0

        beta_t = schedule(0)   # initial T
        block_index = 0        # how many times we've updated beta


        for i in tqdm(range(its)):
            self._apply_new_move(counter, move_prob)

            E_old = history[-1]
            E_new = counter.compute_energy()
            delta = E_new - E_old
            
            # simulated annealing
            if self.simulated_annealing and (i>0) and (i%self.update_interval == 0) : 
                beta_t = schedule(block_index)
                block_index += 1

            ratio = np.exp(-beta_t * delta)
            threshold = min(1, ratio)

            # if np.random.rand() > threshold:
            #     counter.revert_last_move()

            if self.rng.random() > threshold :
                counter.revert_last_move()
                history.append(E_old)
            else:
                history.append(E_new)
                            
            if history[-1] < 50 and self.cut_off_time is None:
                self.cut_off_time = i

        return history