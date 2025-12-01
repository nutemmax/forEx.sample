from tqdm import tqdm
import numpy as np

class MonteCarloMarkov:

    def __init__(self,beta=0.5, N=20,batch_dimension=20,simulated_annealing=False, coloring_scheme=False,seed=None, move_size=1):
        self.beta=beta
        self.N=N
        self.simulated_annealing=simulated_annealing
        self.coloring_scheme=False
        self.batch_dimension=batch_dimension # we run a certain number of trajectories simultaneously
        self.seed=seed
        self.move_size=move_size # I will select a certain set of i j pairs and propose new configuration. If move_size=1 just one queen is selected, if move size>1 then multiple queens will be selected. I will compute 
        self.K_prime=None
        self.metropolis_hasting_prob=-1
        self.energy_history=[]

    def initialize_matrix_of_coordinates(self):
        if self.seed is None:
            pass
        else:
            np.random.seed(self.seed)
        self.K = np.random.randint(low=0, high=self.N, size=(self.batch_dimension,self.N, self.N))
        self.energy_old=self.batch_energy_vectorized(self.K)

    def propose_trial_moves(self):
        i_sets= np.random.randint(low=0, high=self.N, size=(self.batch_dimension,self.move_size)) # for every matrix (batch size) select move_size queen to move
        j_sets= np.random.randint(low=0, high=self.N, size=(self.batch_dimension,self.move_size))
        k_sets= np.random.randint(low=0, high=self.N, size=(self.batch_dimension,self.move_size))
        batch_idx = np.arange(self.batch_dimension)[:, None]  
        self.K_prime =np.copy(self.K)
        self.K_prime[batch_idx, i_sets, j_sets] = k_sets
        
    def batch_energy_vectorized(self,K_batch):
        """
        Computation of the energy for the full batch matrix.
        """
        B, N, _ = K_batch.shape
        M = N * N  # number of queens per batch element

        # flatten last two dimensions
        K_flat = K_batch.reshape(B, M)
        
        # coordinate grids
        idx = np.arange(N)
        I, J = np.meshgrid(idx, idx, indexing='ij')
        I_flat = I.ravel()
        J_flat = J.ravel()

        # expand coordinates to batch dimension
        # shape (B, M, 1) and (B, 1, M) to compute all pairwise differences
        Ii = np.broadcast_to(I_flat, (B, M))[:, :, None]  # (B, M, 1)
        Ji = np.broadcast_to(J_flat, (B, M))[:, :, None]
        Ki = K_flat[:, :, None]

        Ij = np.broadcast_to(I_flat, (B, M))[:, None, :]  # (B, 1, M)
        Jj = np.broadcast_to(J_flat, (B, M))[:, None, :]
        Kj = K_flat[:, None, :]

        # compute pairwise differences
        di = Ii - Ij  # (B, M, M)
        dj = Ji - Jj
        dk = Ki - Kj

        # upper triangle mask (to count each unordered pair once)
        mask_upper = np.triu(np.ones((M, M), dtype=bool), k=1)[None, :, :]  # (1, M, M)

        # attack conditions
        share_two = ((di==0)&(dj==0)) | ((di==0)&(dk==0)) | ((dj==0)&(dk==0))
        diag_k = (dk==0) & (np.abs(di)==np.abs(dj))
        diag_j = (dj==0) & (np.abs(di)==np.abs(dk))
        diag_i = (di==0) & (np.abs(dj)==np.abs(dk))
        diag_3d = (np.abs(di)==np.abs(dj)) & (np.abs(dj)==np.abs(dk)) & (np.abs(di)!=0)

        attack = share_two | diag_k | diag_j | diag_i | diag_3d
        attack = attack & mask_upper  # count each pair once

        # sum over pairs for each batch
        energies = np.count_nonzero(attack, axis=(1,2))
        return energies
        
    def compute_Delta_E_and_do_accept_reject(self):
        if self.K_prime is not None:
            energy_prime = self.batch_energy_vectorized(self.K_prime)
            self.energy_prime=energy_prime
            self.delta_energy=energy_prime-self.energy_old
            metropolis_hasting_ratio=np.exp(-self.beta*self.delta_energy)
            metropolis_hating_prob=np.minimum(1, metropolis_hasting_ratio)
            self.metropolis_hasting_prob=metropolis_hating_prob
            u = np.random.rand(self.batch_dimension)

            # Accept if u < alpha
            accept = (u < metropolis_hating_prob).astype(int)  # 1 = accepted, 0 = rejected
            self.number_accept=np.sum(accept)/len(accept)
            self.number_reject=1-self.number_accept
            mask = accept[:, None, None]
            self.K = np.where(mask, self.K_prime, self.K)  
            self.energy_old = self.batch_energy_vectorized(self.K)
            self.energy_history.append(self.energy_old)

    def run_metropolis_hasting_first_question(self, its=10000,tolerance=1.0):
         # when the energy is smaller (strictly) than 1.0 we stop, we have sampled our N^2 queen configuration
            #initialize a random initialization for the pillar matrix

        self.initialize_matrix_of_coordinates()
        self.E_init=self.batch_energy_vectorized(self.K)    # so we know what the energy is explicitly, not that this is a vector, one for each independent sample
        self.energy_history.append(self.E_init)             # this is the first element in the energy history
        self.accept_reject=0
        p_bar=tqdm(range(its))
        for _ in p_bar:
            self.propose_trial_moves() # we propose a new move
            self.compute_Delta_E_and_do_accept_reject() # we compute delta E and do the metropolis hasting accept reject scheme
            self.accept_reject=self.accept_reject+self.number_accept
            if _%1000==0:
                p_bar.set_description(f"Step {_}, val={self.energy_prime}")

        self.accept_reject=self.accept_reject/its
            
if __name__ == "__main__":
    mcM = MonteCarloMarkov(
        beta = 2,
        N = 3, 
        batch_dimension= 1
    )
    mcM.run_metropolis_hasting_first_question()
            


           
