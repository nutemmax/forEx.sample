import numpy as np

class PillarState:
    """
    Pillar model state space for the 3D N^2-queens problem.
    
    Representation:
        K[i, j] = height of queen above pillar (i, j), in {0, ..., N-1}.
    
    Provided moves (minimal complete set):
        1. Height update at one pillar
        2. Swap two pillars
        3. Shift one row by an offset
        4. Shift one column by an offset
        5. Swap two rows
        6. Swap two columns
    """

    def __init__(self, N: int, K: np.ndarray | None = None, rng=None):
        self.N = int(N)
        self.rng = rng if rng is not None else np.random.default_rng()

        if K is None:
            self.K = self.rng.integers(0, self.N, size=(self.N, self.N), dtype=int)
        else:
            K = np.asarray(K, dtype=int)
            if K.shape != (self.N, self.N):
                raise ValueError(f"K must have shape {(self.N, self.N)}, got {K.shape}")
            if np.any((K < 0) | (K >= self.N)):
                raise ValueError("K entries must be in {0,...,N-1}")
            self.K = K.copy()

    def copy(self):
        return PillarState(self.N, self.K, self.rng)

    # height update move
    def propose_height_update(self):
        """
        Propose: K[i,j] -> (K[i,j] + s) mod N, with s in {1,...,N-1}.
        returns: ("height_update", i, j, old_h, new_h)
        """
        i = self.rng.integers(0, self.N)
        j = self.rng.integers(0, self.N)
        old_h = int(self.K[i, j])

        # choose a shift s != 0
        s = int(self.rng.integers(1, self.N))
        new_h = (old_h + s) % self.N

        return ("height_update", i, j, old_h, new_h)

    def apply_height_update(self, i, j, new_h):
        self.K[i, j] = new_h

    # swap heights
    def propose_swap(self):
        """
        Propose swapping heights at two distinct pillars.
        returns: ("swap", i1, j1, i2, j2, h1, h2)
        """
        i1 = self.rng.integers(0, self.N)
        j1 = self.rng.integers(0, self.N)

        i2 = self.rng.integers(0, self.N)
        j2 = self.rng.integers(0, self.N)
        while i2 == i1 and j2 == j1:
            i2 = self.rng.integers(0, self.N)
            j2 = self.rng.integers(0, self.N)

        h1 = int(self.K[i1, j1])
        h2 = int(self.K[i2, j2])

        return ("swap", i1, j1, i2, j2, h1, h2)

    def apply_swap(self, i1, j1, i2, j2):
        self.K[i1, j1], self.K[i2, j2] = self.K[i2, j2], self.K[i1, j1]

    # row shift move
    def propose_row_shift(self):
        """
        Propose: K[i, j] -> (K[i, j] + s) mod N for all j.
        returns: ("row_shift", i, s)
        """
        i = self.rng.integers(0, self.N)
        s = self.rng.integers(1, self.N)
        return ("row_shift", i, s)

    def apply_row_shift(self, i, s):
        self.K[i, :] = (self.K[i, :] + s) % self.N

    # column shift move
    def propose_col_shift(self):
        """
        Propose: K[i, j] -> (K[i, j] + s) mod N for all i.
        returns: ("col_shift", j, s)
        """
        j = self.rng.integers(0, self.N)
        s = self.rng.integers(1, self.N)
        return ("col_shift", j, s)

    def apply_col_shift(self, j, s):
        self.K[:, j] = (self.K[:, j] + s) % self.N

    # row swap
    def propose_row_swap(self):
        """
        Propose swapping two distinct rows.
        returns: ("row_swap", i1, i2)
        """
        i1 = self.rng.integers(0, self.N)
        i2 = self.rng.integers(0, self.N)
        while i2 == i1:
            i2 = self.rng.integers(0, self.N)
        return ("row_swap", i1, i2)

    def apply_row_swap(self, i1, i2):
        tmp = self.K[i1, :].copy()
        self.K[i1, :] = self.K[i2, :]
        self.K[i2, :] = tmp

    # column swap
    def propose_col_swap(self):
        """
        Propose swapping two distinct columns.
        returns: ("col_swap", j1, j2)
        """
        j1 = self.rng.integers(0, self.N)
        j2 = self.rng.integers(0, self.N)
        while j2 == j1:
            j2 = self.rng.integers(0, self.N)
        return ("col_swap", j1, j2)

    def apply_col_swap(self, j1, j2):
        tmp = self.K[:, j1].copy()
        self.K[:, j1] = self.K[:, j2]
        self.K[:, j2] = tmp
