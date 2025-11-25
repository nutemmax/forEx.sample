import unittest
import random
from copy import deepcopy

from src.energyFunctions.countAttackingQueens import *


class TestAttackingQueensExtended(unittest.TestCase):

    def test_random_states_match(self):
        random.seed(0)
        for N in range(1, 6):
            for _ in range(30):
                # heights in [0, N-1]
                state = [[random.randrange(N) for _ in range(N)] for _ in range(N)]
                # copy for comparison since Counter makes a deepcopy
                state_copy = deepcopy(state)

                naive = countAttackingQueensSlow(state_copy)
                counter = CounterAttackingQueensFast(state)
                fast = counter.compute_energy()

                self.assertEqual(naive, fast, f"Mismatch for N={N} state={state}")

    def test_edits_and_swaps(self):
        state = [
            [0, 3, 2, 1],
            [2, 0, 1, 3],
            [1, 2, 3, 0],
            [3, 1, 0, 2]
        ]

        initial_energy = countAttackingQueensSlow(state)
        counter = CounterAttackingQueensFast(state)

        self.assertEqual(initial_energy, counter.compute_energy())

        # edit a height and verify
        state[0][0] = 1
        counter.edit_height((0, 0), 1)
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())

        # edit another height and verify
        state[1][2] = 0
        counter.edit_height((1, 2), 0)
        self.assertEqual(countAttackingQueensSlow(deepcopy(state)), counter.compute_energy())

        # swap and verify the energy returns to initial
        counter.swap_heights(0, 0, 1, 2)
        self.assertEqual(initial_energy, counter.compute_energy())

    def test_counter_independent_of_original_state(self):
        # Counter should deepcopy the state at init time
        N = 4
        state = [[i for i in range(N)] for _ in range(N)]
        counter = CounterAttackingQueensFast(state)
        energy_before = counter.compute_energy()

        # mutate original `state` directly
        state[0][0] = (state[0][0] + 1) % N

        # counter should remain unchanged until we call its methods
        self.assertEqual(energy_before, counter.compute_energy())

        # applying the same change via counter should update its energy to match naive
        counter.edit_height((0, 0), state[0][0])
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())


if __name__ == "__main__":
    unittest.main()
