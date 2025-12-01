import unittest
import random
from copy import deepcopy

from src.energy_correct import (
    countAttackingQueensSlow,
    CounterAttackingQueensFast
)


class TestCounterAttackingQueensFast(unittest.TestCase):

    # Initialization tests
    def test_single_cell(self):
        state = [[0]]
        counter = CounterAttackingQueensFast(state)
        self.assertEqual(0, counter.compute_energy())
        self.assertEqual(
            countAttackingQueensSlow(state),
            counter.compute_energy()
        )

    def test_small_known_case(self):
        state = [
            [0, 1],
            [1, 0]
        ]
        expected = countAttackingQueensSlow(state)
        counter = CounterAttackingQueensFast(state)
        self.assertEqual(expected, counter.compute_energy())

    def test_deepcopy_on_init(self):
        state = [
            [0, 1],
            [2, 3]
        ]
        counter = CounterAttackingQueensFast(state)
        before = counter.compute_energy()

        # mutate original state
        state[0][0] = 99
        # counter must remain unchanged
        self.assertEqual(before, counter.compute_energy())


    # Edit-height tests
    def test_edit_height_single(self):
        state = [
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0]
        ]
        counter = CounterAttackingQueensFast(state)

        state[0][0] = 2
        counter.edit_height((0, 0), 2)

        self.assertEqual(
            countAttackingQueensSlow(state),
            counter.compute_energy()
        )

    def test_edit_height_noop(self):
        state = [
            [0, 1],
            [1, 0]
        ]
        counter = CounterAttackingQueensFast(state)
        E0 = counter.compute_energy()

        # edit to same height
        counter.edit_height((0, 0), state[0][0])
        self.assertEqual(E0, counter.compute_energy())


    def test_multiple_edits(self):
        state = [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2]
        ]
        counter = CounterAttackingQueensFast(state)

        edits = [
            ((0, 0), 3),
            ((1, 1), 0),
            ((2, 2), 1),
            ((3, 3), 2)
        ]

        for (y, x), h in edits:
            state[y][x] = h
            counter.edit_height((y, x), h)
            self.assertEqual(
                countAttackingQueensSlow(state),
                counter.compute_energy()
            )


    # Swap tests
    def test_swap_identity(self):
        state = [
            [0, 1],
            [1, 0]
        ]
        counter = CounterAttackingQueensFast(state)
        E0 = counter.compute_energy()

        counter.swap_heights(0, 0, 0, 0)
        self.assertEqual(E0, counter.compute_energy())

    def test_swap_two_cells(self):
        state = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1]
        ]
        counter = CounterAttackingQueensFast(state)

        # swap (0,0) with (2,2)
        state[0][0], state[2][2] = state[2][2], state[0][0]
        counter.swap_heights(0, 0, 2, 2)

        self.assertEqual(
            countAttackingQueensSlow(state),
            counter.compute_energy()
        )

    def test_multiple_swaps(self):
        state = [
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0]
        ]
        counter = CounterAttackingQueensFast(state)

        swaps = [
            ((0, 0), (1, 1)),
            ((0, 2), (2, 1)),
            ((1, 0), (2, 2))
        ]

        for (y1, x1), (y2, x2) in swaps:
            state[y1][x1], state[y2][x2] = state[y2][x2], state[y1][x1]
            counter.swap_heights(y1, x1, y2, x2)
            self.assertEqual(
                countAttackingQueensSlow(state),
                counter.compute_energy()
            )


    # Randomized stress tests
    def test_random_states_match(self):
        random.seed(0)
        for N in range(1, 6):
            for _ in range(30):
                state = [[random.randrange(N) for _ in range(N)] for _ in range(N)]
                state_copy = deepcopy(state)

                slow = countAttackingQueensSlow(state_copy)
                fast = CounterAttackingQueensFast(state).compute_energy()

                self.assertEqual(slow, fast)

    def test_random_edit_and_swap_sequence(self):
        random.seed(42)
        N = 5
        state = [[random.randrange(N) for _ in range(N)] for _ in range(N)]
        counter = CounterAttackingQueensFast(state)

        for _ in range(40):
            op = random.choice(["edit", "swap"])
            if op == "edit":
                y, x = random.randrange(N), random.randrange(N)
                h = random.randrange(N)
                state[y][x] = h
                counter.edit_height((y, x), h)
            else:
                y1, x1 = random.randrange(N), random.randrange(N)
                y2, x2 = random.randrange(N), random.randrange(N)
                state[y1][x1], state[y2][x2] = state[y2][x2], state[y1][x1]
                counter.swap_heights(y1, x1, y2, x2)

            self.assertEqual(
                countAttackingQueensSlow(state),
                counter.compute_energy()
            )


    def test_xy_face_diagonal(self):
        # Two queens differ in x and y but same z → XY diagonal
        state = [
            [0, 1],
            [1, 0]
        ]
        slow = countAttackingQueensSlow(state)
        fast = CounterAttackingQueensFast(state).compute_energy()
        assert slow == fast


    def test_xz_face_diagonal(self):
        # XZ diagonal (x-z equal difference), y = constant
        state = [
            [0, 2],
            [1, 3]
        ]
        slow = countAttackingQueensSlow(state)
        fast = CounterAttackingQueensFast(state).compute_energy()
        assert slow == fast


    def test_yz_face_diagonal(self):
        # YZ diagonal (y-z equal difference), x = constant
        state = [
            [0, 1],
            [2, 3]
        ]
        slow = countAttackingQueensSlow(state)
        fast = CounterAttackingQueensFast(state).compute_energy()
        assert slow == fast

    def test_space_diagonal_basic(self):
        # dx = dy = dz = 1 → exactly one 3D diagonal conflict
        state = [
            [0, 1],
            [1, 2]
        ]
        slow = countAttackingQueensSlow(state)
        fast = CounterAttackingQueensFast(state).compute_energy()
        assert slow == fast

    def test_fastcounter_edits_and_swaps(self):

        state = [
            [0, 3, 2, 1],
            [2, 0, 1, 3],
            [1, 2, 3, 0],
            [3, 1, 0, 2]
        ]

        initial_energy = countAttackingQueensSlow(deepcopy(state))

        # fast counter must match
        counter = CounterAttackingQueensFast(state)
        self.assertEqual(initial_energy, counter.compute_energy())
        
        # edit1
        state[0][0] = 1
        counter.edit_height((0, 0), 1)

        self.assertEqual(
            countAttackingQueensSlow(deepcopy(state)),
            counter.compute_energy(),
            "Fast counter mismatch after first edit."
        )
        # edit2
        state[1][2] = 0
        counter.edit_height((1, 2), 0)

        self.assertEqual(
            countAttackingQueensSlow(deepcopy(state)),
            counter.compute_energy(),
            "Fast counter mismatch after second edit."
        )

        # swap
        y1, x1, y2, x2 = 0, 0, 1, 2
        state[y1][x1], state[y2][x2] = state[y2][x2], state[y1][x1]
        counter.swap_heights(y1, x1, y2, x2)
        self.assertEqual(
            countAttackingQueensSlow(deepcopy(state)),
            counter.compute_energy(),
            "Fast counter mismatch after swap."
        )





if __name__ == "__main__":
    unittest.main()
