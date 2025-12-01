import unittest

from src.energyFunctions.countAttackingQueens import *

class TestSum(unittest.TestCase):

    def testNaiveCase(self):
        state = [
            [0]
        ]
        counter = CounterAttackingQueensFast(state)
        assert 0 == countAttackingQueensSlow(state) == counter.compute_energy()
    
    def testNaiveCase2(self):
        state = [
            [0,1],
            [1,0]
        ]
        counter = CounterAttackingQueensFast(state)

        expected_result = 6 
        assert expected_result == countAttackingQueensSlow(state) == counter.compute_energy()

    def testMethodEquivalenceStateTransposition(self):
        state = [
                [0,3,2,1],
                [2,0,1,3],
                [1,2,3,0],
                [3,1,0,2]
            ]
        initial_energy = countAttackingQueensSlow(state)
        counter = CounterAttackingQueensFast(state)


        assert countAttackingQueensSlow(state) == counter.compute_energy()

        state[0][0] = 1
        counter.edit_height((0,0), 1)

        assert countAttackingQueensSlow(state) == counter.compute_energy()

        state[1][2] = 0
        counter.edit_height((1,2), 0)

        assert countAttackingQueensSlow(state) == counter.compute_energy()

        counter.swap_heights(0,0,1,2)

        assert initial_energy == counter.compute_energy()

    def testAllSameHeight(self):
        """All queens at same height - maximum conflicts."""
        state = [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ]
        counter = CounterAttackingQueensFast(state)
        slow_result = countAttackingQueensSlow(state)
        self.assertEqual(slow_result, counter.compute_energy())
        # 9 queens, all at z=0: 28 conflicting -> 9 horizontally, 9 vertically, 5 on each diag slope
        self.assertEqual(28, counter.compute_energy())
        self.assertEqual(slow_result, counter.compute_energy())

    
    def testDiagonalConfiguration(self):
        """Diagonal-like configuration."""
        state = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1]
        ]
        counter = CounterAttackingQueensFast(state)
        slow_result = countAttackingQueensSlow(state)
        self.assertEqual(slow_result, counter.compute_energy())
    
    def testSingleEdit(self):
        """Test single height edit."""
        state = [
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0]
        ]
        counter = CounterAttackingQueensFast(state)
        initial_energy = counter.compute_energy()
        
        # Change one queen's height
        state[0][0] = 2
        counter.edit_height((0, 0), 2)
        
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
    
    def testMultipleEdits(self):
        """Test multiple sequential edits."""
        state = [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2]
        ]
        counter = CounterAttackingQueensFast(state)
        
        # Perform multiple edits
        edits = [
            ((0, 0), 3),
            ((1, 1), 0),
            ((2, 2), 1),
            ((3, 3), 2)
        ]
        
        for (y, x), new_height in edits:
            state[y][x] = new_height
            counter.edit_height((y, x), new_height)
            self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy(),
                           f"Mismatch after editing ({y},{x}) to height {new_height}")
    
    def testSwapIdentity(self):
        """Swapping a position with itself should not change energy."""
        state = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1]
        ]
        counter = CounterAttackingQueensFast(state)
        initial_energy = counter.compute_energy()
        
        counter.swap_heights(1, 1, 1, 1)
        self.assertEqual(initial_energy, counter.compute_energy())
    
    def testSwapAdjacent(self):
        """Test swapping adjacent positions."""
        state = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1]
        ]
        counter = CounterAttackingQueensFast(state)
        
        # Swap adjacent positions
        state[0][0], state[0][1] = state[0][1], state[0][0]
        counter.swap_heights(0, 0, 0, 1)
        
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
    
    def testSwapDistant(self):
        """Test swapping distant positions."""
        state = [
            [0, 1, 2, 3],
            [1, 2, 3, 0],
            [2, 3, 0, 1],
            [3, 0, 1, 2]
        ]
        counter = CounterAttackingQueensFast(state)
        
        # Swap corners
        state[0][0], state[3][3] = state[3][3], state[0][0]
        counter.swap_heights(0, 0, 3, 3)
        
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
    
    def testMultipleSwaps(self):
        """Test multiple sequential swaps."""
        state = [
            [0, 1, 2],
            [2, 0, 1],
            [1, 2, 0]
        ]
        counter = CounterAttackingQueensFast(state)
        
        swaps = [
            ((0, 0), (1, 1)),
            ((0, 1), (2, 2)),
            ((1, 0), (2, 1))
        ]
        
        for (y1, x1), (y2, x2) in swaps:
            state[y1][x1], state[y2][x2] = state[y2][x2], state[y1][x1]
            counter.swap_heights(y1, x1, y2, x2)
            self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy(),
                           f"Mismatch after swapping ({y1},{x1}) with ({y2},{x2})")
    
    def testEditToSameHeight(self):
        """Test editing a queen to its current height (no-op)."""
        state = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1]
        ]
        counter = CounterAttackingQueensFast(state)
        initial_energy = counter.compute_energy()
        
        counter.edit_height((1, 1), state[1][1])
        self.assertEqual(initial_energy, counter.compute_energy())
    
    def testLargeBoard(self):
        """Test with a larger board."""
        N = 5
        state = [[i for i in range(N)] for _ in range(N)]
        counter = CounterAttackingQueensFast(state)
        
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
        
        # Make some edits
        for i in range(N):
            state[i][i] = (state[i][i] + 1) % N
            counter.edit_height((i, i), state[i][i])
            self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
    
    def testRandomSequence(self):
        """Test a random sequence of operations."""
        import random
        random.seed(42)
        
        N = 4
        state = [[random.randint(0, N-1) for _ in range(N)] for _ in range(N)]
        counter = CounterAttackingQueensFast(state)
        
        self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy())
        
        # Perform random operations
        for _ in range(20):
            op = random.choice(['edit', 'swap'])
            if op == 'edit':
                y, x = random.randint(0, N-1), random.randint(0, N-1)
                new_h = random.randint(0, N-1)
                state[y][x] = new_h
                counter.edit_height((y, x), new_h)
            else:
                y1, x1 = random.randint(0, N-1), random.randint(0, N-1)
                y2, x2 = random.randint(0, N-1), random.randint(0, N-1)
                state[y1][x1], state[y2][x2] = state[y2][x2], state[y1][x1]
                counter.swap_heights(y1, x1, y2, x2)
            
            self.assertEqual(countAttackingQueensSlow(state), counter.compute_energy(),
                           f"Mismatch after operation {op}")



if __name__ == "__main__":
    unittest.main()

