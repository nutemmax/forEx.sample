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

    def testNaiveEnergy(self):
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


if __name__ == "__main__":
    unittest.main()

