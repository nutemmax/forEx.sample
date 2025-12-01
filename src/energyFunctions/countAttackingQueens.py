from collections import defaultdict

def countAttackingQueensSlow(state):
    """
    Calculate the energy (number of attacking queen pairs) for a 3D N-queens configuration.
    It assumes that the state representation follows the heigh-matrix model.
    
    - Time complexity: O(N^2)
    - Space complexity: O(1)
    
    Args:
        board: 2D array of pillars, where the each value represents the position of the queen on that pillar
        
    Returns:
        int: Number of pairs of queens attacking each other
    """
    N = len(state)
    conflicts = 0

    queens = []
    for row in range(N):
        for col in range(N):
                queens.append((col,row,state[row][col]))
    
    # Check all pairs of queens
    for i in range(len(queens)):
        for j in range(i + 1, len(queens)):
            x1, y1, z1 = queens[i]
            x2, y2, z2 = queens[j]
            dx = abs(x1-x2)
            dy = abs(y1-y2)
            dz = abs(z1-z2)
            
            # Same z-axis
            if dx == 0 and dy == 0:
                conflicts += 1
                continue
            
            # Same x-axis (same row in y direction)
            if dy==0 and dz == 0:
                conflicts += 1
                continue
            
            # Same y-axis (same row in z direction)
            if dz == 0 and dx == 0:
                conflicts += 1
                continue
            
            # Face diagonals (2D diagonals on xy, xz, yz planes)
            # XY plane diagonal
            if dx == dy and dz == 0:
                conflicts += 1
                continue
            
            # XZ plane diagonal
            if dx == dz and dy == 0:
                conflicts += 1
                continue
            
            # YZ plane diagonal
            if dy == dz and dx == 0:
                conflicts += 1
                continue
            
            # Space diagonals (3D diagonals through the cube)
            # All three dimensions change by the same amount
            if dx == dy == dz:
                conflicts += 1
                continue
    
    return conflicts

class CounterAttackingQueensFast:
    """
    Stateful model to calculate the energy (number of attacking queen pairs) for a 3D N-queens configuration.
    It assumes that the state representation follows the heigh-matrix model.
    
    - Time complexity: O(N^2) for initialization, then O(1)
    - Space complexity: O(N^2)
    
    Args:
        board: 2D array of pillars, where the each value represents the position of the queen on that pillar
        
    """ 

    def __init__(self, state):
        from copy import deepcopy
        self.state = deepcopy(state)
        self.N = len(state)

        self.last_move = None # Makes it easier to revert move in case of rejection of a move
    
        # Dictionaries to count queens on each attacking line
        # Using defaultdict to automatically initialize counts to 0
        self.x_lines = defaultdict(int)  # Horizontal lines in x direction (same y, z)
        self.y_lines = defaultdict(int)  # Horizontal lines in y direction (same x, z)
        
        self.xy_diag = defaultdict(int)  # XY plane diagonals (z fixed)
        self.xz_diag = defaultdict(int)  # XZ plane diagonals (y fixed)
        self.yz_diag = defaultdict(int)  # YZ plane diagonals (x fixed)
        
        self.space_diag1 = defaultdict(int)  # 3D diagonal: x+y+z constant
        self.space_diag2 = defaultdict(int)  # 3D diagonal: x+y-z constant
        self.space_diag3 = defaultdict(int)  # 3D diagonal: x-y+z constant
        self.space_diag4 = defaultdict(int)  # 3D diagonal: x-y-z constant

        # Count queens on each line
        for row in range(self.N):
            for col in range(self.N):

                x = col
                y = row
                z = state[row][col]
                
                
                # Pillars
                self.x_lines[(y, z)] += 1  # Line parallel to x-axis
                self.y_lines[(x, z)] += 1  # Line parallel to y-axis
                
                # Face diagonals
                self.xy_diag[(x - y, z)] += 1      # XY plane diagonal (slope +1)
                self.xy_diag[(x + y, z, 'alt')] += 1  # XY plane diagonal (slope -1)
                
                self.xz_diag[(x - z, y)] += 1      # XZ plane diagonal (slope +1)
                self.xz_diag[(x + z, y, 'alt')] += 1  # XZ plane diagonal (slope -1)
                
                self.yz_diag[(y - z, x)] += 1      # YZ plane diagonal (slope +1)
                self.yz_diag[(y + z, x, 'alt')] += 1  # YZ plane diagonal (slope -1)
                
                # Space diagonals (all 4 types)
                # self.space_diag1[(x - y, x - z)] += 1      # (+1, +1, +1) direction
                # self.space_diag2[(x - y, x + z)] += 1      # (+1, +1, -1) direction
                # self.space_diag3[(x + y, x - z)] += 1      # (+1, -1, +1) direction
                # self.space_diag4[(x + y, x + z)] += 1      # (+1, -1, -1) direction

                # corrected
                self.space_diag1[(x - y, y - z)] += 1      # (+,+,+)
                self.space_diag2[(x - y, y + z)] += 1      # (+,+,-)
                self.space_diag3[(x + y, y - z)] += 1      # (+,-,+)
                self.space_diag4[(x + y, y + z)] += 1      # (+,-,-)

        self.all_lines = [
            self.x_lines,
            self.y_lines,
            self.xy_diag,
            self.xz_diag,
            self.yz_diag,
            self.space_diag1,
            self.space_diag2,
            self.space_diag3,
            self.space_diag4
        ]

        self.contacts = {}


        conflicts = 0
        for name, line_dict in enumerate(self.all_lines):
            for key, count in line_dict.items():
                if count > 1:
                    conflicts += count * (count - 1) // 2
                    self.contacts.update({(name, key): count})
    
        self.energy = conflicts


    
    def edit_height(self, pillar_cords, new_height):
        y, x = pillar_cords

        # Update state
        old_height = self.state[y][x]
        self.state[y][x] = new_height

        # Store last move
        self.last_move = ("edit", y,x,old_height)
        
        def decrement_counter(idx, argument):
            """Decrement counter and update energy when removing a queen from a line."""
            count_before = self.all_lines[idx][argument]
            self.all_lines[idx][argument] -= 1
            count_after = self.all_lines[idx][argument]

            # Update energy: removing one queen from k queens removes (k-1) conflicts
            if count_before > 1:
                self.energy -= (count_before - 1)
                
                if count_after > 1:
                    self.contacts[(idx, argument)] = count_after
                else:
                    self.contacts.pop((idx, argument))
        
        def increment_counter(idx, argument):
            """Increment counter and update energy when adding a queen to a line."""
            count_before = self.all_lines[idx][argument]
            self.all_lines[idx][argument] += 1
            count_after = self.all_lines[idx][argument]

            # Update energy: adding one queen to k queens adds k new conflicts
            if count_after > 1:
                self.energy += count_before
                self.contacts[(idx, argument)] = count_after

        elements_to_decrease = [
            (0, (y, old_height)),
            (1, (x, old_height)),
            (2, (x - y, old_height)),
            (2, (x + y, old_height, 'alt')),
            (3, (x - old_height, y)),
            (3, (x + old_height, y, 'alt') ),
            (4, (y - old_height, x) ),
            (4, (y + old_height, x, 'alt')),
            # (5, (x - y, x - old_height)),
            # (6, (x - y, x + old_height) ),
            # (7, (x + y, x - old_height)),
            # (8, (x + y, x + old_height)),
            (5, (x - y, y - old_height)),          # 3D (+,+,+)
            (6, (x - y, y + old_height)),          # 3D (+,+,-)
            (7, (x + y, y - old_height)),          # 3D (+,-,+)
            (8, (x + y, y + old_height)),          # 3D (+,-,-)
        ]
        for idx, argument in elements_to_decrease:
            decrement_counter(idx, argument)

        elements_to_increase = [
            (0, (y, new_height)),
            (1, (x, new_height)),
            (2, (x - y, new_height)),
            (2, (x + y, new_height, 'alt')),
            (3, (x - new_height, y)),
            (3, (x + new_height, y, 'alt') ),
            (4, (y - new_height, x) ),
            (4, (y + new_height, x, 'alt')),
            # (5, (x - y, x - new_height)),
            # (6, (x - y, x + new_height) ),
            # (7, (x + y, x - new_height)),
            # (8, (x + y, x + new_height)),

            (5, (x - y, y - new_height)),          # 3D (+,+,+)
            (6, (x - y, y + new_height)),          # 3D (+,+,-)
            (7, (x + y, y - new_height)),          # 3D (+,-,+)
            (8, (x + y, y + new_height)),          # 3D (+,-,-)
        ]
        for idx, element in elements_to_increase:
            increment_counter(idx, element)

        return
    
    def swap_heights(self, y1, x1, y2, x2):
        z1 = self.state[y1][x1]
        z2 = self.state[y2][x2]

        self.edit_height((y1,x1), z2)
        self.edit_height((y2,x2), z1)

        self.last_move = ("swap", y1, x1, y2, x2)

    def revert_last_move(self):
        last_move = self.last_move

        if self.last_move[0] == "edit":
            _, y, x, old_height = self.last_move
            self.edit_height((y,x),old_height)
            return
        if self.last_move[0] == "swap":
            _, y1, x1, y2, x2 = self.last_move
            self.swap_heights(y2, x2, y1, x1)

        self.last_move = last_move # It will get canceled when editing the state, so I restore it
        


    def compute_energy(self):
        return self.energy
