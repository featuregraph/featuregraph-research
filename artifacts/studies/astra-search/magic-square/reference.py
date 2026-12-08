"""Exhaustive integer search. Run directly with Python 3.8 or later."""
from itertools import combinations
from math import isqrt

def distance_to_square(x):
    k = isqrt(x)
    return min(x-k*k, (k+1)**2-x)

def boards(maximum_root):
    for n in range(1, maximum_root+1):
        c = n*n
        # Opposite corners sum to 2c. Each pair has exactly one member below c.
        offsets = []
        for r in range(1,n):
            opposite = 2*c-r*r
            if isqrt(opposite)**2 == opposite:
                offsets.append(c-r*r)
        # Each orbit has exactly one orientation with the two smaller corners
        # across the top row and the smaller of these in the top left.
        for a,b in combinations(sorted(offsets),2):
            grid = (c-b, c+b+a, c-a,
                    c+b-a, c, c-b+a,
                    c+a, c-b-a, c+b)
            if min(grid)>0 and len(set(grid))==9:
                yield grid

if __name__ == '__main__':
    count = 0
    best_cost = None
    for board in boards(5000):
        count += 1
        cost = sum(distance_to_square(x) for x in board[1::2])
        if best_cost is None or cost < best_cost:
            best_cost = cost
            winners = [board]
        elif cost == best_cost:
            winners.append(board)
    print('Admissible symmetry classes:',count)
    print('Minimum penalty:',best_cost)
    print('Optimal boards in canonical orientation:',winners)
