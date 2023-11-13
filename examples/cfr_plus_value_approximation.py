from solver.river_endgame import River_Endgame
from solver.cfr_solver import CFRPlusSolver
import argparse
import numpy as np
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=250, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=1000, type=float, help="Max pot value for each player.")

args = parser.parse_args([] if "__file__" not in globals() else None)

# Initialize the game
river = River_Endgame(args, args.seed)

# Compute the value of the game with 100, 200, ..., 1000 iterations of CFR+
values = []
cfr_iters = 100 * np.arange(1, 11)
for cfr_iter in cfr_iters:
    # Initialize the solver using `cfr_iter` iterations of CFR+
    solver = CFRPlusSolver(river, cfr_iter)

    # Compute the value of the game with `cfr_iter` iterations of CFR+
    value = solver.game_value()
    values.append(value)

# Plot the value of the game as a function of the number of CFR+ iterations
plt.plot(cfr_iters, values)
plt.xlabel('CFR+ Iterations')
plt.ylabel('Game Value')
plt.yscale('log')
plt.savefig('value.png')
