from solver.river_endgame import River_Endgame
from solver.cfr_solver import CFRPlusSolver
import argparse
import time, os
import numpy as np

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=100, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=10_000, type=float, help="Max pot value for each player.")
parser.add_argument("--cfr_iterations", default=1000, type=int, help="Number of iterations of the solver.")

args = parser.parse_args([] if "__file__" not in globals() else None)

# Initialize the game
river = River_Endgame(args, args.seed)

# Initialize the solver
start = time.time()
solver = CFRPlusSolver(river, args.cfr_iterations)
end = time.time()
print(f'Initialization time: {np.round((end - start), 5)} seconds')

# Measure the time needed to run 1000 CFR+ iterations
start = time.time()
for _ in range(args.cfr_iterations):
    solver.evaluate_and_update_strategy()

end = time.time()

tot_time = np.round(end - start, 1)
time_per_iter = np.round((end - start) / args.cfr_iterations, 5)
print(f'Number of available CPU cores: {os.cpu_count()}')
print(f'Multithread time: {tot_time} seconds ({time_per_iter} per CFR+ iteration)')




