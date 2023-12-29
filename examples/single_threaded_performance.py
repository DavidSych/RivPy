from solver.river_endgame import River_Endgame
from solver.cfr_solver import CFRPlusSolver
import argparse
import time, os
import numpy as np
from multiprocessing import Pool

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=100, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=1_000, type=float, help="Max pot value for each player.")
parser.add_argument("--cfr_iterations", default=1000, type=int, help="Number of iterations of the solver.")

args = parser.parse_args([] if "__file__" not in globals() else None)


def _run_cfr_plus(s: int):
    river = River_Endgame(args, args.seed + s)
    solver = CFRPlusSolver(river, args.cfr_iterations)
    for _ in range(args.cfr_iterations):
        solver.evaluate_and_update_strategy()


# How many CPU cores are available?
cpu_count = os.cpu_count()

# Measure the time needed to run 1000 CFR+ iterations
start = time.time()
pool = Pool(processes=cpu_count)
map_args = [(i,) for i in range(cpu_count)]
q_values = pool.starmap(_run_cfr_plus, map_args)
end = time.time()

tot_time = np.round(end - start, 1)
time_per_iter_core = np.round((end - start) / (args.cfr_iterations * cpu_count), 5)
print(f'Number of available CPU cores: {cpu_count}')
print(f'Multithread time: {tot_time} seconds ({time_per_iter_core} per CFR+ iteration per core)')




