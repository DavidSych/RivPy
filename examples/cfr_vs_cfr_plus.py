import matplotlib.pyplot as plt
import numpy as np
from solver.river_endgame import River_Endgame
from solver.cfr_solver import CFRSolver, CFRPlusSolver
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=250, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=1000, type=float, help="Max pot value for each player.")
parser.add_argument("--cfr_iterations", default=1000, type=int, help="Number of iterations of the solver.")

args = parser.parse_args([] if "__file__" not in globals() else None)

# Initialize the game
river = River_Endgame(args, args.seed)

# Initialize the solver
cfr_solver = CFRSolver(river, args.cfr_iterations)
cfr_plus_solver = CFRPlusSolver(river, args.cfr_iterations)

# Compute the value of the game using both CFR and CFR+
cfr_value = cfr_solver.game_value()
cfr_plus_value = cfr_plus_solver.game_value()
print(f'Value of the game using CFR: {np.round(cfr_value, 2)}')
print(f'Value of the game using CFR+: {np.round(cfr_plus_value, 2)}')

# We run both solver for the same number of iterations and compare the NashConv of the average strategy
cfr_nashconv = np.zeros(shape=(4, args.cfr_iterations // 10, ))
cfr_plus_nashconv = np.zeros(shape=(4, args.cfr_iterations // 10, ))
for seed in range(4):
    # Initialize the game with a different seed
    river = River_Endgame(args, args.seed + seed)
    cfr_solver = CFRSolver(river, args.cfr_iterations)
    cfr_plus_solver = CFRPlusSolver(river, args.cfr_iterations)

    for i in range(args.cfr_iterations):
        cfr_solver.evaluate_and_update_strategy()
        cfr_plus_solver.evaluate_and_update_strategy()

        if i % 10 == 0:
            cfr_nashconv[seed, i // 10] = cfr_solver.nash_conv()
            cfr_plus_nashconv[seed, i // 10] = cfr_plus_solver.nash_conv()


mean_cfr_nashconv = np.mean(cfr_nashconv, axis=0)
mean_cfr_plus_nashconv = np.mean(cfr_plus_nashconv, axis=0)
std_cfr_nashconv = np.std(cfr_nashconv, axis=0)
std_cfr_plus_nashconv = np.std(cfr_plus_nashconv, axis=0)

print(f'NashConv of the equilibrium strategy using CFR: {np.round(mean_cfr_nashconv[-1], 4)}')
print(f'NashConv of the equilibrium strategy using CFR+: {np.round(mean_cfr_plus_nashconv[-1], 4)}')

# Plot the NashConv of the average strategy as a function of the number of iterations
iterations = 10 * (np.arange(args.cfr_iterations // 10) + 1)
plt.fill_between(iterations, mean_cfr_nashconv - std_cfr_nashconv, mean_cfr_nashconv + std_cfr_nashconv, alpha=0.2, color='C1')
plt.fill_between(iterations, mean_cfr_plus_nashconv - std_cfr_plus_nashconv, mean_cfr_plus_nashconv + std_cfr_plus_nashconv, alpha=0.2, color='C2')
plt.plot(iterations, mean_cfr_nashconv, label='CFR', color='C1')
plt.plot(iterations, mean_cfr_plus_nashconv, label='CFR+', color='C2')
plt.xlabel('Iterations')
plt.ylabel('NashConv')
plt.yscale('log')
plt.legend()
plt.savefig('nashconv.pdf')
