from solver.river_endgame import River_Endgame
from solver.cfr_solver import CFRPlusSolver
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
solver = CFRPlusSolver(river, args.cfr_iterations)

# The solver keeps a copy of `river` internally, so we can delete the original
del river

# Compute the value of the game
value = solver.game_value()
print(f'Value of the game: {value}')

# The average strategy is initialized to zeros, so we need to run a single iteration of CFR+ to get the average strategy
solver.evaluate_and_update_strategy()

# We can not compute NashConv of the average strategy
nash_conv = solver.nash_conv()
print(f'NashConv of the initial average strategy: {nash_conv}')

# To approximate the equilibrium, we can run CFR+ for the preset number of iterations
for _ in range(solver.cfr_iterations):
    solver.evaluate_and_update_strategy()

# We can now compute the NashConv of the equilibrium strategy
nash_conv = solver.nash_conv()
print(f'NashConv of the equilibrium strategy: {nash_conv}')
