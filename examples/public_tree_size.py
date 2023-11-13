from examples_utils import count_nodes_in_tree
from solver.river_endgame import River_Endgame
import numpy as np
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=250, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=1000, type=float, help="Max pot value for each player.")
parser.add_argument("--cfr_iterations", default=1000, type=int, help="Number of iterations of the solver.")

args = parser.parse_args([] if "__file__" not in globals() else None)


game = River_Endgame(args=args, seed=args.seed)

public_node_count = count_nodes_in_tree(game.root)

print(f'For budget {np.round(args.budget / args.init_pot, 1)}-times larger than the initial bid,')
print(f'there are {public_node_count} nodes in the public tree.')
print(f'This corresponds to {public_node_count * game.root.deck_choose_two} private nodes.')
