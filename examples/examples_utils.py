from solver.river_endgame import River_Endgame
from solver.utils import count_nodes_in_tree
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--init_pot", default=250, type=float, help="Initial pot value for each player.")
parser.add_argument("--budget", default=1000, type=float, help="Max pot value for each player.")
parser.add_argument("--cfr_iterations", default=1000, type=int, help="Number of iterations of the solver.")

args = parser.parse_args([] if "__file__" not in globals() else None)


# Initialize the game
river = River_Endgame(args, args.seed)

# We can access the public cards by the following command
public_cards = river.public_cards
print(f'Public cards: {" ".join(public_cards)}')

# The sice of the tree is influenced by the ratio of budget and init_pot
public_tree_size = count_nodes_in_tree(root=river.root)
infostates_per_public_state = river.root.beliefs.shape[0]
print(f'The public tree has {public_tree_size} nodes')
print(f'There are {public_tree_size * infostates_per_public_state} private nodes per-player')
