from solver.tree import Node
from solver.initialization import sample_initial_beliefs, sample_river_cards
from solver.initialization import get_terminal_matrix_variants
from solver.utils import count_nodes_in_tree
import unittest


class TreeBuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = 5

    def test_one_pot_budget(self):
        '''
        If budget of each player is equal to the initial pot, then both are already all-in and the game is over.
        '''
        beliefs = sample_initial_beliefs(seed=self.seed)
        river_cards = sample_river_cards(seed=self.seed)
        terminal_dict, _ = get_terminal_matrix_variants(river_cards)
        root = Node(parent=None, pot=[100, 100], terminal_dict=terminal_dict, budget=100)
        root.beliefs = beliefs

        root.expand()

        count = count_nodes_in_tree(root)
        self.assertEqual(count, 1, f'There should be 3 nodes in the tree, found {count}.')

    def test_three_pot_budget(self):
        '''
        In this case, the tree should look like this:
        root
        [100,100] -(check)-> [100,100] -(check)-> [100,100]
                                       -(raise)-> [100,300] -(fold)-> [100,300]
                                                            -(call)-> [300,300]
                  -(raise)-> [300,100] -(fold)-> [300,100]
                                       -(call)-> [300,300]
        So there should be 9 nodes in total.
        '''
        beliefs = sample_initial_beliefs(seed=self.seed)
        river_cards = sample_river_cards(seed=self.seed)
        terminal_dict, _ = get_terminal_matrix_variants(river_cards)
        root = Node(parent=None, pot=[100, 100], terminal_dict=terminal_dict, budget=300)
        root.beliefs = beliefs

        root.expand()

        count = count_nodes_in_tree(root)
        self.assertEqual(count, 9, f'There should be 9 nodes in the tree, found {count}.')

    def test_five_pot_budget(self):
        '''
        In this case, the tree should look like this:
        root
        [100,100] -(check)-> [100,100] -(check)-> [100,100]
                                       -(raise)-> [100,300] -(fold)-> [100,300]
                                                            -(call)-> [300,300]
                                                            -(raise)> [500,300] -(fold)-> [500,300]
                                                                                -(call)-> [500,500]
                                       -(all-in)> [100,500] -(fold)-> [100,500]
                                                            -(call)-> [500,500]
                  -(raise)-> [300,100] -(fold)-> [300,100]
                                       -(call)-> [300,300]
                                       -(raise)> [300,500] -(fold)-> [300,500]
                                                           -(call)-> [500,500]
                  -(all-in)> [500,100] -(fold)-> [500,100]
                                       -(call)-> [500,500]
        So there should be 21 nodes in total.
        '''
        beliefs = sample_initial_beliefs(seed=self.seed)
        river_cards = sample_river_cards(seed=self.seed)
        terminal_dict, _ = get_terminal_matrix_variants(river_cards)
        root = Node(parent=None, pot=[100, 100], terminal_dict=terminal_dict, budget=500)
        root.beliefs = beliefs

        root.expand()

        count = count_nodes_in_tree(root)
        self.assertEqual(count, 21, f'There should be 21 nodes in the tree, found {count}.')

    def test_nine_pot_budget(self):
        '''
        In this case, the tree should look like this:
        root
        [100,100] -(check)-> [100,100] -(check)-> [100,100]
                                       -(raise)-> [100,300] -(fold)-> [100,300]
                                                            -(call)-> [300,300]
                                                            -(raise)> [900,300] -(fold)-> [900,300]
                                                                                -(call)-> [900,900]
                                       -(all-in)> [100,900] -(fold)-> [100,900]
                                                            -(call)-> [900,900]
                  -(raise)-> [300,100] -(fold)-> [300,100]
                                       -(call)-> [300,300]
                                       -(raise)> [300,900] -(fold)-> [300,900]
                                                           -(call)-> [900,900]
                  -(all-in)> [900,100] -(fold)-> [900,100]
                                       -(call)-> [900,900]
        So there should be 21 nodes in total.
        '''
        beliefs = sample_initial_beliefs(seed=self.seed)
        river_cards = sample_river_cards(seed=self.seed)
        terminal_dict, _ = get_terminal_matrix_variants(river_cards)
        root = Node(parent=None, pot=[100, 100], terminal_dict=terminal_dict, budget=900)
        root.beliefs = beliefs

        root.expand()

        count = count_nodes_in_tree(root)
        self.assertEqual(count, 21, f'There should be 21 nodes in the tree, found {count}.')

