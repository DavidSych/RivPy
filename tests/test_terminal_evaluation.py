from solver.tree import Node
from solver.initialization import get_hands_values, get_ordered_hand_combinations
from solver.initialization import sample_initial_beliefs, sample_river_cards
from solver.initialization import get_terminal_matrix_variants
from solver.utils import card_to_string
import numpy as np
import unittest


class TerminalEvaluationTests(unittest.TestCase):
    def test_cython_bridge(self):
        try:
            import pyximport
            pyximport.install(language_level=3, reload_support=False)  # this allows importing of .pyx files
            from bindings.glue import card_representation_cpp
        except:
            self.fail('Importing the c++ library failed. Try running\n'
                      'sudo apt install python-dev gcc`\n'
                      'sudo apt install python3-pip')

    def get_terminal_eval(self, seed, parent_folded=False):
        beliefs = sample_initial_beliefs(seed=seed)
        river_cards = sample_river_cards(seed=seed)
        terminal_dict, hands = get_terminal_matrix_variants(river_cards)
        root = Node(parent=None, pot=[100, 100], terminal_dict=terminal_dict)
        root.beliefs = beliefs

        if parent_folded:  # Hack to test different terminal evaluations
            root.parent_folded = lambda: True
        rewards = root.compute_terminal_rewards()

        return rewards, beliefs, hands

    def package_terminal_rewards(self, rewards, beliefs, hands):
        import pyximport
        pyximport.install(language_level=3, reload_support=False)  # this allows importing of .pyx files
        from bindings.glue import card_representation_cpp

        rewards_dict = {}
        for reward, belief, hand in zip(rewards, beliefs, hands):
            hand_string = [card_to_string(card_representation_cpp(rank=c % 13, suit=c // 13)) for c in hand]
            rewards_dict[' '.join(hand_string)] = reward

        return rewards_dict

    def naive_terminal_values(self, seed, parent_folded=False, pot_size=200):
        beliefs = sample_initial_beliefs(seed=seed)
        river_cards = sample_river_cards(seed=seed)
        hands, _ = get_ordered_hand_combinations(river_cards=river_cards)
        rewards = np.zeros(shape=(len(hands), 2))
        for i, my_hand in enumerate(hands):
            for j, opp_hand in enumerate(hands):
                # We cannot share the same cards
                if (my_hand[0] == opp_hand[0] or my_hand[0] == opp_hand[1]
                        or my_hand[1] == opp_hand[0] or my_hand[1] == opp_hand[1]):
                    continue

                if parent_folded:
                    rewards[i, 0] += beliefs[j, 1]
                    rewards[j, 1] -= beliefs[i, 0]
                else:
                    my_hand_value = get_hands_values(hands=[my_hand, ], river_cards=river_cards)[0]
                    opp_hand_value = get_hands_values(hands=[opp_hand, ], river_cards=river_cards)[0]
                    if my_hand_value < opp_hand_value:
                        rewards[i, 0] += beliefs[j, 1]  # I win in this case (lower value wins)
                        rewards[j, 1] -= beliefs[i, 0]  # and my opponent looses
                    elif my_hand_value > opp_hand_value:
                        rewards[i, 0] -= beliefs[j, 1]  # I loose in this case
                        rewards[j, 1] += beliefs[i, 0]  # and my opponent wins

        return (pot_size / 2) * rewards, beliefs, hands

    def test_terminal_evaluation(self):
        for parent_folded in [False, True]:
            for seed in range(5):
                # Use the matrix payoff
                rewards, beliefs, hands = self.get_terminal_eval(seed, parent_folded=parent_folded)
                matrix_reward_dict = self.package_terminal_rewards(rewards, beliefs, hands)

                # Validate with the naive approach
                rewards, beliefs, hands = self.naive_terminal_values(seed, parent_folded=parent_folded)
                naive_reward_dict = self.package_terminal_rewards(rewards, beliefs, hands)

                for hand in matrix_reward_dict.keys():
                    matrix_reward = matrix_reward_dict[hand]
                    naive_reward = naive_reward_dict[hand]
                    max_diff = np.max(np.abs(matrix_reward - naive_reward))
                    self.assertTrue(max_diff < 1e-3, f'Rewards not equal {matrix_reward} != {naive_reward}.')
