from solver.utils import intersection_mask
from solver.initialization import sample_river_cards, get_hand_combinations, sample_initial_beliefs
import numpy as np
from solver.river_endgame import River_Endgame
import unittest


class ObservationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = 5
    def test_intersection_mask(self):
        river_cards = sample_river_cards(seed=self.seed)
        hands = get_hand_combinations(river_cards)

        for my_hand in hands:
            c1, c2 = my_hand
            mask = np.zeros(shape=len(hands), dtype=bool)
            for i, opp_hand in enumerate(hands):
                if c1 in opp_hand or c2 in opp_hand:
                    mask[i] = True

            self.assertTrue(np.all(intersection_mask(my_hand, hands) == mask),
                            'Intersection mask does not match the naive one.')

    def test_private_public_overlap(self):
        """Test if all private cards considered have no overlap with public cards."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--init_pot", default=250, type=float, help="Initial pot value for each player.")
        parser.add_argument("--budget", default=1000, type=float, help="Max pot value for each player.")
        parser.add_argument("--cfr_iterations", default=10, type=int, help="Number of CFR+ iterations to compute the VF with.")
        args = parser.parse_args([] if "__file__" not in globals() else None)

        game = River_Endgame(args=args, seed=self.seed)
        observations = game.infostate_observations()

        private_cards = observations[:, :52]  # 2-hot encoding of private cards
        public_cards = observations[:, 52:104]  # 5-hot encoding of public cards

        self.assertTrue(np.max(private_cards) == 1, f'Private card encoding has max value {np.max(private_cards)}')
        self.assertTrue(np.min(private_cards) == 0, f'Private card encoding has min value {np.min(private_cards)}')

        self.assertTrue(np.max(public_cards) == 1, f'Public card encoding has max value {np.max(public_cards)}')
        self.assertTrue(np.min(public_cards) == 0, f'Public card encoding has min value {np.min(public_cards)}')

        overlap_encoding = private_cards + public_cards

        self.assertTrue(np.max(overlap_encoding) == 1, f'Overlap encoding has max value {np.max(overlap_encoding)}')
        self.assertTrue(np.min(overlap_encoding) == 0, f'Overlap encoding has min value {np.min(overlap_encoding)}')

    def test_belief_generator(self):
        beliefs = sample_initial_beliefs(seed=self.seed)

        self.assertTrue(np.all(beliefs >= 0), f'Beliefs have negative values: {beliefs}')
        self.assertTrue(np.all(np.abs(np.sum(beliefs, axis=0) - 1) < 1e-4), f'Beliefs do not sum to 1: {beliefs.sum(axis=0)}')
        self.assertFalse(np.all(beliefs[:, 0] == beliefs[:, 1]), f'Beliefs are identical for both players: {beliefs}')

