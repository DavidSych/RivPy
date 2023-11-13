import numpy as np
from solver.tree import Node, DTYPE
from solver.initialization import sample_initial_beliefs, sample_river_cards
from solver.initialization import get_terminal_matrix_variants
from solver.utils import intersection_mask, private_hand_ids, card_to_string


class River_Endgame:
    def __init__(self, args, seed: int):
        self.args = args
        self.seed = seed
        self.init_pot = args.init_pot
        self.budget = args.budget

        self.root_beliefs = sample_initial_beliefs(seed=seed)
        self.river_cards = sample_river_cards(seed=seed)

        # Precompute terminal payoff matrix
        terminal_dict, hands = get_terminal_matrix_variants(self.river_cards)
        self.terminal_dict, self.hands = terminal_dict, hands
        self.root = Node(parent=None, pot=[args.init_pot, args.init_pot],
                         terminal_dict=terminal_dict, budget=args.budget)
        self.root.beliefs = self.root_beliefs

        # Build the public tree
        self.root.expand()

    def infostate_observations(self):
        '''
        Observations are formed from 3 parts:
            - private cards (2-hot encoding)
            - public cards (5-hot encoding)
            - beliefs (52 choose 2 numbers which sum to 1 and public and private cards are masked out)
        :return: concatenation of the three parts
        '''
        private_cards = np.zeros((self.root.deck_choose_two, 52), dtype=DTYPE)
        for i, hand in enumerate(self.hands):
            private_cards[i, hand] = 1

        public_cards = np.zeros((self.root.deck_choose_two, 52), dtype=DTYPE)
        public_cards[:, self.river_cards] = 1

        # Beliefs of the opponent, masked by the public cards
        masked_beliefs = np.zeros(shape=(self.root.deck_choose_two, 52 * 51 // 2), dtype=DTYPE)
        deck_ids = private_hand_ids(self.river_cards)  # Indices of the private hands in all possible hands
        for i, hand in enumerate(self.hands):
            mask = intersection_mask(hand, self.hands)  # True for hands that intersect with `hand`
            # Beliefs over all hands the opponent could have, given the public cards and `hand`
            masked_belief = self.root.beliefs[:, 1 - self.root.active_player] * (1 - mask)
            masked_belief /= np.sum(masked_belief, keepdims=True)  # Normalize
            masked_beliefs[i, deck_ids] = masked_belief

        return np.concatenate((private_cards, public_cards, masked_beliefs), axis=1)

    def infostates_action_mask(self):
        '''
        Mask for legal actions in the root infostates. All elements are identical along 0th axis, since
        different private cards share available actions.
        :return: mask for legal actions in the root of the game
        '''
        return self.root.action_mask

    def set_root_strategy(self, strategy: np.array):
        masked_strategy = strategy * self.root.action_mask
        assert np.allclose(np.sum(masked_strategy, axis=1), 1, atol=1e-5), f'Strategy does not sum to 1'
        assert np.all(masked_strategy >= 0), f'Strategy has negative values'

        self.root.strategy = strategy
        self.root.fixed_strategy = True

    def release_root_strategy(self):
        self.root.fixed_strategy = False

    def empty_copy(self):
        copy = River_Endgame(self.args, self.seed)
        copy.root.fixed_strategy = self.root.fixed_strategy
        if self.root.fixed_strategy:
            copy.root.strategy = self.root.strategy
        return copy

    @property
    def public_cards(self):
        return [card_to_string(c) for c in self.river_cards]