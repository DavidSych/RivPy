import pyximport
pyximport.install(language_level=3, reload_support=False)  # this allows importing of .pyx files
from bindings.glue import eval_7hand_cpp, card_representation_cpp
import numpy as np
from solver.tree import DTYPE


def get_hand_combinations(river_cards):
    remaining_cards = [c for c in range(52) if c not in river_cards]
    unique_pairs = []
    for i, c1 in enumerate(remaining_cards):
        for c2 in remaining_cards[i + 1:]:
            unique_pairs.append([c1, c2])
    return np.array(unique_pairs)


def get_hands_values(hands, river_cards):
    c1, c2, c3, c4, c5 = [card_representation_cpp(rank=c % 13, suit=c // 13) for c in river_cards]
    values = np.empty(shape=(len(hands),))
    for i, combination in enumerate(hands):
        c6, c7 = [card_representation_cpp(rank=c % 13, suit=c // 13) for c in combination]
        values[i] = eval_7hand_cpp(c1, c2, c3, c4, c5, c6, c7)

    return values


def get_ordered_hand_combinations(river_cards):
    hands = get_hand_combinations(river_cards=river_cards)
    hand_values = get_hands_values(hands=hands, river_cards=river_cards)
    return hands[np.argsort(hand_values)], hand_values[np.argsort(hand_values)]


def compute_terminal_reward_matrix(river_cards, parent_folded=False):
    deck_choose_two = 47 * 46 // 2

    # Construct the deck of cards
    hands, hand_values = get_ordered_hand_combinations(river_cards=river_cards)

    # Construct the terminal payoff matrix
    terminal_matrix = np.zeros(shape=(deck_choose_two, deck_choose_two), dtype=DTYPE)
    for i in range(deck_choose_two):
        for j in range(i + 1, deck_choose_two):
            # If the hands intersect, the opponent cannot have this hand
            my_hand = hands[i]
            opp_hand = hands[j]
            if (my_hand[0] == opp_hand[0] or my_hand[0] == opp_hand[1]
                    or my_hand[1] == opp_hand[0] or my_hand[1] == opp_hand[1]):
                continue

            # Otherwise, evaluate the hand strength
            my_hand_value = hand_values[i]
            opp_hand_value = hand_values[j]
            if my_hand_value < opp_hand_value:  # I win in this case (lower value wins)
                terminal_matrix[i, j] = 1
                terminal_matrix[j, i] = -1
            elif my_hand_value > opp_hand_value:
                terminal_matrix[i, j] = -1
                terminal_matrix[j, i] = 1
            elif parent_folded:  # If the parent folded, I win even if we have the same hand values
                terminal_matrix[i, j] = 1
                terminal_matrix[j, i] = 1

    if parent_folded:
        return np.abs(terminal_matrix), hands
    return terminal_matrix, hands


def get_terminal_matrix_variants(river_cards):
    terminal_matrix, hands = compute_terminal_reward_matrix(river_cards)
    win_terminal_matrix, _ = compute_terminal_reward_matrix(river_cards, parent_folded=True)
    terminal_dict = {'showdown': terminal_matrix,
                     'fold': win_terminal_matrix}
    return terminal_dict, hands


def sample_initial_beliefs(seed):
    if seed is None:
        root_beliefs = np.ones(shape=(47 * 46 // 2, 2), dtype=DTYPE) / (47 * 46 // 2)
    else:
        def split_prob(ids, prob, player):
            """Choose i in the middle of ids and split prob between :i and i: randomly.
            See DeepStack (https://arxiv.org/abs/1701.01724) for more details."""
            middle = len(ids) // 2
            p_left = generator.uniform(low=0, high=prob)
            p_right = prob - p_left

            ids_left = ids[:middle]
            if len(ids_left) > 1:
                split_prob(ids_left, p_left, player)
            else:
                root_beliefs[ids_left, player] = p_left

            ids_right = ids[middle:]
            if len(ids_right) > 1:
                split_prob(ids_right, p_right, player)
            else:
                root_beliefs[ids_right, player] = p_right

        generator = np.random.default_rng(seed)
        root_beliefs = np.zeros(shape=(47 * 46 // 2, 2), dtype=DTYPE)
        for p in range(2):
            split_prob(ids=np.arange(47 * 46 // 2), prob=1, player=p)
        root_beliefs /= np.sum(root_beliefs, axis=0)

    return root_beliefs


def sample_river_cards(seed):
    generator = np.random.default_rng(seed)
    river_cards = generator.choice(52, size=5, replace=False)
    return river_cards
