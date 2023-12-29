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
    # Construct the deck of cards
    hands, hand_values = get_ordered_hand_combinations(river_cards=river_cards)

    # Compute the intersection matrix by finding the hands that intersect
    hands_0 = np.expand_dims(hands, axis=0)
    hands_1 = np.expand_dims(hands, axis=1)

    intersection_matrix_0 = np.any(hands_0 == hands_1[:, :, 0, None], axis=-1)
    intersection_matrix_1 = np.any(hands_0 == hands_1[:, :, 1, None], axis=-1)

    hand_intersection_matrix = (1 - (intersection_matrix_0 + intersection_matrix_1)).astype(DTYPE)

    # Compute the reward matrices by comparing the hand values
    hand_values_0 = np.expand_dims(hand_values, axis=0)
    hand_values_1 = np.expand_dims(hand_values, axis=1)
    winning_hands = (hand_values_0 > hand_values_1).astype(DTYPE)
    losing_hands = (hand_values_0 < hand_values_1).astype(DTYPE)
    tie_hands = (hand_values_0 == hand_values_1).astype(DTYPE)

    if parent_folded:
        return hand_intersection_matrix * (winning_hands + losing_hands + tie_hands), hands
    return hand_intersection_matrix * (winning_hands - losing_hands), hands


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
