import numpy as np
import pyximport
pyximport.install(language_level=3, reload_support=False)  # this allows importing of .pyx files
from bindings.glue import card_representation_cpp


def count_nodes_in_tree(root):
    def _recursion(node):
        if node.is_terminal():
            return 1
        else:
            return 1 + sum(_recursion(child) for child in node.children.values())

    return _recursion(root)


def card_to_string(card_representation):
    bit_repr = str(format(card_representation, 'b'))
    bit_repr = '0' * (32 - len(bit_repr)) + bit_repr
    suit_bits = bit_repr[16:20]
    rank_bits = bit_repr[3:16]
    if suit_bits[0] == '1':
        suit = 'c'
    elif suit_bits[1] == '1':
        suit = 'd'
    elif suit_bits[2] == '1':
        suit = 'h'
    elif suit_bits[3] == '1':
        suit = 's'
    else:
        raise ValueError(f'Invalid bit representation {bit_repr}')

    for i in range(13):
        assert sum([int(b) for b in rank_bits]) == 1, ValueError(f'Invalid bit representation {bit_repr}')
        if rank_bits[i] == '1':
            if i == 0:
                return 'a'+suit
            elif i == 1:
                return 'k'+suit
            elif i == 2:
                return 'q'+suit
            elif i == 3:
                return 'j'+suit
            else:
                return f'{14 - i}'+suit


def string_to_card(card_string):
    rank = card_string[0]
    suit = card_string[1]
    if rank == 'a':
        rank = 0
    elif rank == 'k':
        rank = 1
    elif rank == 'q':
        rank = 2
    elif rank == 'j':
        rank = 3
    else:
        assert 2 <= 14 - int(rank) <= 10, ValueError(f'Invalid card rank {rank}.')
        rank = 14 - int(rank)
    if suit == 'c':
        suit = 0
    elif suit == 'd':
        suit = 1
    elif suit == 'h':
        suit = 2
    elif suit == 's':
        suit = 3
    else:
        raise ValueError(f'Invalid suit {suit}.')
    return card_representation_cpp(rank=rank, suit=suit)


def intersection_mask(my_hand, all_hands):
    mask = np.zeros(len(all_hands), dtype=bool)

    c1, c2 = my_hand

    mask[np.where(all_hands[:, 0] == c1)] = True
    mask[np.where(all_hands[:, 0] == c2)] = True
    mask[np.where(all_hands[:, 1] == c1)] = True
    mask[np.where(all_hands[:, 1] == c2)] = True

    return mask


def private_hand_ids(river_cards):
    ids = []

    k = -1
    for i in range(52):
        for j in range(i + 1, 52):
            k += 1
            if i in river_cards or j in river_cards:
                continue
            ids.append(k)

    return ids