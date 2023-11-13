# distutils: language = c++

def eval_7hand_cpp(c1: int, c2: int, c3: int, c4: int, c5: int, c6: int, c7: int):
    return eval_7hand(c1, c2, c3, c4, c5, c6, c7)

def hand_rank_cpp(val: int):
    return hand_rank(val)

def find_fast_cpp(u: int):
    return find_fast(u)

def card_representation_cpp(rank: int, suit: int):
    return card_representation(rank, suit)