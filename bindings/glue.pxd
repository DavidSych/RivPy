cdef extern from "../cpp/mtrand.cpp":
    pass

cdef extern from "../cpp/pokerlib.cpp":
    cdef int eval_7hand(int c1, int c2, int c3, int c4, int c5, int c6, int c7) except +;
    cdef int hand_rank(int val) except +;
    cdef int find_fast(int u) except +;
    cdef int card_representation(int rank, int suit) except +;