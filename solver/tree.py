import numpy as np
import enum


class Action(enum.IntEnum):
    FOLD = 0
    CHECK = 1
    BET = 2
    ALL_IN = 3


DTYPE = np.float32


class Node:
    def __init__(self, parent, pot: list, terminal_dict: dict, fixed_strategy: np.array = None, budget: int = 1000):
        self.parent = parent
        self.children = {}
        self.deck_choose_two = 47 * 46 // 2
        # Preallocate all the arrays
        self.strategy = np.zeros(shape=(self.deck_choose_two, 4), dtype=DTYPE)  # Preallocate, initialize in .expand()
        self._average_strategy = np.zeros(shape=(self.deck_choose_two, 4), dtype=DTYPE)
        self.regret = np.zeros(shape=(self.deck_choose_two, 4), dtype=DTYPE)
        self.counterfactual_values = np.zeros(shape=(self.deck_choose_two, 2), dtype=DTYPE)
        self.counterfactual_values_children = np.zeros(shape=(self.deck_choose_two, 4, 2), dtype=DTYPE)
        self.beliefs = np.zeros(shape=(self.deck_choose_two, 2), dtype=DTYPE)
        self.action_mask = np.zeros(shape=(self.deck_choose_two, 4), dtype=DTYPE)

        self.terminal_dict = terminal_dict
        self.pot = np.array(pot)
        self.active_player = 0 if parent is None else 1 - parent.active_player
        self.budget = budget if parent is None else parent.budget
        self.visits = 0
        if fixed_strategy is not None:
            self.strategy = fixed_strategy
            self.fixed_strategy = True
        else:
            self.fixed_strategy = False

    @property
    def average_strategy(self):
        normalization = np.sum(self._average_strategy, axis=1, keepdims=True)
        num_actions = np.sum(self.action_mask, axis=1, keepdims=True)
        with np.errstate(all='ignore'):
            avr_strategy = np.where(normalization > 0,
                                    self._average_strategy / normalization,
                                    self.action_mask / num_actions)
        return avr_strategy

    def parent_folded(self):
        if self.pot[self.active_player] > self.pot[1 - self.active_player]:
            return True
        return False

    def is_terminal(self):
        if self.parent_folded():  # If the parent folded, the game is over.
            return True
        if np.all(self.pot == self.budget):  # If both players are all in, the game is over.
            return True
        if self.parent is not None:  # If both players checked, the game is over.
            if self.parent.parent is not None:
                if np.all(self.pot == self.parent.pot) and np.all(self.parent.pot == self.parent.parent.pot):
                    return True
                if self.pot[0] == self.pot[1]:  # If my parent called a bet, the game is over.
                    return True
        return False

    def expand(self):
        if self.is_terminal():
            return

        my_pot = self.pot[self.active_player]
        opp_pot = self.pot[1 - self.active_player]
        # Fold
        if my_pot < opp_pot:  # If I can check, I shouldn't consider folding.
            self.children[Action.FOLD] = Node(self, self.pot.copy(), self.terminal_dict)

        # Call
        next_pot = [opp_pot, opp_pot]
        self.children[Action.CHECK] = Node(self, next_pot, self.terminal_dict)

        # Pot Raise
        raise_value = 3 * opp_pot  # Raising player can imagine he calls and then makes a pot bet.
        raise_value = min(raise_value, self.budget)
        if raise_value > opp_pot:  # If I go all in by calling, I shouldn't consider it again.
            next_pot = self.pot.copy()
            next_pot[self.active_player] = raise_value
            self.children[Action.BET] = Node(self, next_pot, self.terminal_dict)

        # All In
        if raise_value < self.budget:  # We can go all-in if that is different from calling and raising.
            next_pot = self.pot.copy()
            next_pot[self.active_player] = self.budget
            self.children[Action.ALL_IN] = Node(self, next_pot, self.terminal_dict)

        # Continue the game if Call, Pot Raise, or All In
        for action, child in self.children.items():
            self.action_mask[:, action] = 1
            child.expand()

        # Initialize the strategy to uniform
        self.strategy = self.action_mask / np.sum(self.action_mask, axis=1, keepdims=True)

    def compute_terminal_rewards(self):
        if self.parent_folded():
            self.counterfactual_values[:, self.active_player] = self.terminal_dict['fold'] @ self.beliefs[:, 1-self.active_player]
            self.counterfactual_values[:, 1-self.active_player] = - (self.terminal_dict['fold'] @ self.beliefs[:, self.active_player])
        else:
            self.counterfactual_values[:, self.active_player] = self.terminal_dict['showdown'] @ self.beliefs[:, 1-self.active_player]
            self.counterfactual_values[:, 1-self.active_player] = self.terminal_dict['showdown'] @ self.beliefs[:, self.active_player]

        self.counterfactual_values *= min(self.pot)
        return self.counterfactual_values

    def best_response_values(self, best_responder: int, beliefs: np.array = None):
        """
        Traverse the tree, using `self.average_strategy` for non-best-responder.
        :param best_responder: id of the player to use the best response strategy for, values {0, 1}
        :param beliefs: beliefs over opponent hands, if None, use `self.beliefs` (used in the root)
        :return: Counterfactual values for both players and all possible hands
        """
        # Initialize to zeros
        counterfactual_values = np.zeros(shape=(self.deck_choose_two, 2), dtype=DTYPE)

        # in leaf nodes, we propagate terminal rewards
        if self.is_terminal():
            if self.parent_folded():
                counterfactual_values[:, self.active_player] = self.terminal_dict['fold'] @ beliefs[:, 1-self.active_player]
                counterfactual_values[:, 1-self.active_player] = - (self.terminal_dict['fold'] @ beliefs[:, self.active_player])
            else:
                counterfactual_values[:, self.active_player] = self.terminal_dict['showdown'] @ beliefs[:, 1-self.active_player]
                counterfactual_values[:, 1-self.active_player] = self.terminal_dict['showdown'] @ beliefs[:, self.active_player]

            return min(self.pot) * counterfactual_values

        if beliefs is None:  # Use the beliefs of the root node
            beliefs = self.beliefs.copy()

        # Compute counterfactual values
        counterfactual_values_children = np.zeros(shape=(self.deck_choose_two, 4, 2), dtype=DTYPE)
        if self.fixed_strategy or self.active_player != best_responder:
            strategy = self.average_strategy
        else:
            # Hack to prevent best-responder from taking illegal actions in argmax
            counterfactual_values_children[...] = - 5 * self.budget

            # Try taking all possible actions
            for action, child in self.children.items():
                new_beliefs = beliefs.copy()
                counterfactual_values_children[:, action, :] = child.best_response_values(best_responder, new_beliefs)

            # Compute the best response strategy
            actions = np.argmax(counterfactual_values_children[:, :, self.active_player], axis=1)
            strategy = np.zeros(shape=(len(beliefs), 4), dtype=DTYPE)
            strategy[np.arange(len(beliefs)), actions] = 1.

            # Reset the counterfactual values for later use
            counterfactual_values_children *= 0.

        for action, child in self.children.items():
            new_beliefs = beliefs.copy()
            new_beliefs[:, self.active_player] *= strategy[:, action]
            counterfactual_values_children[:, action, :] = child.best_response_values(best_responder, new_beliefs)

        counterfactual_values[:, self.active_player] = np.sum(strategy * counterfactual_values_children[:, :, self.active_player], axis=1)
        counterfactual_values[:, 1 - self.active_player] = np.sum(counterfactual_values_children[:, :, 1 - self.active_player], axis=1)

        return counterfactual_values