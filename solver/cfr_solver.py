from solver.river_endgame import River_Endgame
from solver.tree import Node
import numpy as np


class BaseSolver:
    def __init__(self, game: River_Endgame, cfr_iterations: int = 1000):
        self.cfr_iterations = cfr_iterations
        self.game = game.empty_copy()

    def compute_q_values(self):
        for _ in range(self.cfr_iterations):
            self.evaluate_and_update_strategy()

        return self.game.root.counterfactual_values_children[:, :, self.game.root.active_player]

    def external_regret(self):
        """Get the current external regret of the root node averaged over all possible hands."""
        return np.max(self.game.root.regret, axis=1).mean()

    def exploitability_of_optimal_extension(self, root_strategy: np.array, game_value: float = None):
        """Given strategy in the root, solve the rest of the game using CFR+ and compare it to the game value."""
        on_policy_value = self.on_policy_value(root_strategy)
        if game_value is None:
            game_value = self.game_value()
        return game_value - on_policy_value

    def on_policy_value(self, root_strategy: np.array):
        """Compute the approximate game value of the game with a fixed `root_strategy`
        by running CFR+ for a fixed number of `self.cfr_iterations`."""
        game_copy = self.game.empty_copy()
        game_copy.set_root_strategy(strategy=root_strategy)
        for _ in range(self.cfr_iterations):  # Compute the optimal extension for both players, given root strategy
            self.evaluate_and_update_strategy(game_copy.root)

        root_q_values = self.avr_strategy_qs(node=game_copy.root)[:, game_copy.root.active_player]
        root_beliefs = game_copy.root.beliefs[:, game_copy.root.active_player]
        return np.sum(root_q_values * root_beliefs)

    def game_value(self):
        """Compute the approximate game value of the game by running CFR+ for a fixed number of iterations."""
        game_copy = self.game.empty_copy()
        game_copy.release_root_strategy()
        for _ in range(self.cfr_iterations):  # Compute the optimal strategy for both players
            self.evaluate_and_update_strategy(game_copy.root)

        root_q_values = self.avr_strategy_qs(node=game_copy.root)[:, game_copy.root.active_player]
        root_beliefs = game_copy.root.beliefs[:, game_copy.root.active_player]
        return np.sum(root_q_values * root_beliefs)

    def nash_conv(self):
        """Given current strategy in the tree, compute the NashConv as a sum of the best response utilities."""
        br_values = []
        for player in range(2):
            br_value_per_hand = self.game.root.best_response_values(player)[:, player]
            hand_beliefs = self.game.root.beliefs[:, player]
            br_value = np.sum(br_value_per_hand * hand_beliefs)
            br_values.append(br_value)

        return np.sum(br_values)

    def avr_strategy_qs(self, node: Node):
        if node.is_terminal():  # Leaf node
            return node.compute_terminal_rewards()

        # Compute counterfactual values
        node.counterfactual_values_children[...] = 0.
        for action, child in node.children.items():
            child.beliefs[:] = node.beliefs.copy()
            child.beliefs[:, node.active_player] *= node.average_strategy[:, action]
            node.counterfactual_values_children[:, action, :] = self.avr_strategy_qs(child)

        node.counterfactual_values[:, node.active_player] = np.sum(node.average_strategy * node.counterfactual_values_children[:, :, node.active_player], axis=1)
        node.counterfactual_values[:, 1 - node.active_player] = np.sum(node.counterfactual_values_children[:, :, 1 - node.active_player], axis=1)

        return node.counterfactual_values

    def evaluate_and_update_strategy(self, node: Node = None):
        raise NotImplementedError("This method should be implemented in a subclass.")


class CFRSolver(BaseSolver):
    def __init__(self, game: River_Endgame, cfr_iterations: int = 1000):
        super().__init__(game, cfr_iterations)

    def cfr_iteration(self, node: Node):
        if node.is_terminal():  # Leaf node
            return node.compute_terminal_rewards()

        # Compute counterfactual values
        node.counterfactual_values_children[...] = 0.
        for action, child in node.children.items():
            child.beliefs[:] = node.beliefs.copy()
            child.beliefs[:, node.active_player] *= node.strategy[:, action]
            node.counterfactual_values_children[:, action, :] = self.cfr_iteration(child)

        node.counterfactual_values[:, node.active_player] = np.sum(node.strategy * node.counterfactual_values_children[:, :, node.active_player], axis=1)
        node.counterfactual_values[:, 1-node.active_player] = np.sum(node.counterfactual_values_children[:, :, 1-node.active_player], axis=1)

        inst_regret = node.counterfactual_values_children[:, :, node.active_player] - node.counterfactual_values[:, node.active_player, None]
        node.regret += inst_regret * node.action_mask
        self.update_strategy(node)

        return node.counterfactual_values

    def update_strategy(self, node: Node):
        """Use regret matching to update the strategy."""
        # In the root we don't update the fixed strategy
        if node.fixed_strategy:
            node.average_strategy = node.strategy
            return

        # In other nodes use regret matching
        positive_regret = np.maximum(node.regret, 0)
        sum_positive_regret = np.sum(positive_regret, axis=1, keepdims=True)
        num_actions = len(node.children)
        with np.errstate(all='ignore'):
            node.strategy = np.where(sum_positive_regret > 0, positive_regret / sum_positive_regret, 1 / num_actions) * node.action_mask

        # Update average strategy
        node.visits += 1
        weight = 1 / node.visits
        node.average_strategy = (1 - weight) * node.average_strategy + weight * node.strategy

    def evaluate_and_update_strategy(self, node: Node = None):
        """Evaluate the current strategy and update it using either CFR or CFR+."""
        if node is None:
            node = self.game.root
        self.cfr_iteration(node)


class CFRPlusSolver(BaseSolver):
    def __init__(self, game: River_Endgame, cfr_iterations: int = 1000):
        super().__init__(game, cfr_iterations)

    def cfr_plus_iteration(self, node: Node):
        if node.is_terminal():  # Leaf node
            return node.compute_terminal_rewards()

        # Compute counterfactual values
        node.counterfactual_values_children[...] = 0.
        for action, child in node.children.items():
            child.beliefs[:] = node.beliefs.copy()
            child.beliefs[:, node.active_player] *= node.strategy[:, action]
            node.counterfactual_values_children[:, action, :] = self.cfr_plus_iteration(child)

        node.counterfactual_values[:, node.active_player] = np.sum(node.strategy * node.counterfactual_values_children[:, :, node.active_player], axis=1)
        node.counterfactual_values[:, 1 - node.active_player] = np.sum(node.counterfactual_values_children[:, :, 1 - node.active_player], axis=1)

        inst_regret = node.counterfactual_values_children[:, :, node.active_player] - node.counterfactual_values[:, node.active_player, None]
        node.regret = np.maximum(node.regret + inst_regret, 0) * node.action_mask
        self.update_strategy(node)

        return node.counterfactual_values

    def update_strategy(self, node: Node):
        # In the root we don't update the fixed strategy
        if node.fixed_strategy:
            node.average_strategy = node.strategy
            return

        # Update strategy in an alternating fashion
        node.visits += 1
        if node.visits % 2 == node.active_player:
            # Use regret matching
            node.strategy = np.maximum(node.regret, 0)
            denominator = np.sum(node.strategy, axis=1, keepdims=True)
            num_actions = len(node.children)
            with np.errstate(all='ignore'):
                node.strategy = np.where(denominator > 0, node.strategy / denominator, 1 / num_actions) * node.action_mask

        # Update average strategy using quadratic weights
        weight = 6 * node.visits / ((node.visits + 1) * (node.visits + 2))
        node.average_strategy = (1 - weight) * node.average_strategy + weight * node.strategy

    def evaluate_and_update_strategy(self, node: Node = None):
        """Evaluate the current strategy and update it using either CFR or CFR+."""
        if node is None:
            node = self.game.root
        self.cfr_plus_iteration(node)
