"""
Monte Carlo Tree Search (MCTS) guided by the value network.

Why this helps: minimax only looks a fixed number of moves ahead and trusts
one network evaluation at each leaf. MCTS spends its thinking time on the
moves that look promising, searches deeper along those lines, and averages
many network evaluations instead of trusting a single one. This is the
search AlphaZero uses. (AlphaZero also has a policy network that suggests
moves; we do not, so every move starts with the same prior and the search
explores by visit counts instead.)

How it works, in one paragraph: from the current position we grow a tree.
Each round we walk down the tree picking the child that looks best
(high average value + a bonus for rarely tried moves), then we ask the
network how good the position at the bottom is, and we carry that number
back up the path, flipping it at every level because the players take
turns. After many rounds, the move we actually play is the one the search
visited most — the move it kept coming back to.
"""

import math
import random

import chess


class Node:
    """One position in the search tree."""

    __slots__ = ("board", "parent", "move", "children", "visits", "value_sum")

    def __init__(self, board, parent=None, move=None):
        self.board = board      # chess.Board AFTER `move` was played
        self.parent = parent
        self.move = move        # the move that led here (None for the root)
        self.children = {}      # move -> Node
        self.visits = 0
        # Sum of leaf values, each from the point of view of the player
        # TO MOVE at this node. Players alternate, so the value flips
        # every level when we walk back up the tree.
        self.value_sum = 0.0

    @property
    def value(self):
        """Average value for the player to move here (0.5 = no data yet)."""
        return self.value_sum / self.visits if self.visits else 0.5


def terminal_value(board):
    """Value for the player to move, if the game is already over.

    Returns None when the game is still going.
    """
    if board.is_checkmate():
        return 0.0      # the player to move has been mated: they lost
    if (board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_repetition(3)
            or board.halfmove_clock >= 100):
        return 0.5      # draw
    return None


class MCTS:
    """Search that uses a value function: board -> P(White wins), 0..1."""

    def __init__(self, value_fn, simulations=200, c_puct=1.5):
        self.value_fn = value_fn
        self.simulations = max(1, simulations)
        self.c_puct = c_puct    # bigger = explores more, smaller = greedier

    def choose_move(self, board):
        """Return the best move, or None if the game is already over."""
        if board.is_game_over():
            return None
        root = Node(board.copy(stack=False))
        for _ in range(self.simulations):
            leaf, path = self._select(root)
            value = self._evaluate(leaf)
            self._backprop(path, value)
        if not root.children:
            return None
        # The move the search kept coming back to (most visits). Ties are
        # broken by average value, so a tie still picks a good move.
        best = max(root.children.values(), key=lambda n: (n.visits, n.value))
        return best.move

    def _select(self, root):
        """Walk down the tree to a leaf (a node with no children yet)."""
        node = root
        path = [node]
        while node.children:
            node = self._best_child(node)
            path.append(node)
        return node, path

    def _best_child(self, node):
        """The child that looks best for the player to move at `node`.

        Q is the child's average value flipped to the parent's point of
        view (the child is the opponent's position), plus an exploration
        bonus that fades as the child gets visited more. A child nobody
        has tried yet always wins: we must look at every move once.
        """
        best_score, best = float("-inf"), None
        for child in node.children.values():
            if child.visits == 0:
                score = float("inf")
            else:
                q = 1.0 - child.value
                u = self.c_puct * math.sqrt(math.log(node.visits)
                                            / child.visits)
                score = q + u
            if score > best_score or (score == best_score
                                      and random.random() < 0.5):
                best_score, best = score, child
        return best

    def _evaluate(self, node):
        """Score a leaf: a terminal result, or the network's opinion.

        Non-terminal leaves are expanded (one child per legal move) and
        the network evaluates the leaf position itself. The returned value
        is from the point of view of the player to move at the leaf.
        """
        board = node.board
        over = terminal_value(board)
        if over is not None:
            return over
        if not node.children:
            for move in board.legal_moves:
                child_board = board.copy(stack=False)
                child_board.push(move)
                node.children[move] = Node(child_board, parent=node, move=move)
        p_white = self.value_fn(board)
        return p_white if board.turn == chess.WHITE else 1.0 - p_white

    def _backprop(self, path, leaf_value):
        """Carry the leaf value back to the root, flipping it at each level
        because the player to move changes every move."""
        value = leaf_value
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value
            value = 1.0 - value
