
from copy import deepcopy


class GAME_RESULTS:
    X_WINS = 1
    O_WINS = -1
    DRAW = 0


class State:
    def __init__(self, board_state):
        self.board_state = board_state

    def is_X_on_move(self):
        tokens_balance = 0
        for row in self.board_state:
            for square in row:
                if square is not None:
                    tokens_balance = tokens_balance + 1 if square else tokens_balance - 1
        return tokens_balance == 0

    def is_terminal(self):
        """ Returns game result from GAME_RESULTS constants class
            or False if state is not terminal
        """
        for row in self.board_state:
            _row_set = {r for r in row}
            if len(_row_set) == 1 and None not in _row_set:
                return GAME_RESULTS.X_WINS if True in _row_set else GAME_RESULTS.O_WINS

        for column_idx in range(len(self.board_state[0])):
            _column_set = {r[column_idx] for r in self.board_state}
            if len(_column_set) == 1 and None not in _column_set:
                return GAME_RESULTS.X_WINS if True in _column_set else GAME_RESULTS.O_WINS

        _first_diagonal_set = {self.board_state[i][i] for i in range(len(self.board_state))}
        if len(_first_diagonal_set) == 1 and None not in _first_diagonal_set:
            return GAME_RESULTS.X_WINS if True in _first_diagonal_set else GAME_RESULTS.O_WINS

        _second_diagonal_set = {self.board_state[i][len(self.board_state)-1-i] for i in range(len(self.board_state))}
        if len(_second_diagonal_set) == 1 and None not in _second_diagonal_set:
            return GAME_RESULTS.X_WINS if True in _second_diagonal_set else GAME_RESULTS.O_WINS

        for row in self.board_state:
            if None in row:
                return False
        return GAME_RESULTS.DRAW

    def get_substates(self):
        if self.is_terminal():
            return []
        substates = []
        for row_idx, row in enumerate(self.board_state):
            for col_idx, square in enumerate(row):
                if square is None:
                    _substate = deepcopy(self.board_state)
                    _substate[row_idx][col_idx] = True if self.is_X_on_move() else False
                    substates.append(_substate)
        return tuple(State(s) for s in substates)

    def print_state(self):
        for row in self.board_state:
            _row_chars = []
            for token in row:
                if token is None:
                    _row_chars.append(' ')
                else:
                    _row_chars.append('X' if token else 'O')
            print('|'.join(_row_chars))

    def heuristic_function(self):
        """ Weighted cells heuristic
        """
        _overlay = [
            [3, 2, 3],
            [2, 4, 2],
            [3, 2, 3],
        ]

        divisor = 16  # higher total balance is imposible
        balance = 0
        for row_idx, row in enumerate(self.board_state):
            for column_idx, token in enumerate(row):
                if token is None:
                    continue
                balance = balance + _overlay[row_idx][column_idx] if token else balance - _overlay[row_idx][column_idx]
        return balance / divisor
