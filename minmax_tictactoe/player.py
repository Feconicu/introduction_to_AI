

class Player:
    def __init__(self, minmax_depth):
        self.minmax_depth = minmax_depth

    def __minmax(self, state, depth):
        _result = state.is_terminal()
        if _result is not False:
            return _result, state.board_state
        if depth == 0:
            return state.heuristic_function(), state.board_state
        substates = state.get_substates()
        evaluations = [(self.__minmax(s, depth - 1)[0], s.board_state) for s in substates]
        best_val, best_board_state = max(evaluations, key=lambda e: e[0]) if state.is_X_on_move() else min(evaluations, key=lambda e: e[0])
        return best_val, best_board_state

    def make_move(self, state):
        _, best_board = self.__minmax(state, self.minmax_depth)
        return best_board
