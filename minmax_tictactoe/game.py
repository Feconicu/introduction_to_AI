
from state import State
from state import GAME_RESULTS


def _result_message(result):
    if result == GAME_RESULTS.DRAW:
        return 'Game ended with a draw.'
    return f'{"X" if result == GAME_RESULTS.X_WINS else "O"} has won!'


class Game:
    def __init__(self, state, player_X, player_O):
        self.player_X = player_X
        self.player_O = player_O
        self.game_history = [state]
        self.state = state
        self.result = None

    def run(self):
        is_X_on_move = True
        while True:
            _is_terminal = self.state.is_terminal()
            if _is_terminal is not False:
                self.result = _is_terminal
                break
            player_on_move = self.player_X if is_X_on_move else self.player_O
            self.state = State(player_on_move.make_move(self.state))
            self.game_history.append(self.state)

    def print_game(self):
        for state in self.game_history:
            state.print_state()
            print()
        if self.result is not None:
            print(_result_message(self.result))
