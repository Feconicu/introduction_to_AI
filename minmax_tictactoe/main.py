
import argparse
import sys

from state import State
from game import Game, _result_message
from player import Player

parser = argparse.ArgumentParser()
parser.add_argument('--show-game', type=int, help='Prints game with min-max depth equal to given number')
args = parser.parse_args()

if args.show_game is not None and args.show_game < 0:
    raise Exception('--show-game value must be positive')

STRART_BOARD = [
    [None, None, None],
    [None, None, None],
    [None, None, None],
]

start_state = State(STRART_BOARD)

if args.show_game is not None:
    player_x = Player(args.show_game)
    player_o = Player(args.show_game)
    game = Game(start_state, player_x, player_o)
    game.run()
    game.print_game()
    sys.exit()

game_results = {}
for i in range(1, 10):
    player_x = Player(i)
    player_o = Player(i)
    game = Game(start_state, player_x, player_o)
    game.run()
    game_results[i] = _result_message(game.result)

for depth, result in game_results.items():
    print(f'Min-max depth = {depth}: {result}')
