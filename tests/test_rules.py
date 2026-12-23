import numpy as np
import pytest

from game.rules import (ACTIONS, CIRCLE_DOTS, FACES, NEIGHBOURS, POSITIONS, SOLVED, STICKERS, TURNS, MegaminxGame,
                        expand_many, solved_many, step_many)
from game.view_megaminx import NORMALS, PLACES, spin


def order(*turns):
    """How many times a sequence repeats before the megaminx is back to the start."""
    game, count = MegaminxGame(), 0
    while True:
        for circle, direction in turns:
            game.turn(circle, direction)
        count += 1
        if game.solved:
            return count


def test_corners_are_on_two_circles_and_edges_on_one():
    dots = [dot for circle in CIRCLE_DOTS for dot in circle]
    assert all(len(set(circle)) == 15 for circle in CIRCLE_DOTS)
    assert all(dots.count(i) == len(STICKERS[i][1]) == 2 - i % 2 for i in range(POSITIONS))


@pytest.mark.parametrize("face", range(FACES))
def test_turns_match_a_solid_rotating_in_space(face):
    """The tables come from who neighbours whom. Check them against real 3D rotation."""
    places, rotation = PLACES[:POSITIONS], spin(face, 1)
    for to, start in enumerate(TURNS[face][0]):
        moves = face == STICKERS[start][0] or face in STICKERS[start][1]
        landed = rotation @ places[start] if moves else places[start]
        assert np.allclose(landed, places[to])


def test_neighbours_match_the_solid():
    for face, around in enumerate(NEIGHBOURS):
        assert set(np.argsort(-(NORMALS @ NORMALS[face]))[1:6]) == set(around)


@pytest.mark.parametrize("face", range(FACES))
def test_five_turns_cancel_out(face):
    assert order((face, 0)) == order((face, 1)) == 5
    assert order((face, 0), (face, 1)) == 1


def test_known_sequence_lengths():
    assert order((1, 0), (2, 0), (1, 1), (2, 1)) == 6   # R U R' U', the same as on a cube
    assert order((0, 0), (11, 0)) == 5                  # opposite faces don't touch


def test_pieces_stay_whole():
    """The stickers of a corner or edge always move together."""
    piece = [others | {face} for face, others in STICKERS]
    for turns in TURNS:
        for source in turns:
            for i in range(POSITIONS):
                for j in range(POSITIONS):
                    assert (piece[i] == piece[j]) == (piece[source[i]] == piece[source[j]])


def test_scramble_undo_and_trail():
    game = MegaminxGame(seed=1)
    game.scramble(game.scramble_turns(70))
    mixed = list(game.state)
    assert not game.solved and game.moves == 0
    game.turn(4, 0)
    game.turn(0, 1)
    assert game.moves == 2
    for _ in range(3):      # the third does nothing: the scramble itself can't be undone
        game.undo()
    assert game.state == mixed and game.moves == 0
    while game.trail:
        circle, direction = game.trail[-1]
        game.turn(circle, 1 - direction)
    assert game.over


def test_many_match_one():
    rng = np.random.default_rng(0)
    games = [MegaminxGame() for _ in range(50)]
    states = np.tile(np.array(SOLVED, dtype=np.uint8), (50, 1))
    assert solved_many(states).all()
    for _ in range(20):
        actions = rng.integers(0, len(ACTIONS), 50)
        children = expand_many(states)
        states = step_many(states, actions)
        assert (children[np.arange(50), actions] == states).all()
        for game, action in zip(games, actions):
            game.step(action)
    assert (states == [game.state for game in games]).all()
    assert solved_many(states).tolist() == [game.solved for game in games]
