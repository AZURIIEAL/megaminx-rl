"""The rules of the megaminx, with no graphics. Used by both training and the viewer.

There are 12 faces, numbered as they appear on the circles:

  0 white    the middle
  1-5        the inner five, clockwise from the top: yellow, blue, red, green, purple
  6-10       the outer five, clockwise from the top right: lime, pink, beige, sky, orange
  11 grey    the outside, opposite white

The state is the colour at each of the 120 sticker positions, ten per face. Position
face * 10 + k is the k-th sticker clockwise round that face: even k is a corner, odd k an edge.
Centres never move, so they aren't in the state.

Every turn is a fifth of a turn of one face, and every face is one circle with the same number.
Directions are as seen looking straight at the face from outside: 0 = clockwise, 1 = anticlockwise.
On the flat circles that is also what you see, except for grey, which is seen from behind.
"""

import random

import numpy as np

CLOCKWISE, ANTICLOCKWISE = 0, 1
FACES = 12
WHITE, GREY = 0, 11
FACE_NAMES = ("white", "yellow", "blue", "red", "green", "purple",
              "lime", "pink", "beige", "sky blue", "orange", "grey")
POSITIONS = FACES * 10
SOLVED = [face for face in range(FACES) for _ in range(10)]

# The agent's 24 actions, as (circle, direction). Action a ^ 1 undoes action a.
ACTIONS = [(circle, direction) for circle in range(FACES) for direction in (CLOCKWISE, ANTICLOCKWISE)]


def _build_neighbours():
    """The five faces around each face, clockwise as seen from outside."""
    inner, outer = (lambda i: 1 + i % 5), (lambda i: 6 + i % 5)
    around = [[inner(i) for i in range(5)]]
    around += [[WHITE, inner(i - 1), outer(i - 1), outer(i), inner(i + 1)] for i in range(5)]
    around += [[GREY, outer(i + 1), inner(i + 1), inner(i), outer(i - 1)] for i in range(5)]
    around += [[outer(-i) for i in range(5)]]
    return around


NEIGHBOURS = _build_neighbours()


def _build_stickers():
    """Each position as (its face, the other faces its piece touches): two for a corner, one for an edge."""
    stickers = []
    for face, around in enumerate(NEIGHBOURS):
        for i in range(5):
            here, after = around[i], around[(i + 1) % 5]
            stickers += [(face, frozenset((here, after))), (face, frozenset((after,)))]
    return stickers


STICKERS = _build_stickers()
STICKER_AT = {sticker: i for i, sticker in enumerate(STICKERS)}


def _build_circle(circle):
    """The 15 positions on a circle, clockwise as seen from outside: three on each face around it."""
    dots, around = [], NEIGHBOURS[circle]
    for i, face in enumerate(around):
        before, after = around[i - 1], around[(i + 1) % 5]
        dots += [STICKER_AT[face, frozenset(others)] for others in ((circle, before), (circle,), (circle, after))]
    return dots


CIRCLE_DOTS = [_build_circle(circle) for circle in range(FACES)]
FACE_DOTS = [list(range(face * 10, face * 10 + 10)) for face in range(FACES)]


def _build_turn(circle):
    """Where each position's colour comes from in a clockwise turn."""
    source = list(range(POSITIONS))
    for dots, places in ((CIRCLE_DOTS[circle], 3), (FACE_DOTS[circle], 2)):
        for i, dot in enumerate(dots):      # the circle slides three places, and the face spins with it
            source[dots[(i + places) % len(dots)]] = dot
    return source


def _reverse(source):
    back = [0] * len(source)
    for to, start in enumerate(source):
        back[start] = to
    return back


# TURNS[circle][direction][position] is where that position's new colour comes from
TURNS = [(turn, _reverse(turn)) for turn in map(_build_turn, range(FACES))]
ACTION_TURNS = np.array([TURNS[circle][direction] for circle, direction in ACTIONS])


class MegaminxGame:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        """Back to a solved megaminx."""
        self.state = list(SOLVED)
        self.history = []        # the player's turns, for undo
        self.trail = []          # every turn since solved, with turns that cancel removed
        self.scrambled = False

    @property
    def moves(self):
        return len(self.history)

    @property
    def solved(self):
        return self.state == SOLVED

    @property
    def over(self):
        """A scrambled megaminx has been solved."""
        return self.scrambled and self.solved

    def _turn(self, circle, direction):
        self.state = [self.state[i] for i in TURNS[circle][direction]]
        if self.trail and self.trail[-1] == (circle, 1 - direction):
            self.trail.pop()
        else:
            self.trail.append((circle, direction))

    def turn(self, circle, direction):
        """One fifth of a turn by the player."""
        self._turn(circle, direction)
        self.history.append((circle, direction))

    def step(self, action):
        """One of the agent's 24 actions. Returns True if the megaminx is now solved."""
        self.turn(*ACTIONS[action])
        return self.solved

    def undo(self):
        """Take back the player's last turn."""
        if self.history:
            circle, direction = self.history.pop()
            self._turn(circle, 1 - direction)

    def scramble_turns(self, count=70):
        """Random turns that never directly undo each other."""
        turns = []
        while len(turns) < count:
            circle, direction = self.rng.choice(ACTIONS)
            if not turns or turns[-1] != (circle, 1 - direction):
                turns.append((circle, direction))
        return turns

    def scramble(self, turns):
        """Mix the megaminx. The turns don't count as moves."""
        for circle, direction in turns:
            self._turn(circle, direction)
        self.history = []
        self.scrambled = True


def step_many(states, actions):
    """Turn many at once: states (N, 120), actions (N,) from 0 to 23."""
    return np.take_along_axis(states, ACTION_TURNS[actions], axis=1)


def expand_many(states):
    """Every state after each of the 24 actions: (N, 120) -> (N, 24, 120)."""
    return states[:, ACTION_TURNS]


def solved_many(states):
    return (states == np.array(SOLVED)).all(axis=1)
