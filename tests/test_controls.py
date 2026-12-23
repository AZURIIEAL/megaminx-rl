"""Drives the real window with simulated input, without showing it."""

import math
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest

from game.play import Session, make_player
from game.rules import CIRCLE_DOTS, FACE_DOTS, FACES, GREY, POSITIONS, STICKERS, TURNS, MegaminxGame
from game.style import SS, Turn
from game.view import View
from game.view_circles import CENTRES, HOME, MARKS, RADII, SIZES, WAY, moved_dots
from game.view_megaminx import NORMALS, PLACES, spin


@pytest.fixture
def session():
    pygame.init()
    session = Session(MegaminxGame(seed=3), View("Test", side=560))
    session.draw()
    return session


def finish(session, seconds=20.0):
    for _ in range(int(seconds * 60)):
        session.update(1 / 60)
        if not session.busy:
            return


def press(session, *keys):
    for key in keys:
        session.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


def drag(session, points):
    """Drag through canvas positions and let go."""
    points = [(p[0] / SS, p[1] / SS) for p in points]
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=points[0]))
    for before, after in zip(points, points[1:]):
        session.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=after,
                                          rel=(after[0] - before[0], after[1] - before[1])))
    session.draw()
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=points[-1]))
    finish(session)


def turned(circle, direction):
    game = MegaminxGame()
    game.turn(circle, direction)
    return game.state


def test_dots_match_the_original_picture():
    """Positions read off the design this is based on, measured from its middle."""
    for point in ((0, -168), (-153, -211), (8, -115), (37, -100), (0, -89), (-43, -41), (-139, -38), (0, 143),
                  (-79, 120), (29, 102), (62, 97), (0, 259), (-13, -18), (0, -16), (0, -33), (44, -40)):
        assert min(math.dist(point, home) for home in HOME) < 3


def test_dots_do_not_overlap_and_can_be_picked(session):
    view = session.view.circles
    for i in range(POSITIONS):
        assert all(math.dist(HOME[i], HOME[j]) > SIZES[i] + SIZES[j] - 1e-9 for j in range(i))
        assert view.pick(view.to_screen(HOME[i])) == ("sticker", i)
    assert all(view.pick(view.to_screen(MARKS[face])) == ("centre", face) for face in range(FACES))


@pytest.mark.parametrize("circle", range(FACES))
def test_animation_ends_where_the_rules_say(circle):
    for direction, amount in ((0, 1), (1, -1)):
        points, sizes = moved_dots(Turn(circle, amount))
        for to, start in enumerate(TURNS[circle][direction]):
            assert math.dist(points[start], HOME[to]) < 1e-6
            assert sizes[start] == pytest.approx(SIZES[to])


@pytest.mark.parametrize("circle", range(FACES))
def test_every_dot_stays_on_a_line_while_turning(circle):
    for amount in np.linspace(-2, 2, 81):
        for point in moved_dots(Turn(circle, amount))[0]:
            assert min(abs(math.dist(point, CENTRES[c]) - RADII[c]) for c in range(FACES)) < 1e-6


def test_clockwise_looks_clockwise_except_on_grey():
    for circle in range(FACES):
        # A face's own dots follow curved lines, so compare them one whole dot further along
        for ring, (x, y), amount in ((CIRCLE_DOTS[circle], CENTRES[circle], 0.1), (FACE_DOTS[circle], MARKS[circle], 0.5)):
            dots = moved_dots(Turn(circle, amount))[0]
            if circle == GREY:
                x, y = 0, 0
            for i in ring:
                ax, ay, bx, by = HOME[i][0] - x, HOME[i][1] - y, dots[i][0] - x, dots[i][1] - y
                assert (ax * by - ay * bx) * WAY[circle] > 0


@pytest.mark.parametrize("direction", (0, 1))
def test_keys(session, direction):
    keys = [pygame.K_w, *range(pygame.K_1, pygame.K_9 + 1), pygame.K_0, pygame.K_g]
    for face, key in enumerate(keys):
        session.reset()
        press(session, key, (pygame.K_RIGHT, pygame.K_LEFT)[direction])
        finish(session)
        assert session.selected == face and session.game.state == turned(face, direction)
        assert session.game.moves == 1


@pytest.mark.parametrize("circle", range(FACES))
def test_dragging_every_dot_round_its_circle(session, circle):
    view = session.view.circles
    for dot in CIRCLE_DOTS[circle]:
        for direction, amount in ((0, 1), (1, -1)):
            session.reset()
            drag(session, [view.to_screen(moved_dots(Turn(circle, amount * k / 24))[0][dot]) for k in range(25)])
            assert session.game.state == turned(circle, direction), (dot, direction)


@pytest.mark.parametrize("circle", range(FACES))
def test_dragging_a_circles_line(session, circle):
    view = session.view.circles
    spots = np.linspace(0, math.tau, 720)
    at = lambda angle: view.to_screen((CENTRES[circle][0] + RADII[circle] * math.cos(angle),
                                       CENTRES[circle][1] + RADII[circle] * math.sin(angle)))
    start = next(a for a in spots if view.pick(at(a)) == ("circle", circle))
    drag(session, [at(start + math.tau * k / 40) for k in range(41)])     # a full loop is five turns
    assert session.game.solved and session.game.moves == 5


def test_dragging_stickers_on_the_solid(session):
    """Follow a sticker with the mouse for as long as it can be seen."""
    view, tried = session.view.solid, 0
    for sticker in range(POSITIONS):
        normal, at = NORMALS[STICKERS[sticker][0]], view.project(PLACES[sticker])[0]
        if normal @ view.eye < 2:
            continue
        for circle in STICKERS[sticker][1]:
            for direction, amount in ((0, 1), (1, -1)):
                if spin(circle, amount) @ normal @ view.eye < 1.5:
                    continue
                session.reset()
                session.draw()
                assert view.pick(at) == ("sticker", sticker)
                drag(session, [view.project(spin(circle, amount * k / 24) @ PLACES[sticker])[0] for k in range(25)])
                assert session.game.state == turned(circle, direction), (sticker, circle, direction)
                tried += 1
    assert tried > 60


def test_dragging_a_sticker_out_of_sight(session):
    """Pull stickers straight off the side of the solid.

    An edge sticker can only go one way. For a corner, a straight pull may fit either of its two layers.
    """
    view, tried = session.view.solid, 0
    for sticker in range(POSITIONS):
        normal, at = NORMALS[STICKERS[sticker][0]], view.project(PLACES[sticker])[0]
        for circle in STICKERS[sticker][1]:
            for direction, amount in ((0, 1), (1, -1)):
                if normal @ view.eye < 2 or spin(circle, amount) @ normal @ view.eye > 1:
                    continue
                session.reset()
                session.draw()
                length = 16 if len(STICKERS[sticker][1]) == 1 else 20
                along = view.project(spin(circle, amount / 24) @ PLACES[sticker])[0] - at
                drag(session, [at + along / np.hypot(*along) * k * 10 * SS for k in range(length)])
                if len(STICKERS[sticker][1]) == 1:
                    assert session.game.state == turned(circle, direction), (sticker, circle, direction)
                else:
                    turns = {face for face, _ in session.game.history}
                    assert len(turns) == 1 and turns <= STICKERS[sticker][1], (sticker, circle, direction)
                tried += 1
    assert tried > 10


def test_twisting_a_centre_on_the_solid(session):
    middle = session.view.solid.project(NORMALS[0])[0]
    ring = [middle + 60 * SS * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, math.tau / 5, 20)]
    drag(session, [middle, *ring])
    assert session.game.state == turned(0, 0)


def test_letting_go_early_is_not_a_move(session):
    view = session.view.circles
    dot = CIRCLE_DOTS[8][1]
    drag(session, [view.to_screen(moved_dots(Turn(8, 0.3 * k / 9))[0][dot]) for k in range(10)])
    assert session.game.solved and session.game.moves == 0


def test_dragging_empty_space_moves_only_the_camera(session):
    corner, yaw = session.view.panels[1].topleft, session.view.solid.yaw
    drag(session, [(corner[0] + 10, corner[1] + 10), (corner[0] + 90, corner[1] + 10)])
    assert session.view.solid.yaw != yaw and session.game.solved
    press(session, pygame.K_c)
    assert session.view.solid.yaw == yaw


def test_scramble_then_undo_a_turn(session):
    press(session, pygame.K_s)
    finish(session)
    mixed = list(session.game.state)
    assert session.game.scrambled and not session.game.solved and session.game.moves == 0
    press(session, pygame.K_RIGHT)
    finish(session)
    assert session.game.state != mixed
    press(session, pygame.K_z)
    finish(session)
    assert session.game.state == mixed and session.game.moves == 0


def test_undo_bot_solves_a_scramble_made_by_hand(session):
    session = Session(session.game, session.view, make_player("undo"), manual=True)
    press(session, pygame.K_1, pygame.K_RIGHT, pygame.K_g, pygame.K_LEFT)
    finish(session)
    assert session.arranging and session.game.moves == 2
    press(session, pygame.K_RETURN)
    for _ in range(600):
        session.update(1 / 60)
    assert session.game.over and session.game.moves == 2
