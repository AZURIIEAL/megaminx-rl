"""Draws the megaminx as twelve circles, and works out what the mouse is doing to them.

Each circle is one face's layer. A corner sticker's dot sits where two circles cross,
and an edge sticker's dot sits on one circle, halfway between two corners.
White is in the middle and grey, its opposite, is everything outside.
"""

import math

import numpy as np
import pygame

from game.rules import CIRCLE_DOTS, FACE_DOTS, FACES, GREY, NEIGHBOURS, POSITIONS, STICKERS, WHITE
from game.style import COLOURS, GOLD, HOVER, LINE, PANEL, SS, TEXT, mix

# Distances from the middle of the picture, in design units: (circle's centre, its radius, middle of its face)
INNER, OUTER = (65, 50, 53), (159, 101, 114)
WHITE_RADIUS, GREY_RADIUS, GREY_MARK = 33, 143.5, 208
REACH = 282                 # how far the picture goes from its middle


def _polar(distance, degrees):
    """A point at this distance from the middle, measured clockwise from the top. y points down."""
    angle = math.radians(degrees)
    return distance * math.sin(angle), -distance * math.cos(angle)


CENTRES = [(0.0, 0.0), *[_polar(INNER[0], 72 * i) for i in range(5)],
           *[_polar(OUTER[0], 36 + 72 * i) for i in range(5)], (0.0, 0.0)]
RADII = [WHITE_RADIUS, *[INNER[1]] * 5, *[OUTER[1]] * 5, GREY_RADIUS]
MARKS = [(0.0, 0.0), *[_polar(INNER[2], 72 * i) for i in range(5)],
         *[_polar(OUTER[2], 36 + 72 * i) for i in range(5)], _polar(GREY_MARK, 0)]
# Which way a clockwise turn goes on the picture. Grey is seen from behind, so it goes backwards.
WAY = [1] * GREY + [-1]


def _angle(circle, point):
    """The angle of a point as seen from a circle's centre. It grows clockwise."""
    return math.atan2(point[1] - CENTRES[circle][1], point[0] - CENTRES[circle][0])


def _on_circle(circle, angle):
    return CENTRES[circle][0] + RADII[circle] * math.cos(angle), CENTRES[circle][1] + RADII[circle] * math.sin(angle)


def _crossing(face, one, two):
    """Where two circles cross on a face. They cross twice, on different faces."""
    (x1, y1), (x2, y2) = CENTRES[one], CENTRES[two]
    dx, dy = x2 - x1, y2 - y1
    apart = math.hypot(dx, dy)
    along = (RADII[one] ** 2 - RADII[two] ** 2 + apart * apart) / (2 * apart)
    across = math.sqrt(RADII[one] ** 2 - along * along)
    x, y = x1 + along * dx / apart, y1 + along * dy / apart
    options = [(x + s * across * dy / apart, y - s * across * dx / apart) for s in (1, -1)]
    other = next(f for f in NEIGHBOURS[one] if f in NEIGHBOURS[two] and f != face)
    if GREY in (face, other):               # grey is the outside, so it gets the farther crossing
        return (max if face == GREY else min)(options, key=lambda p: math.hypot(*p))
    return min(options, key=lambda p: math.dist(p, MARKS[face]))


def _build_home():
    """Where every dot rests, in design units."""
    home = [None] * POSITIONS
    for i, (face, others) in enumerate(STICKERS):
        if len(others) == 2:
            home[i] = _crossing(face, *others)
    for circle, dots in enumerate(CIRCLE_DOTS):
        for i in range(0, 15, 3):           # on each face the circle passes a corner, an edge and a corner
            start, end = (_angle(circle, home[dots[k]]) for k in (i, i + 2))
            span = (end - start) * WAY[circle] % math.tau
            home[dots[i + 1]] = _on_circle(circle, start + WAY[circle] * span / 2)
    return home


HOME = _build_home()
# Dots are as big as the space around them allows
SIZES = [min(7.5, 0.47 * min(math.dist(p, q) for q in HOME if q is not p)) for p in HOME]
# The angle of each dot on a circle, always moving the way a clockwise turn goes
ANGLES = [np.unwrap([_angle(circle, HOME[i]) for i in dots]) for circle, dots in enumerate(CIRCLE_DOTS)]

def _between(values, index, places, amount, lap=0.0):
    """Slide along a looping list by `amount` steps of `places` entries. Each full loop adds `lap`."""
    def at(i):
        return values[i % len(values)] + lap * (i // len(values))
    whole = math.floor(amount)
    start = index + places * whole
    return at(start) + (at(start + places) - at(start)) * (amount - whole)


def slid_angle(circle, index, amount):
    """The angle of a circle's dot after sliding it by `amount` fifths of a turn."""
    return _between(ANGLES[circle], index, 3, amount, WAY[circle] * math.tau)


def _along_face(face, index, amount):
    """Where one of a face's own dots is after the face turns by `amount` fifths.

    Neighbouring dots on a face are always joined by an arc of a circle, so the dots follow the lines.
    """
    steps = index + 2 * amount
    whole = math.floor(steps)
    here, after = (FACE_DOTS[face][i % 10] for i in (whole, whole + 1))
    circle, = STICKERS[here][1] & STICKERS[after][1]
    start = _angle(circle, HOME[here])
    span = (_angle(circle, HOME[after]) - start + math.pi) % math.tau - math.pi
    return _on_circle(circle, start + span * (steps - whole))


def moved_dots(turn):
    """Where every dot is now, and how big: two lists, in design units."""
    points, sizes = list(HOME), list(SIZES)
    if not turn:
        return points, sizes
    circle, amount = turn.circle, turn.amount
    dots = CIRCLE_DOTS[circle]
    for index, dot in enumerate(dots):
        points[dot] = _on_circle(circle, slid_angle(circle, index, amount))
        sizes[dot] = _between([SIZES[i] for i in dots], index, 3, amount)
    dots = FACE_DOTS[circle]
    for index, dot in enumerate(dots):
        points[dot] = _along_face(circle, index, amount)
        sizes[dot] = _between([SIZES[i] for i in dots], index, 1, 2 * amount)
    return points, sizes


class CirclesView:
    def __init__(self, rect):
        self.rect = rect
        self.scale = min(rect.width, rect.height) / (2 * REACH)

    def to_screen(self, point):
        return self.rect.centerx + point[0] * self.scale, self.rect.centery + point[1] * self.scale

    def to_design(self, point):
        return (point[0] - self.rect.centerx) / self.scale, (point[1] - self.rect.centery) / self.scale

    def draw(self, canvas, state, turn, selected, hover):
        def ring(circle, colour, width):
            pygame.draw.circle(canvas, colour, self.to_screen(CENTRES[circle]),
                               RADII[circle] * self.scale + width / 2, round(width))

        for circle in range(FACES):
            ring(circle, LINE, 1.5 * SS)
        if hover and hover[0] in ("circle", "centre") and hover[1] != selected:
            ring(hover[1], HOVER, 3 * SS)
        ring(selected, mix(PANEL, GOLD, 0.25), 8 * SS)
        ring(selected, GOLD, 3 * SS)
        for dot, (point, size) in enumerate(zip(*moved_dots(turn))):
            at, colour, radius = self.to_screen(point), COLOURS[state[dot]], size * self.scale
            if hover == ("sticker", dot):
                pygame.draw.circle(canvas, TEXT, at, radius + 3 * SS)
            pygame.draw.circle(canvas, mix(colour, (0, 0, 0), 0.6), at, radius + SS)
            pygame.draw.circle(canvas, colour, at, radius)

    def pick(self, point):
        """What is under the mouse: ("sticker", position), ("centre", face), ("circle", circle) or None."""
        at = self.to_design(point)
        dot = min(range(POSITIONS), key=lambda i: math.dist(HOME[i], at))
        if math.dist(HOME[dot], at) <= SIZES[dot] + 1:
            return "sticker", dot
        face = min(range(FACES), key=lambda i: math.dist(MARKS[i], at))
        if math.dist(MARKS[face], at) <= 11:
            return "centre", face
        gap, circle = min((abs(math.dist(CENTRES[c], at) - RADII[c]), c) for c in range(FACES))
        return ("circle", circle) if gap <= 6 else None

    def drag(self, hit, point):
        return None if hit[0] == "centre" else CircleDrag(self, hit, point)


class CircleDrag:
    """Follows the mouse around a circle."""

    def __init__(self, view, hit, point):
        self.view, self.start = view, view.to_design(point)
        self.dot = hit[1] if hit[0] == "sticker" else None
        self.circle = None
        if hit[0] == "circle":
            self._hold(hit[1])

    def _hold(self, circle):
        self.circle = circle
        self.last, self.dragged = _angle(circle, self.start), 0.0
        # Follow the dot that was grabbed, or the one nearest to where the line was grabbed
        index = min(range(15), key=lambda i: math.dist(HOME[CIRCLE_DOTS[circle][i]], self.start))
        home = slid_angle(circle, index, 0)
        amounts = np.linspace(-10, 10, 20 * 12 + 1)
        angles = np.array([slid_angle(circle, index, amount) - home for amount in amounts])
        self.amounts, self.angles = amounts[::WAY[circle]], angles[::WAY[circle]]    # angles must increase

    def _choose(self, at):
        """Of the dot's circles, the one that runs closest to the drag direction."""
        move = (at[0] - self.start[0], at[1] - self.start[1])

        def match(circle):
            x, y = (HOME[self.dot][k] - CENTRES[circle][k] for k in (0, 1))
            return abs(move[1] * x - move[0] * y) / math.hypot(x, y)
        return max(STICKERS[self.dot][1], key=match)

    def move(self, point):
        """Returns (circle, fifths of a turn so far), or None until the direction is clear."""
        at = self.view.to_design(point)
        if self.circle is None:
            if math.dist(at, self.start) < 4:
                return None
            self._hold(self._choose(at))
        angle = _angle(self.circle, at)
        self.dragged += (angle - self.last + math.pi) % math.tau - math.pi
        self.last = angle
        return self.circle, float(np.interp(self.dragged, self.angles, self.amounts))
