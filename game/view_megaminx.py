"""Draws the 3D megaminx, and works out what the mouse is doing to it.

The solid is a dodecahedron whose faces are 1 away from the middle. White faces the viewer,
x points right and y points up, so the faces are laid out as they are on the circles.
"""

import math

import numpy as np
import pygame

from game.rules import FACES, NEIGHBOURS, POSITIONS, STICKERS
from game.style import COLOURS, GOLD, HOVER, PLASTIC, SS, TEXT, ink, mix

DISTANCE = 6.5                        # from the camera to the middle
LIGHT = np.array([0.25, 0.6, 0.75]) / np.linalg.norm([0.25, 0.6, 0.75])
FIFTH = math.tau / 5
EDGE = (math.sqrt(5) - 1) / 2         # from the middle of a face to its sides
CUT = 0.5 * EDGE                      # from the middle of a face to the cuts between its pieces


def _build_normals():
    """The outward direction of each face."""
    def ring(z, start):
        side = math.sqrt(1 - z * z)
        angles = (math.radians(start - 72 * i) for i in range(5))
        return [(side * math.cos(a), side * math.sin(a), z) for a in angles]
    slope = 1 / math.sqrt(5)
    return np.array([(0, 0, 1), *ring(slope, 90), *ring(-slope, 54), (0, 0, -1)])


NORMALS = _build_normals()
DEPTH = float(NORMALS[0] @ NORMALS[1] + CUT * math.sqrt(0.8))   # where the plane that cuts a layer off lies


def _towards(face, other):
    """The direction on a face that points at one of its neighbours."""
    flat = NORMALS[other] - (NORMALS[other] @ NORMALS[face]) * NORMALS[face]
    return flat / np.linalg.norm(flat)


def _meet(face, one, a, two, b):
    """The point on a face that is `a` along towards one neighbour and `b` towards another."""
    u, v = _towards(face, one), _towards(face, two)
    dot = u @ v
    return NORMALS[face] + ((a - b * dot) * u + (b - a * dot) * v) / (1 - dot * dot)


def _rounded(corners, gap, radius, steps=5):
    """Shrink a flat shape by `gap` on every side and round its corners. The corners must go round in order."""
    corners = np.array(corners)
    out = []
    for i, corner in enumerate(corners):
        a, b = corners[i - 1] - corner, corners[(i + 1) % len(corners)] - corner
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        half = math.acos(np.clip(a @ b, -1, 1)) / 2
        inward = (a + b) / np.linalg.norm(a + b)
        tip = corner + inward * gap / math.sin(half)
        start, end = tip + a * radius / math.tan(half), tip + b * radius / math.tan(half)
        for t in np.linspace(0, 1, steps):
            out.append((1 - t) ** 2 * start + 2 * t * (1 - t) * tip + t * t * end)
    return np.array(out)


def _build_pieces():
    """The outline of each sticker's side of its piece, on the solid. Centres come after the 120 stickers."""
    shapes = []
    for face, around in enumerate(NEIGHBOURS):
        for i in range(5):
            here, after, later = around[i], around[(i + 1) % 5], around[(i + 2) % 5]
            shapes.append([_meet(face, here, EDGE, after, EDGE), _meet(face, here, CUT, after, EDGE),
                           _meet(face, here, CUT, after, CUT), _meet(face, here, EDGE, after, CUT)])
            shapes.append([_meet(face, here, CUT, after, EDGE), _meet(face, later, CUT, after, EDGE),
                           _meet(face, later, CUT, after, CUT), _meet(face, here, CUT, after, CUT)])
    for face, around in enumerate(NEIGHBOURS):
        shapes.append([_meet(face, around[i], CUT, around[(i + 1) % 5], CUT) for i in range(5)])
    return [np.array(shape) for shape in shapes]


def _disc(face, radius, steps=30):
    u = _towards(face, NEIGHBOURS[face][0])
    v = np.cross(NORMALS[face], u)
    return np.array([NORMALS[face] + radius * (math.cos(a) * u + math.sin(a) * v)
                     for a in np.linspace(0, math.tau, steps, endpoint=False)])


SIDES = _build_pieces()
LABELS = [_rounded(side, 0.017, 0.022) for side in SIDES[:POSITIONS]]
LABELS += [_disc(face, CUT * 0.92) for face in range(FACES)]
SIDE_FACE = [face for face, _ in STICKERS] + list(range(FACES))
PLACES = np.array([side.mean(axis=0) for side in SIDES])
# LAYERS[face] holds every side that moves when the face turns
LAYERS = [{i for i, (own, others) in enumerate(STICKERS) if face == own or face in others} | {POSITIONS + face}
          for face in range(FACES)]


def _build_wall(face):
    """The flat inside surface uncovered when a layer turns: where the cut meets the faces around it."""
    points = []
    for side in LAYERS[face]:
        if SIDE_FACE[side] != face:
            points += [p for p in SIDES[side] if abs(p @ NORMALS[face] - DEPTH) < 1e-6]
    u = _towards(face, NEIGHBOURS[face][0])
    v = np.cross(NORMALS[face], u)
    return np.array(sorted(points, key=lambda p: math.atan2(p @ v, p @ u)))


WALLS = [_build_wall(face) for face in range(FACES)]


def spin(face, amount):
    """The rotation for `amount` fifths of a turn, clockwise as seen from outside."""
    angle, (x, y, z) = -amount * FIFTH, NORMALS[face]
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


class MegaminxView:
    def __init__(self, rect):
        self.rect = rect
        self.zoom = min(rect.width, rect.height) * 0.345 * DISTANCE
        self.drawn = []          # what was drawn, back to front, for finding the mouse
        self.reset_camera()

    def reset_camera(self):
        self.yaw, self.pitch = math.radians(-9), math.radians(11)
        self._aim()

    def orbit(self, dx, dy):
        """Look from somewhere else. The megaminx itself doesn't change."""
        self.yaw += dx * 0.008 / SS
        self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.008 / SS))
        self._aim()

    def _aim(self):
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        around = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        self.look = tilt @ around                   # world to camera; the camera looks along -z
        self.eye = self.look.T @ (0, 0, DISTANCE)   # where the camera is, in the world

    def project(self, points):
        seen = np.atleast_2d(points) @ self.look.T
        size = self.zoom / (DISTANCE - seen[:, 2])
        return np.stack([self.rect.centerx + seen[:, 0] * size, self.rect.centery - seen[:, 1] * size], axis=1)

    def draw(self, canvas, state, turn, selected, hover):
        self.drawn = []
        everything, still = set(range(len(SIDES))), np.eye(3)
        lit = hover[1] if hover and hover[0] in ("circle", "centre") else None

        def part(sides, rotation):
            self._draw_part(canvas, sorted(sides), rotation, state, selected, lit, hover)

        if not turn:
            return part(everything, still)
        # A turning layer and the rest are two solids with a flat cut between them. The one on the
        # camera's side of the cut can't be hidden by the other, so it is drawn last.
        layer, rotation = LAYERS[turn.circle], spin(turn.circle, turn.amount)
        parts = [(everything - layer, still), (layer, rotation)]
        layer_in_front = NORMALS[turn.circle] @ self.eye > DEPTH
        if not layer_in_front:
            parts.reverse()
        part(*parts[0])
        # Only the far solid's side of the cut can face the camera
        wall = self.project(WALLS[turn.circle] @ (still if layer_in_front else rotation).T)
        pygame.draw.polygon(canvas, PLASTIC, wall)
        self.drawn.append((wall, None))
        part(*parts[1])

    def _draw_part(self, canvas, sides, rotation, state, selected, lit, hover):
        facings = NORMALS @ rotation.T
        seen = facings @ self.eye > 1               # the camera is in front of the face
        for side in sides:
            face = SIDE_FACE[side]
            if not seen[face]:
                continue
            shade = 0.84 + 0.16 * max(0.0, float(facings[face] @ LIGHT))
            plastic = PLASTIC
            if side in LAYERS[selected]:
                plastic = mix(PLASTIC, GOLD, 0.75)
            elif lit is not None and side in LAYERS[lit]:
                plastic = mix(PLASTIC, HOVER, 0.6)
            outline = self.project(SIDES[side] @ rotation.T)
            pygame.draw.polygon(canvas, mix((0, 0, 0), plastic, shade), outline)
            pygame.draw.polygon(canvas, PLASTIC, outline, SS)
            centre = side >= POSITIONS
            target = ("centre", face) if centre else ("sticker", side)
            self.drawn.append((outline, target))
            colour = mix((0, 0, 0), COLOURS[face if centre else state[side]], shade)
            label = self.project(LABELS[side] @ rotation.T)
            pygame.draw.polygon(canvas, colour, label)
            if hover == target:
                pygame.draw.polygon(canvas, TEXT if ink(colour)[0] == 255 else PLASTIC, label, 3 * SS)

    def pick(self, point):
        """What is under the mouse: ("sticker", position), ("centre", face) or None."""
        for outline, target in reversed(self.drawn):
            edge = np.roll(outline, -1, axis=0) - outline
            to = np.array(point) - outline
            cross = edge[:, 0] * to[:, 1] - edge[:, 1] * to[:, 0]
            if (cross >= 0).all() or (cross <= 0).all():
                return target
        return None

    def drag(self, hit, point):
        return TwistDrag(self, hit[1]) if hit[0] == "centre" else StickerDrag(self, hit[1], point)


class StickerDrag:
    """Pulls a sticker across the megaminx's surface, keeping it under the mouse."""

    STEPS = 24                                  # path points in each fifth of a turn

    def __init__(self, view, sticker, point):
        self.view, self.sticker = view, sticker
        self.start = np.array(point, dtype=float)
        self.circle, self.at, self.settled = None, 0, False
        self.paths = {circle: self._path(circle) for circle in STICKERS[sticker][1]}

    def _path(self, circle):
        """Where the sticker goes on screen, up to two fifths of a turn either way, from where it is now."""
        place, normal = PLACES[self.sticker], NORMALS[STICKERS[self.sticker][0]]
        here = self.view.project(place)[0]
        usual = self.view.zoom / DISTANCE * FIFTH / self.STEPS * 0.8
        ways = []
        for sign in (-1, 1):
            points, hidden = [np.zeros(2)], False
            for k in range(1, 2 * self.STEPS + 1):
                rotation = spin(circle, sign * k / self.STEPS)
                hidden = hidden or rotation @ normal @ self.view.eye < 1.5
                if not hidden:
                    points.append(self.view.project(rotation @ place)[0] - here)
                    continue
                if k == 1:
                    along = self.view.project(rotation @ place)[0] - here
                elif len(points) > 1:           # out of sight, or nearly: carry straight on
                    along = points[-1] - points[-2]
                points.append(points[-1] + along / np.hypot(*along) * usual)
            ways.append(points)
        return np.array(ways[0][:0:-1] + ways[1])

    def move(self, point):
        """Returns (circle, fifths of a turn so far), or None until the direction is clear."""
        move, middle = np.array(point) - self.start, 2 * self.STEPS
        if not self.settled:
            far = np.hypot(*move)
            if far < 6 * SS and self.circle is None:
                return None
            # On a tilted face both ways can look alike at first, so the choice stays open for a while
            self.settled = far > 32 * SS

            def miss(circle):
                """How far the mouse is from the path the sticker would take."""
                return np.hypot(*(self.paths[circle] - move).T).min()
            circle = min(self.paths, key=miss)
            if circle != self.circle:
                self.circle, self.at = circle, middle
        # Look for the nearest point close to the last one, because a path can come back past itself
        path = self.paths[self.circle]
        while True:
            low = max(0, self.at - 6)
            nearest = low + int(np.argmin(np.hypot(*(path[low:self.at + 7] - move).T)))
            if nearest == self.at:
                break
            self.at = nearest
        return self.circle, self._exact(path, move) / self.STEPS

    def _exact(self, path, move):
        """The nearest place on the path, between its points, so that the turn is smooth."""
        best = (math.inf, self.at)
        for k in (self.at - 1, self.at):
            if 0 <= k < len(path) - 1:
                step = path[k + 1] - path[k]
                part = float(np.clip((move - path[k]) @ step / max(step @ step, 1e-9), 0, 1))
                best = min(best, (float(np.hypot(*(path[k] + part * step - move))), k + part))
        return best[1] - 2 * self.STEPS


class TwistDrag:
    """Grabs a centre and twists its face, by moving the mouse round it."""

    def __init__(self, view, face):
        self.circle, self.last, self.dragged = face, None, 0.0
        self.centre = view.project(NORMALS[face])[0]

    def move(self, point):
        x, y = np.array(point) - self.centre
        if math.hypot(x, y) < 14 * SS:              # too close to the middle to tell the angle
            return (self.circle, self.dragged / FIFTH) if self.last is not None else None
        angle = math.atan2(y, x)
        if self.last is not None:
            self.dragged += (angle - self.last + math.pi) % math.tau - math.pi
        self.last = angle
        return self.circle, self.dragged / FIFTH
