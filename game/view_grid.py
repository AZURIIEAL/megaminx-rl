"""Draws many small megaminxes at once, with a training panel beside them."""

import math

import numpy as np
import pygame

from game.rules import FACES, POSITIONS, STICKERS
from game.style import BACKDROP, BORDER, COLOURS, GOLD, MUTED, PANEL, SS, TEXT, mix
from game.view_circles import HOME
from game.view_megaminx import LABELS, NORMALS, SIDES

WINDOW = (1192, 712)
COLUMNS, TILE = 10, 60
LEFT, TOP, SIDE = 92, 88, 24
WON, LOST = (62, 207, 122), (214, 72, 84)


def _small_faces():
    """The outline of each sticker that can be seen from straight in front of white, as (position, corners)."""
    look = np.array([[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)], [0, math.sin(0.2), math.cos(0.2)]])
    faces = []
    for i, side in enumerate(SIDES[:POSITIONS]):
        if (look @ NORMALS[STICKERS[i][0]])[2] > 0.05:
            shrunk = side.mean(axis=0) + (side - side.mean(axis=0)) * 0.84
            faces.append((i, [(x, -y) for x, y, _ in shrunk @ look.T]))
    centres = [(face, [(x, -y) for x, y, _ in LABELS[POSITIONS + face][::3] @ look.T])
               for face in range(FACES) if (look @ NORMALS[face])[2] > 0.05]
    return faces, centres


FACES_SEEN, CENTRES_SEEN = _small_faces()


class GridView:
    """`cells` are (state, result, caption); result is "won", "lost" or None while it's being solved."""

    def __init__(self):
        self.window = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption("Megaminx training")
        self.canvas = pygame.Surface([d * SS for d in WINDOW])
        font = lambda px, bold=False: pygame.font.SysFont("segoeui,arial", px * SS, bold=bold)
        self.tiny, self.caption, self.small, self.medium = font(10), font(10, True), font(14), font(24, True)
        self.circles = False
        self._drawn = {}     # what each tile shows now, so only tiles that changed are redrawn
        self._frame = None
        self.tiles = pygame.Surface((COLUMNS * TILE * SS, COLUMNS * TILE * SS))
        self.tiles.fill(BACKDROP)

    def redraw(self):
        """Something else used the window, so draw everything next time."""
        self._frame = None

    def cell_at(self, point):
        column, row = (point[0] - LEFT) // TILE, (point[1] - TOP) // TILE
        return row * COLUMNS + column if 0 <= column < COLUMNS and 0 <= row < COLUMNS else None

    def _text(self, font, text, colour, surface=None, **anchor):
        image = font.render(text, True, colour)
        (surface or self.canvas).blit(image, image.get_rect(**anchor))

    def _draw_tile(self, index, state, result, caption):
        row, column = divmod(index, COLUMNS)
        box = pygame.Rect(column * TILE * SS, row * TILE * SS, TILE * SS, TILE * SS)
        self.tiles.fill(BACKDROP, box)
        tile = box.inflate(-4 * SS, -4 * SS)
        edge = {"won": WON, "lost": LOST}.get(result)
        pygame.draw.rect(self.tiles, mix(PANEL, edge, 0.22) if edge else PANEL, tile, border_radius=7 * SS)
        if edge:
            pygame.draw.rect(self.tiles, edge, tile, 2 * SS, border_radius=7 * SS)
        x, y = tile.centerx, tile.top + 21 * SS
        if self.circles:
            size = 0.082 * SS
            for dot, (dx, dy) in enumerate(HOME):
                at = x + dx * size, y + dy * size
                pygame.draw.circle(self.tiles, COLOURS[state[dot]], at, SS)
        else:
            size = 15.5 * SS
            shapes = [(state[i], corners) for i, corners in FACES_SEEN] + CENTRES_SEEN
            for colour, corners in shapes:
                pygame.draw.polygon(self.tiles, COLOURS[colour], [(x + px * size, y + py * size) for px, py in corners])
        self._text(self.caption, caption, TEXT if edge else MUTED, self.tiles, center=(x, tile.bottom - 9 * SS))

    def draw(self, cells, rows, stats, message, speed, shown=True):
        """`rows` holds the scramble length of each row of ten."""
        changed = False
        if shown:
            for index, cell in enumerate(cells):
                key = (tuple(cell[0]), cell[1], cell[2], self.circles)
                if self._drawn.get(index) != key:
                    self._drawn[index], changed = key, True
                    self._draw_tile(index, *cell)
        frame = (tuple(rows), repr(stats), message, speed, shown, self.circles)
        if not changed and frame == self._frame:
            return
        self._frame = frame

        self.canvas.fill(BACKDROP)
        self._text(self.medium, "MEGAMINXES IN TRAINING", TEXT, midleft=(SIDE * SS, 30 * SS))
        self._text(self.small, message, GOLD, midleft=(SIDE * SS, 60 * SS))
        if shown and cells:
            self.canvas.blit(self.tiles, (LEFT * SS, TOP * SS))
            for row, length in enumerate(rows):
                y = (TOP + (row + 0.5) * TILE) * SS
                self._text(self.small, str(length), TEXT, midright=((LEFT - 10) * SS, y - 7 * SS))
                self._text(self.tiny, "turn mix" if length == 1 else "turns mix", MUTED,
                           midright=((LEFT - 10) * SS, y + 9 * SS))
        else:
            middle = (LEFT + COLUMNS * TILE / 2) * SS, WINDOW[1] / 2 * SS
            self._text(self.medium, "View is off" if cells else "Waiting for training", MUTED, center=middle)
            if cells:
                self._text(self.small, "Training carries on. Press V to show them.", MUTED,
                           center=(middle[0], middle[1] + 34 * SS))
        self._draw_panel(stats, speed)
        pygame.transform.smoothscale(self.canvas, WINDOW, self.window)
        pygame.display.flip()

    def _draw_panel(self, stats, speed):
        left = LEFT + COLUMNS * TILE + SIDE
        box = pygame.Rect(left * SS, TOP * SS, (WINDOW[0] - left - SIDE) * SS, COLUMNS * TILE * SS)
        pygame.draw.rect(self.canvas, PANEL, box, border_radius=18 * SS)
        x, right, y = box.left + 24 * SS, box.right - 24 * SS, box.top + 22 * SS
        if stats:
            y = self._draw_stats(stats, x, right, y)
        keys = ("Click one  see it large", "C  solids or circles", "V  view off or on",
                f"+ −  speed ({speed:g} turns/s)", "Esc  close (training carries on)")
        for i, line in enumerate(reversed(keys)):
            self._text(self.small, line, MUTED, midleft=(x, box.bottom - (24 + i * 21) * SS))

    def _draw_stats(self, stats, x, right, y):
        self._text(self.small, f"Run '{stats['run']}': {stats['status']}", MUTED, topleft=(x, y))
        minutes = stats["minutes"]
        done, title = stats["seconds"] / 60 / minutes, f"Step {stats['step']:,}"
        self._text(self.medium, title, TEXT, topleft=(x, y + 20 * SS))
        self._meter(x, right, y + 62 * SS, done, GOLD)
        clock = "{}:{:02d}".format(*divmod(int(stats["seconds"]), 60)) + f" of {minutes:g}:00"
        rows = (("Training time", clock), ("Positions trained on", f"{stats['positions'] / 1e6:,.0f} million"),
                ("Loss", "-" if stats["loss"] is None else f"{stats['loss']:.4f}"))
        for i, (name, value) in enumerate(rows):
            at = y + (88 + i * 25) * SS
            self._text(self.small, name, MUTED, midleft=(x, at))
            self._text(self.small, value, TEXT, midright=(right, at))
        y += 172 * SS
        self._text(self.small, "Solved in the last test, by scramble length", TEXT, topleft=(x, y))
        for i, (length, share, _) in enumerate(stats["exam"]):
            at = y + (38 + i * 22) * SS
            self._text(self.small, str(length), MUTED, midright=(x + 20 * SS, at))
            self._meter(x + 34 * SS, right - 54 * SS, at - 3 * SS, share, WON)
            self._text(self.small, f"{share:.0%}", TEXT, midright=(right, at))
        if not stats["exam"]:
            self._text(self.small, "No test yet", MUTED, topleft=(x, y + 28 * SS))
        return y

    def _meter(self, left, right, top, share, colour):
        bar = pygame.Rect(left, top, right - left, 6 * SS)
        pygame.draw.rect(self.canvas, mix(PANEL, BORDER, 0.6), bar, border_radius=3 * SS)
        bar.width = int(bar.width * min(1.0, share))
        if bar.width:
            pygame.draw.rect(self.canvas, colour, bar, border_radius=3 * SS)
