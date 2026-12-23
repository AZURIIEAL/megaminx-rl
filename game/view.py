"""The window: the circles and the 3D megaminx side by side, drawn from the same state."""

import pygame

from game.rules import FACE_NAMES
from game.style import BACKDROP, BORDER, FACE_KEYS, GOLD, MUTED, PANEL, SS, TEXT
from game.view_circles import CirclesView
from game.view_megaminx import MegaminxView

MARGIN, HUD, FOOT = 24, 78, 74
SMALLEST, LARGEST = 520, 760          # the size of each panel, depending on the screen
KEYS = ("W  1-5  6-0  G   face", "← →  turn", "S  scramble", "Z  undo", "R  reset",
        "C  camera", "+ −  speed", "Esc  quit")
BOT_KEYS = ("M  scramble by hand", "Enter  start", "Space  pause", *KEYS[:-3], *KEYS[-2:])
HINT = "→ clockwise    ← anticlockwise    or drag either view"


def _panel_size():
    width, height = pygame.display.get_desktop_sizes()[0]
    return max(SMALLEST, min(LARGEST, (width - 3 * MARGIN - 20) // 2, height - HUD - FOOT - 90))


class View:
    def __init__(self, label, keys=KEYS, hint=HINT, side=None):
        side = side or _panel_size()
        self.label, self.keys, self.hint = label, "     ".join(keys), hint
        self.window_size = (2 * side + 3 * MARGIN, HUD + side + FOOT)
        self.window = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption("Megaminx")
        self.canvas = pygame.Surface([d * SS for d in self.window_size])
        font = lambda px, bold=False: pygame.font.SysFont("segoeui,arial", px * SS, bold=bold)
        self.small, self.medium = font(14), font(24, True)
        self.panels = [pygame.Rect((MARGIN + i * (side + MARGIN)) * SS, HUD * SS, side * SS, side * SS)
                       for i in (0, 1)]
        self.foot = (HUD + side) * SS
        self.button = pygame.Rect(0, 0, 160 * SS, 36 * SS)
        self.button.midright = (self.panels[1].right - 80 * SS, 40 * SS)
        self.circles, self.solid = CirclesView(self.panels[0]), MegaminxView(self.panels[1])

    @staticmethod
    def scaled(point):
        """From window pixels to canvas pixels."""
        return point[0] * SS, point[1] * SS

    def view_at(self, point):
        """The view under a window position, or None."""
        for panel, view in zip(self.panels, (self.circles, self.solid)):
            if panel.collidepoint(self.scaled(point)):
                return view
        return None

    def on_button(self, point):
        return self.button.collidepoint(self.scaled(point))

    def _text(self, font, text, color, **anchor):
        image = font.render(text, True, color)
        self.canvas.blit(image, image.get_rect(**anchor))

    def draw(self, game, turn, selected, hover, speed, status, button=None):
        self.canvas.fill(BACKDROP)
        left, right, middle = self.panels[0].left, self.panels[1].right, 40 * SS
        self._text(self.medium, "MEGAMINX", TEXT, midleft=(left, middle - 11 * SS))
        self._text(self.small, f"{self.label}  ·  {speed:g} turns/s", MUTED, midleft=(left, middle + 15 * SS))
        self._text(self.medium, status, GOLD, center=(self.canvas.get_width() // 2, middle))
        self._text(self.small, "MOVES", MUTED, midright=(right, middle - 17 * SS))
        self._text(self.medium, str(game.moves), TEXT, midright=(right, middle + 9 * SS))

        if button:
            pygame.draw.rect(self.canvas, PANEL, self.button, border_radius=10 * SS)
            pygame.draw.rect(self.canvas, BORDER, self.button, SS, border_radius=10 * SS)
            self._text(self.small, button, TEXT, center=self.button.center)

        for panel, view in zip(self.panels, (self.circles, self.solid)):
            pygame.draw.rect(self.canvas, PANEL, panel, border_radius=18 * SS)
            view.draw(self.canvas, game.state, turn, selected, hover)

        self._text(self.small, f"Selected: {FACE_NAMES[selected]} ({FACE_KEYS[selected]})",
                   GOLD, midleft=(left, self.foot + 22 * SS))
        self._text(self.small, self.hint, MUTED, midright=(right, self.foot + 22 * SS))
        self._text(self.small, self.keys, MUTED, midleft=(left, self.foot + 50 * SS))
        pygame.transform.smoothscale(self.canvas, self.window_size, self.window)
        pygame.display.flip()
