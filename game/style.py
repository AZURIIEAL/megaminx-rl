"""What both views share: colours, sizes and the turn in progress."""

from dataclasses import dataclass

# Everything is drawn at double size and shrunk, which smooths the edges.
SS = 2

BACKDROP, PANEL, PLASTIC = (22, 24, 31), (35, 38, 47), (12, 13, 17)
LINE, TEXT, MUTED = (98, 108, 134), (238, 241, 248), (146, 153, 170)
BORDER = (84, 90, 108)
GOLD, HOVER = (255, 205, 96), (150, 190, 255)

# In the order of game.rules.FACE_NAMES
COLOURS = ((255, 255, 255), (255, 208, 24), (46, 104, 250), (238, 44, 58), (18, 158, 82), (148, 76, 255),
           (162, 236, 50), (255, 142, 192), (246, 226, 166), (112, 206, 255), (255, 136, 28), (152, 157, 168))

# The key that selects each face
FACE_KEYS = "W1234567890G"


@dataclass
class Turn:
    """A turn in progress. Both views draw it, which is what keeps them together."""
    circle: int
    amount: float = 0.0  # in fifths of a turn; above 0 is clockwise


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def ink(colour):
    """Dark or white, whichever is readable on this colour."""
    r, g, b = colour
    return (20, 24, 36) if 0.3 * r + 0.59 * g + 0.11 * b > 120 else (255, 255, 255)
