"""The networks. Each takes (B, 120) colours and returns (B, 24) scores, one for each action.

A score says about how many turns would be left after taking that action, in tens of turns.
`guess` gives the same thing in turns.

circles: a CNN whose filters slide around the twelve circles (the main network)
mlp:     plain fully connected layers that know nothing about circles (the baseline)
"""

import torch
from torch import nn
from torch.nn import functional as F

from game.rules import ACTIONS as TURNS
from game.rules import CIRCLE_DOTS, FACES, NEIGHBOURS, POSITIONS, STICKER_AT

ACTIONS = len(TURNS)
UNIT = 10.0      # turns in one unit of a network's output


def _neighbours():
    """The dots before and after each dot, on each of its two circles: two (120, 2) tables.

    An edge dot is only on one circle. In place of a second one, it sees the other half of its own piece,
    which no circle would show it.
    """
    before, after = torch.zeros(2, POSITIONS, 2, dtype=torch.long)

    def around(circle, dot):
        dots = CIRCLE_DOTS[circle]
        i = dots.index(dot)
        return dots[i - 1], dots[(i + 1) % 15]
    for face, sides in enumerate(NEIGHBOURS):
        for i in range(5):
            corner, edge = face * 10 + 2 * i, face * 10 + 2 * i + 1
            here, there = sides[i], sides[(i + 1) % 5]
            before[corner, 0], after[corner, 0] = around(here, corner)
            before[corner, 1], after[corner, 1] = around(there, corner)
            before[edge, 0], after[edge, 0] = around(there, edge)
            before[edge, 1] = after[edge, 1] = STICKER_AT[there, frozenset((face,))]
    return before, after


class CircleBlock(nn.Module):
    """Slides 3-wide filters around every circle, then lets each dot merge what its circles found.

    This is an ordinary circular convolution, computed in a faster order: the filters' three
    columns are applied to every dot once, then each dot adds up the results around it.
    """

    def __init__(self, channels):
        super().__init__()
        self.filters = nn.Linear(channels, 3 * channels)
        self.merge = nn.Linear(2 * channels, channels)
        before, after = _neighbours()
        self.register_buffer("before", before.flatten(), persistent=False)
        self.register_buffer("after", after.flatten(), persistent=False)

    def slide(self, x):
        """(B, 120, C) -> (B, 120, 2, C): the filters' output for each dot, on each of its circles."""
        batch, dots, channels = x.shape
        from_before, own, from_after = self.filters(x).chunk(3, dim=2)
        around = from_before.index_select(1, self.before) + from_after.index_select(1, self.after)
        return around.view(batch, dots, 2, channels) + own[:, :, None]

    def forward(self, x):
        return x + F.relu(self.merge(F.relu(self.slide(x)).flatten(2)))


class WideBlock(nn.Module):
    """Two fully connected layers with a shortcut round them."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))

    def forward(self, x):
        return F.relu(x + self.net(x))


class CircleCNN(nn.Module):
    def __init__(self, channels=32, blocks=3, hidden=1024, wide=2):
        super().__init__()
        self.colour = nn.Embedding(FACES, channels)                 # the same as one-hot, then a linear layer
        self.position = nn.Parameter(torch.randn(POSITIONS, channels) * 0.1)
        self.blocks = nn.Sequential(*[CircleBlock(channels) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(channels), nn.Flatten(),
                                  nn.Linear(POSITIONS * channels, hidden), nn.ReLU(),
                                  *[WideBlock(hidden) for _ in range(wide)], nn.Linear(hidden, ACTIONS))

    def forward(self, states):
        return self.head(self.blocks(self.colour(states.int()) + self.position))


class MLP(nn.Module):
    def __init__(self, first=2048, width=512, blocks=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(POSITIONS * FACES, first), nn.ReLU(), nn.Linear(first, width), nn.ReLU(),
                                 *[WideBlock(width) for _ in range(blocks)], nn.Linear(width, ACTIONS))

    def forward(self, states):
        return self.net(F.one_hot(states.long(), FACES).flatten(1).float())


NETWORKS = {"circles": CircleCNN, "mlp": MLP}


def build(name):
    return NETWORKS[name]()


def guess(network, states, chunk=8192):
    """Estimated turns left after each of the 24 actions: (B, 24). Doesn't learn from it."""
    device = states.device.type
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        return torch.cat([network(part).float() for part in states.split(chunk)]) * UNIT
