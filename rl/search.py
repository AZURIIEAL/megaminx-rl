"""Beam search: solve a megaminx by keeping many promising positions open at once.

    python -m rl.search                             score it on a range of scrambles
    python -m rl.search --lengths 70 --width 65536  full scrambles, with a wide search
    python -m game.play --player ai                 watch it solve them
"""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from game.play import THINKING
from game.rules import ACTIONS as TURNS
from game.rules import POSITIONS
from game.rules import TURNS as CIRCLE_TURNS
from rl.env import ACTIONS, Batch
from rl.live import MAIN_RUN, load_network
from rl.network import guess

WIDTHS = (4096, 32768)      # the player searches quickly first, then harder if that fails
MAX_TURNS = 300


@torch.no_grad()
def beam_search(network, batch, state, width=4096, max_turns=MAX_TURNS, stop=None, record=None):
    """Returns the actions that solve one megaminx (120 colours), or None if it finds no solution.

    `stop` can be a threading.Event that ends the search early. `record` can be a list. It gets one entry
    per turn, for the diagrams: how many positions were reached, the best score and the positions kept.
    """
    beam = torch.as_tensor(state, dtype=torch.uint8, device=batch.device)[None]
    if batch.solved(beam)[0]:
        return []
    keys = torch.randint(-2**62, 2**62, (POSITIONS,), device=batch.device, generator=batch.random)

    def fingerprint(states):
        return torch.cat([(part.long() * keys).sum(-1) for part in states.split(65536)])

    goal = fingerprint(batch.goal[None])
    seen, steps = fingerprint(beam), []
    for _ in range(max_turns):
        if stop and stop.is_set():
            return None
        scores = guess(network, beam).flatten()                 # every position's 24 turns, in one go
        # The same position is often reached in several ways, so look at more than will be kept
        picks = scores.topk(min(4 * width, len(scores)), largest=False).indices
        children = batch.step(beam[picks // ACTIONS], picks % ACTIONS)
        prints = fingerprint(children)
        solved = (prints == goal).nonzero()
        if len(solved):
            return _trace(steps, picks[solved[0, 0]].item())
        # Keep the first, best-scoring copy of each, and drop those kept at an earlier turn
        ordered, order = prints.sort(stable=True)
        new = torch.ones_like(ordered, dtype=torch.bool)
        new[1:] = ordered[1:] != ordered[:-1]
        new &= ~torch.isin(ordered, seen)
        kept = order[new].sort().values[:width]
        if not len(kept):
            return None
        if record is not None:
            record.append((len(scores), scores[picks[kept[0]]].item(), children[kept]))
        beam, picks = children[kept], picks[kept]
        seen = torch.cat([seen, prints[kept]])
        steps.append(picks)
    return None


def _trace(steps, pick):
    """Follow a solved position back to the start. Pick = parent's place in the beam * 24 + action."""
    actions = [pick % ACTIONS]
    for picks in reversed(steps):
        pick = picks[pick // ACTIONS].item()
        actions.append(pick % ACTIONS)
    return actions[::-1]


class SearchPlayer:
    """A player for game.play: finds a whole solution, then plays it one turn at a time."""

    def __init__(self, run=MAIN_RUN, widths=WIDTHS):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.network, _ = load_network(run, self.device)
        self.batch, self.widths = Batch(self.device), widths
        self.worker = ThreadPoolExecutor(1)     # searching happens here, so the window stays smooth
        self.state, self.search, self.plan, self.stop = None, None, [], threading.Event()

    def _search(self, state, stop):
        for width in self.widths:
            plan = beam_search(self.network, self.batch, state, width, stop=stop)
            if plan is not None:
                return plan
        return None

    def __call__(self, game):
        """The next (circle, direction), THINKING while it searches, or None if it can't solve it."""
        if self.plan and game.state == self.state:
            return self._play(game)
        if self.search is None or game.state != self.state:
            self.close()                        # the player moved on, so drop the old search
            self.state, self.stop = list(game.state), threading.Event()
            self.search = self.worker.submit(self._search, self.state, self.stop)
        if not self.search.done():
            return THINKING
        self.plan, self.search = self.search.result() or [], None
        return self._play(game) if self.plan else None

    def close(self):
        """End any search that is still going."""
        self.stop.set()

    def _play(self, game):
        circle, direction = TURNS[self.plan.pop(0)]
        self.state = [game.state[i] for i in CIRCLE_TURNS[circle][direction]]     # what it should see next
        return circle, direction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--width", type=int, default=WIDTHS[0], help="positions kept open at each turn")
    parser.add_argument("--count", type=int, default=20, help="scrambles per length")
    parser.add_argument("--lengths", type=int, nargs="+", default=[15, 20, 25, 30, 35, 40, 50, 70])
    parser.add_argument("--seed", type=int, default=999, help="the same seed gives the same scrambles")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, _ = load_network(args.run, device)
    print("Scramble   Solved   Average turns   Seconds each")
    for length in args.lengths:
        batch = Batch(device, args.seed)        # so that each length can also be run on its own
        states = batch.scrambled(torch.full((args.count,), length, device=batch.device))
        start = time.perf_counter()
        plans = [beam_search(network, batch, state, args.width) for state in states]
        taken = (time.perf_counter() - start) / args.count
        won = [len(plan) for plan in plans if plan is not None]
        average = sum(won) / len(won) if won else 0.0
        print(f"{length:>8} {len(won) / args.count:>8.0%} {average:>15.1f} {taken:>14.2f}", flush=True)


if __name__ == "__main__":
    main()
