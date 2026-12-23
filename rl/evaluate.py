"""Score a trained network without search: it always takes the turn it likes best.

    python -m rl.evaluate
    python -m rl.evaluate --run mlp --max-turns 20 --count 2000
"""

import argparse

import torch

from rl.env import Batch
from rl.live import MAIN_RUN, load_network
from rl.network import guess

LONGEST = 28    # without search nothing longer gets solved, so there is no point in testing it


def best_actions(network, batch, states):
    """The turn with the lowest score, for each megaminx, and that score. A turn that solves it always wins."""
    scores = guess(network, states).masked_fill(batch.solved(batch.expand(states)), -torch.inf)
    best = scores.min(1)
    return best.indices, best.values.clamp(min=0) + 1


def move_limit(length):
    """How many turns one gets before it counts as failed."""
    return 2 * length + 4


def solve(network, batch, states, limit):
    """Returns how many turns each one took, or -1 if it wasn't solved within the limit."""
    taken = torch.where(batch.solved(states), 0, -1)
    for turn in range(1, limit + 1):
        left = (taken < 0).nonzero().squeeze(1)
        if not len(left):
            break
        moved = batch.step(states[left], best_actions(network, batch, states[left])[0])
        states = states.index_copy(0, left, moved)
        taken[left[batch.solved(moved)]] = turn
    return taken


def exam_lengths(max_turns):
    """Up to 10 scramble lengths, spread evenly."""
    longest = min(max_turns, LONGEST)
    rows = min(10, longest)
    return [round(1 + i * (longest - 1) / max(1, rows - 1)) for i in range(rows)]


def exam(network, max_turns, count, device, seed=12345):
    """[(scramble length, share solved, average turns)] on the same scrambles every time."""
    batch, results = Batch(device, seed), []
    for length in exam_lengths(max_turns):
        states = batch.scrambled(torch.full((count,), length, device=batch.device))
        taken = solve(network, batch, states, move_limit(length))
        won = taken[taken >= 0].float()
        results.append((length, len(won) / count, won.mean().item() if len(won) else 0.0))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--max-turns", type=int, help="longest scramble (default: what it trained on, up to 28)")
    parser.add_argument("--count", type=int, default=1000, help="scrambles per length")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, saved = load_network(args.run, device)
    print(f"Run '{args.run}' ({saved['net']}) after {saved['stats']['step']:,} steps")
    print("Scramble   Solved   Average turns")
    for length, share, turns in exam(network, args.max_turns or saved["stats"]["max_turns"], args.count, device, 999):
        print(f"{length:>8} {share:>8.1%} {turns:>15.1f}")


if __name__ == "__main__":
    main()
