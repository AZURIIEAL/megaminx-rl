"""Look inside the trained circle CNN, five ways, and explain it for a beginner.

    python -m rl.look_inside                       the main run
    python -m rl.look_inside --run other           another circle CNN
    python -m rl.look_inside --fresh               redo the experiments even if saved results exist
    python -m rl.look_inside --out docs/look_inside.html   update the copy linked from the README

Writes models/<run>/look_inside.html (open it in a browser). The slow part, solving thousands
of scrambles, is saved next to it, so later runs only redraw the page (with rl/brain_page.py).

1. Read the weights      what each filter in block 1 adds for every colour
2. Activation maps       feed in one real position, show where each filter fires
3. What excites it most  score many positions, keep the ones where each filter fires hardest
4. Switch it off         silence one filter at a time and count the scrambles it no longer solves
5. Check its guesses     compare them with the true number of turns
"""

import argparse
import time

import numpy as np
import torch

from game.rules import FACES, NEIGHBOURS, POSITIONS
from rl.env import Batch
from rl.evaluate import best_actions, move_limit, solve
from rl.live import MAIN_RUN, folder, load_network
from rl.network import CircleCNN, _neighbours

FILTERS, BLOCKS = 32, 3
GROUPS = [1, 2, 4, 8, 16, 24, 32]   # how many filters to switch off together
LONGEST = 60                          # the longest scramble it trained on
TEST_LENGTHS = [8, 10, 12, 14, 16]     # scrambles for the switch-off test: neither always solved nor never

# Every place a filter can sit: a dot, on one of its two sides. For each: (circle, dot before, dot after).
# An edge dot is on one circle only, so its second side is the other half of its piece, and has no circle.
PLACES = []
for _dot, (_before, _after) in enumerate(zip(*(table.tolist() for table in _neighbours()))):
    _face, _k = divmod(_dot, 10)
    _here, _there = NEIGHBOURS[_face][_k // 2], NEIGHBOURS[_face][(_k // 2 + 1) % 5]
    _circles = (_there, None) if _k % 2 else (_here, _there)
    PLACES.append(list(zip(_circles, _before, _after)))


def hear(network, block, store):
    """Keep what a block's filters output, after ReLU, every time the network runs."""
    def hook(module, inputs):
        store.append(inputs[0].unflatten(2, (2, FILTERS)))          # (positions, 120, 2 sides, filters)
    return network.blocks[block].merge.register_forward_pre_hook(hook)


def switch_off(network, block, which):
    """Make the filters in the list `which` output 0 everywhere, as if they had been cut out."""
    def hook(module, inputs):
        out = inputs[0].clone()
        out[:, :, which + [f + FILTERS for f in which]] = 0
        return (out,)
    return network.blocks[block].merge.register_forward_pre_hook(hook)


@torch.no_grad()
def read_weights(network):
    """What block 1's filters add for each colour, and for each place.

    A dot enters block 1 as its colour's 32 numbers plus its place's 32 numbers, and a filter
    multiplies and adds those. So a filter is exactly: a number for each colour in each of its 3 slots,
    plus a number for each place. The average over colours is moved into the place's number.
    """
    parts = network.blocks[0].filters
    weights = parts.weight.float().view(3, FILTERS, FILTERS)                 # slot, filter, input
    colours = torch.einsum("sfc,kc->fsk", weights, network.colour.weight.float())
    position = torch.einsum("sfc,dc->fsd", weights, network.position.float())
    bias = parts.bias.float().view(3, FILTERS).sum(0)
    average = colours.mean(2, keepdim=True)
    colours, base = colours - average, bias + average.sum((1, 2))
    places = torch.empty(FILTERS, POSITIONS, 2, device=bias.device)
    for dot, options in enumerate(PLACES):
        for side, (_, before, after) in enumerate(options):
            places[:, dot, side] = base + position[:, 0, before] + position[:, 1, dot] + position[:, 2, after]
    return colours.cpu().numpy(), places.cpu().numpy()


@torch.no_grad()
def peaks(network, states, block):
    """For every position and filter: the strongest firing, and the place (dot * 2 + side) it came from.

    Also the share of places where each filter fires at all.
    """
    found, values, where, firing = [], [], [], []
    handle = hear(network, block, found)
    for part in states.split(1024):
        with torch.autocast(part.device.type, torch.bfloat16, enabled=part.device.type == "cuda"):
            network(part)
        out = found.pop().float().flatten(1, 2)
        value, at = out.max(1)
        firing.append((out > 0).float().mean(1).cpu())
        values.append(value.cpu())
        where.append(at.cpu())
    handle.remove()
    return torch.cat(values).numpy(), torch.cat(where).numpy(), torch.cat(firing).mean(0).numpy()


def turns_left(network, batch, states):
    """The network's guess for each position: one more than its best score for a turn, or 0 if it's solved."""
    return best_actions(network, batch, states)[1].masked_fill(batch.solved(states), 0.0)


def solved_each(network, batch, tests):
    """Which of the test scrambles the network solves with its single best turn each time."""
    return torch.cat([solve(network, batch, states, move_limit(length)) >= 0 for length, states in tests]).cpu().numpy()


def true_distances(batch, limit):
    """Every position up to `limit` turns from solved, found by trying every turn. One tensor per distance."""
    keys = torch.randint(-2**62, 2**62, (POSITIONS,), device=batch.device, generator=batch.random)
    layers, seen = [batch.goal[None]], (batch.goal.long() * keys).sum(-1, keepdim=True)
    for _ in range(limit):
        children = batch.expand(layers[-1]).flatten(0, 1)
        prints, order = (children.long() * keys).sum(-1).sort(stable=True)
        new = torch.ones_like(prints, dtype=torch.bool)
        new[1:] = prints[1:] != prints[:-1]
        new &= ~torch.isin(prints, seen)
        layers.append(children[order[new]])
        seen = torch.cat([seen, prints[new]])
    return layers


def experiments(network, device, count):
    """The slow part. Everything it returns is a NumPy array, so it can be saved."""
    batch, data = Batch(device, 4242), {}
    data["colours"], data["places"] = read_weights(network)

    print("Scoring 20,000 scrambles and recording every filter...")
    lengths = torch.randint(1, LONGEST + 1, (20_000,), device=device, generator=batch.random)
    states = batch.scrambled(lengths)
    data["states"] = states.cpu().numpy()
    for block in (0, BLOCKS - 1):
        data[f"peak{block}"], data[f"where{block}"], data[f"firing{block}"] = peaks(network, states, block)

    print("Checking its guesses...")
    true = [turns_left(network, batch, layer) for layer in true_distances(batch, 4)]
    data["true_mean"] = np.array([guess.mean().item() for guess in true])
    data["true_near"] = np.array([((guess - n).abs() < 1).float().mean().item() for n, guess in enumerate(true)])
    data["true_count"] = np.array([len(guess) for guess in true])
    guesses = [turns_left(network, batch, batch.scrambled(torch.full((2000,), n, device=device))) for n in range(1, 71)]
    data["guess_mean"] = np.array([g.mean().item() for g in guesses])
    data["guess_low"] = np.array([g.quantile(0.1).item() for g in guesses])
    data["guess_high"] = np.array([g.quantile(0.9).item() for g in guesses])

    tests = [(n, batch.scrambled(torch.full((count,), n, device=device))) for n in TEST_LENGTHS]
    data["solved"] = solved_each(network, batch, tests)
    print(f"Solving {len(data['solved']):,} test scrambles: {data['solved'].mean():.1%} with every filter on")
    sample = torch.cat([states for _, states in tests])
    normal = turns_left(network, batch, sample)

    def without(block, which):
        """(which test scrambles are solved, how far the guess moves on average) with some filters off."""
        handle = switch_off(network, block, which)
        result = solved_each(network, batch, tests), (turns_left(network, batch, sample) - normal).abs().mean().item()
        handle.remove()
        return result

    off = []
    for which in range(FILTERS):
        print(f"\rSwitching off filter {which + 1}/{FILTERS}...", end="", flush=True)
        off.append(without(0, [which]))
    print("\nSwitching off groups of filters...")
    data["off"], data["moved"] = np.array([o for o, _ in off]), np.array([m for _, m in off])
    orders = [np.random.default_rng(seed).permutation(FILTERS).tolist() for seed in range(3)]
    data["group_solved"] = np.array([[without(0, order[:size])[0].mean() for order in orders] for size in GROUPS])
    every = list(range(FILTERS))
    data["block_solved"] = np.array([without(block, every)[0].mean() for block in range(BLOCKS)])
    handles = [switch_off(network, block, every) for block in range(1, BLOCKS)]
    data["none_solved"] = np.array(without(0, every)[0].mean())
    for handle in handles:
        handle.remove()
    return data


def main():
    from rl.brain_page import page

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--count", type=int, default=400, help="test scrambles per length")
    parser.add_argument("--fresh", action="store_true", help="redo the experiments even if saved results exist")
    parser.add_argument("--out", help="where to write the page (default: next to the model)")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count must be at least 2")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, saved = load_network(args.run, device)
    if not isinstance(network, CircleCNN):
        parser.error(f"run '{args.run}' isn't a circle CNN, so it has no filters to look at")
    steps = saved["stats"]["step"]
    cache = folder(args.run) / f"look_inside_{steps}_{args.count}.npz"
    if cache.exists() and not args.fresh:
        data = dict(np.load(cache))
    else:
        started = time.monotonic()
        data = experiments(network, device, args.count)
        np.savez_compressed(cache, **data)
        print(f"Took {time.monotonic() - started:.0f} seconds. Saved, so next time only the page is redrawn.")
    out = args.out or folder(args.run) / "look_inside.html"
    with open(out, "w", encoding="utf-8", newline="\n") as file:
        file.write(page(network, data, args.run, steps))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
