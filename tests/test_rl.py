import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import sys
import time

import pygame
import pytest
import torch
from torch.nn import functional as F

import rl.live
import rl.search
import rl.train
import rl.tune
from game.play import THINKING, Session
from game.rules import ACTIONS, CIRCLE_DOTS, STICKERS, MegaminxGame
from game.view import View
from rl.brain_page import page
from rl.env import Batch
from rl.evaluate import best_actions, exam, solve
from rl.look_inside import BLOCKS, FILTERS, GROUPS, PLACES, TEST_LENGTHS, experiments, hear, read_weights
from rl.network import NETWORKS, UNIT, CircleBlock, CircleCNN, build, guess
from rl.search import beam_search
from rl.train import targets
from rl.tune import GeneticAlgorithm, Study

torch.set_num_threads(4)


class Oracle(torch.nn.Module):
    """Knows the true distance of everything up to 3 turns from solved, and says 9 for the rest."""

    def __init__(self):
        super().__init__()
        self.batch = Batch("cpu")
        self.keys = torch.randint(-2**62, 2**62, (120,), generator=torch.Generator().manual_seed(0))
        layer = self.batch.goal[None]
        known, distances = [self.prints(layer)], [torch.zeros(1)]
        for distance in (1.0, 2.0, 3.0):
            children = self.batch.expand(layer).flatten(0, 1)
            prints = self.prints(children)
            new = ~torch.isin(prints, torch.cat(known))
            children, prints = children[new], prints[new]
            _, first = prints.unique(return_inverse=True)
            keep = torch.zeros(int(first.max()) + 1, dtype=torch.long).scatter_(0, first, torch.arange(len(first)))
            layer = children[keep]
            known.append(prints[keep])
            distances.append(torch.full((len(keep),), distance))
        self.known, order = torch.cat(known).sort()
        self.distances = torch.cat(distances)[order]

    def prints(self, states):
        return (states.long() * self.keys).sum(-1)

    def distance(self, states):
        prints = self.prints(states)
        at = torch.searchsorted(self.known, prints).clamp(max=len(self.known) - 1)
        return torch.where(self.known[at] == prints, self.distances[at], 9.0)

    def forward(self, states):
        return self.distance(self.batch.expand(states)) / UNIT


@pytest.fixture(scope="module")
def oracle():
    return Oracle()


def test_batches_match_the_game():
    batch = Batch("cpu", seed=0)
    states, games = batch.goal.repeat(30, 1), [MegaminxGame() for _ in range(30)]
    for _ in range(15):
        actions = torch.randint(24, (30,))
        assert (batch.expand(states)[torch.arange(30), actions] == batch.step(states, actions)).all()
        states = batch.step(states, actions)
        for game, action in zip(games, actions.tolist()):
            game.step(action)
    assert states.tolist() == [game.state for game in games]
    assert all((a ^ 1) == ACTIONS.index((circle, 1 - direction)) for a, (circle, direction) in enumerate(ACTIONS))


def test_scramble_lengths(oracle):
    batch = Batch("cpu", seed=0)
    for length in (0, 1, 2, 3):
        assert oracle.distance(batch.scrambled(torch.full((300,), length))).max() == length    # never further than asked
    walks = batch.walks(300, 3)
    assert [oracle.distance(states).max().item() for states in walks] == [1, 2, 3]
    assert (oracle.distance(walks[1]) > 0).all()        # a turn is never undone straight away


def test_tidy_scrambles_waste_fewer_turns(oracle):
    batch = Batch("cpu", seed=0)
    plain, tidy = (torch.stack([oracle.distance(batch.walks(2000, 3, tidy)[-1]) for _ in range(5)]) for tidy in (False, True))
    assert tidy.max() == 3 and (tidy == 3).float().mean() > 0.999 > (plain == 3).float().mean()


def test_filters_are_a_circular_convolution():
    block, x = CircleBlock(8), torch.randn(5, 120, 8)
    weight = block.filters.weight.view(3, 8, 8).permute(1, 2, 0)
    bias = block.filters.bias.view(3, 8).sum(0)
    ours, checked = block.slide(x), 0
    for circle, dots in enumerate(CIRCLE_DOTS):
        ring = F.pad(x[:, dots].transpose(1, 2), (1, 1), mode="circular")
        # `slide` adds the middle and both neighbours' biases, which is the same as one bias
        expected = F.conv1d(ring, weight, bias).transpose(1, 2)
        for i, dot in enumerate(dots):
            side = [place[0] for place in PLACES[dot]].index(circle)
            assert torch.allclose(ours[:, dot, side], expected[:, i], atol=1e-5)
            checked += 1
    assert checked == 180


def test_an_edge_dots_second_side_is_the_other_half_of_its_piece():
    for dot, ((_, _, _), (circle, before, after)) in enumerate(PLACES):
        face, others = STICKERS[dot]
        if len(others) == 1:
            assert circle is None and before == after
            assert STICKERS[before] == (*others, frozenset((face,)))


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_give_a_score_for_every_turn(name):
    states = Batch("cpu", 0).walks(7, 5)[-1]
    network = build(name).eval()
    assert guess(network, states).shape == (7, 24)
    assert torch.allclose(guess(network, states), guess(network, states, chunk=2), atol=1e-3)


def test_lookahead_targets_are_one_more_than_the_best_next_position(oracle):
    batch = Batch("cpu", seed=0)
    states = torch.cat([batch.goal[None], *batch.walks(30, 3)])
    assert torch.allclose(targets(oracle, batch, states), oracle.distance(states))


def test_solving_with_perfect_scores_takes_the_shortest_way(oracle):
    batch = Batch("cpu", seed=0)
    states = torch.cat([batch.goal[None], *batch.walks(30, 3)])
    assert torch.equal(solve(oracle, batch, states, 10).float(), oracle.distance(states))
    assert [share for _, share, _ in exam(oracle, 3, 20, "cpu")] == [1.0, 1.0, 1.0]
    last = batch.step(batch.goal[None], torch.tensor([6]))
    assert best_actions(oracle, batch, last)[0].item() == 7


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(rl.live, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return tmp_path / "models"


def train(monkeypatch, *args, run="t", net="mlp"):
    monkeypatch.setattr(sys, "argv", ["train", "--net", net, "--run", run, "--batch", "32", *args])
    rl.train.main()


@pytest.mark.parametrize("learn", ["walks", "lookahead"])
def test_training_lowers_the_loss(models, monkeypatch, learn):
    args = rl.train.argparse.Namespace(net="mlp", lr=1e-3, seed=0, resume=False, start_from=None, batch=64, max_turns=3,
                                       learn=learn, minutes=60, sync_every=20, check_every=1e9, tidy=False)
    trainer = rl.train.Trainer("t", args, "cpu")
    losses = []
    for _ in range(12):
        trainer.practise()
        losses.append(trainer.loss)
    assert trainer.step == 120 and trainer.positions == 120 * 64
    if learn == "walks":
        assert losses[-1] < losses[0] / 2


def test_train_resume_and_watch(models, monkeypatch):
    train(monkeypatch, "--minutes", "0.01", "--max-turns", "2")
    with pytest.raises(SystemExit):
        train(monkeypatch, "--minutes", "0.02")  # won't overwrite a run
    _, first = rl.live.load_network("t")
    train(monkeypatch, "--minutes", "0.05", "--resume")
    _, saved = rl.live.load_network("t")
    assert saved["stats"]["step"] > first["stats"]["step"] and saved["stats"]["positions"] == saved["stats"]["step"] * 32
    assert saved["stats"]["max_turns"] == 2 and len(saved["stats"]["history"]) == 2

    from rl.watch import Watcher
    pygame.init()
    key = lambda k: watcher.handle(pygame.event.Event(pygame.KEYDOWN, key=k))
    waiting = Watcher(rl.live.LiveNetwork("nothing"))
    waiting.update(0.1)
    waiting.draw()
    assert waiting.show.states is None  # no training yet: it waits

    watcher = Watcher(rl.live.LiveNetwork("t"), speed=20, seed=0)

    def run(seconds, until=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            watcher.update(0.05)
            watcher.draw()
    run(60, until=lambda: watcher.show.states is not None and watcher.show.taken.max() > 0)  # slow computers need a while
    assert watcher.show.taken.max() > 0 and len(watcher.show.cells()) == 100
    assert watcher.show.rows == [1] * 5 + [2] * 5

    key(pygame.K_v)  # view off: nothing is solved
    before = watcher.show.states
    run(0.2)
    assert watcher.show.states is before
    key(pygame.K_v)
    key(pygame.K_c)
    run(0.2)

    watcher.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(100, 100)))
    assert watcher.focus == 0
    run(0.2)
    assert key(pygame.K_ESCAPE) and watcher.focus is None  # back to the grid
    assert not key(pygame.K_ESCAPE)                        # then close


def scrambled(turns, seed=5):
    game = MegaminxGame(seed)
    game.scramble(game.scramble_turns(turns))
    return game


def test_beam_search_solutions_work_in_the_game(oracle):
    game = scrambled(5)
    plan = beam_search(oracle, Batch("cpu"), game.state, width=600)
    assert 0 < len(plan) <= 5
    for action in plan:
        game.step(action)
    assert game.solved


def test_beam_search_gives_up_at_the_limit_or_when_told(oracle):
    game, stop = scrambled(20), rl.search.threading.Event()
    assert beam_search(oracle, Batch("cpu"), game.state, width=10, max_turns=3) is None
    stop.set()
    assert beam_search(oracle, Batch("cpu"), scrambled(2).state, stop=stop) is None


def test_scramble_by_hand_then_the_network_solves_it(monkeypatch, oracle):
    """The whole thing in the window: turn it with the keys, press Start, and the ai player solves it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rl.search, "load_network", lambda run, device: (oracle, None))
    pygame.init()
    session = Session(MegaminxGame(), View("AI", side=520), rl.search.SearchPlayer("any", widths=(1, 600)), speed=30, manual=True)
    for turn in range(2):                               # the second one needs a new search
        for key in (pygame.K_1, pygame.K_RIGHT, pygame.K_7, pygame.K_LEFT, pygame.K_w, pygame.K_RIGHT):
            session.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
        while session.busy:
            session.update(1 / 60)
        assert session.arranging and not session.game.solved
        session.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        deadline = time.monotonic() + 60
        while not session.game.over and time.monotonic() < deadline:
            session.update(1 / 60)
        assert session.game.over and session.game.moves == 3
        session.update(1 / 60)


def test_read_weights_matches_the_network():
    """The brain page's sums by hand give what the first block's filters really output."""
    network, state, heard = CircleCNN(), scrambled(25).state, []
    colours, places = read_weights(network)
    handle = hear(network, 0, heard)
    network(torch.tensor([state]))
    handle.remove()
    for dot, options in enumerate(PLACES):
        for side, (_, before, after) in enumerate(options):
            total = places[:, dot, side] + sum(colours[:, slot, state[at]] for slot, at in enumerate((before, dot, after)))
            assert torch.allclose(torch.tensor(total).relu(), heard[0][0, dot, side], atol=1e-4)


def test_the_brain_page_can_be_drawn():
    """From made-up results, because the real experiments need a trained network and a while."""
    import numpy as np
    rng, network, batch = np.random.default_rng(0), CircleCNN(), Batch("cpu", 0)
    data = dict(zip(("colours", "places"), read_weights(network)))
    data["states"] = batch.walks(40, 5)[-1].numpy()
    for block in (0, BLOCKS - 1):
        data[f"peak{block}"], data[f"where{block}"] = rng.random((40, FILTERS)), rng.integers(0, 240, (40, FILTERS))
        data[f"firing{block}"] = rng.random(FILTERS)
    data["true_mean"] = data["true_near"] = rng.random(5)
    data["true_count"] = np.array([1, 24, 400, 6000, 90000])
    data["guess_low"], data["guess_mean"], data["guess_high"] = np.arange(70) * 0.4, np.arange(70) * 0.5, np.arange(70) * 0.6
    count = 10 * len(TEST_LENGTHS)
    data["solved"], data["off"], data["moved"] = rng.random(count) < 0.7, rng.random((FILTERS, count)) < 0.6, rng.random(FILTERS)
    data["group_solved"], data["block_solved"], data["none_solved"] = rng.random((len(GROUPS), 3)), rng.random(BLOCKS), np.array(0.1)
    html = page(network, data, "test", 100)
    assert html.count('class="card') > 5 * FILTERS and "nan" not in html and "cube" not in html.lower()


def test_genetic_algorithm_carries_on_where_it_stopped(models, monkeypatch, tmp_path):
    train(monkeypatch, "--minutes", "0.005", "--max-turns", "2")
    config = {"start_from": "t", "net": "mlp", "population": 4, "generations": 2, "minutes": 0.001, "elites": 1, "tournament": 2,
              "mutation": 0.3, "seed": 0, "count": 1, "width": 5, "batch": 16,
              "settings": {"lr": 5e-4, "max_turns": 5}, "ranges": {"lr": [1e-5, 1e-3], "max_turns": [2, 8]}}
    best = GeneticAlgorithm(config, Study(tmp_path / "study", config)).run()
    again = Study(tmp_path / "study", config)
    assert len(again.records) == 4 + 3                  # one elite isn't trained twice
    for record in again.records.values():
        assert all(low <= record["settings"][name] <= high for name, (low, high) in config["ranges"].items())
    monkeypatch.setattr(rl.tune, "train", None)         # nothing is left to train
    assert GeneticAlgorithm(config, again).run() == best
    with pytest.raises(SystemExit):
        Study(tmp_path / "study", {**config, "seed": 1})


def test_a_new_run_can_start_from_another(models, monkeypatch):
    train(monkeypatch, "--minutes", "0.005", "--max-turns", "2")
    train(monkeypatch, "--from", "t", "--minutes", "0.005", "--max-turns", "3", "--lr", "1e-12", run="u")
    (old, _), (new, saved) = rl.live.load_network("t"), rl.live.load_network("u")
    assert saved["net"] == "mlp" and saved["stats"]["max_turns"] == 3
    states = Batch("cpu", 1).walks(8, 5)[-1]
    assert torch.allclose(guess(old, states), guess(new, states), atol=1e-2)
