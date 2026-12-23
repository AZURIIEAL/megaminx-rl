"""Search for better training settings with a genetic algorithm.

    python -m rl.tune                       uses configs/tuning/ga.toml
    python -m rl.tune --config other.toml   other settings for the search

Every member starts from the same trained network and trains on for a few minutes with its own
settings. Each generation:

  1. Every new member is trained and scored: how short are its solutions to full scrambles?
  2. The best few ("elites") carry over to the next generation unchanged.
  3. The rest of the next generation are children. Each child takes each setting from one of two
     parents (crossover), then every setting is nudged at random (mutation). Parents are chosen
     by tournament: pick a few members at random, and the best one wins.

The winner's settings are then trained for longer, and so is a control: the same starting network
with the normal settings, for the same time. Both are scored on new scrambles, because a better score
only counts for the search if the same extra training without it does worse.

Results go to results/<study>/. If the search stops, run the same command to carry on.
"""

import argparse
import json
import math
import os
import random
import time
import tomllib
from argparse import Namespace
from pathlib import Path

import torch

from rl.env import Batch
from rl.live import ROOT, folder, load_network
from rl.search import beam_search
from rl.train import Trainer

LIMIT = 300                             # turns an unsolved megaminx counts as
VALIDATION, TEST = 5_000_001, 6_000_001     # seeds: one set of scrambles picks winners, the other judges them


class Study:
    """Saves each result as soon as it's ready, so a stopped search can carry on."""

    def __init__(self, path, config):
        self.file = path / "trials.jsonl"
        path.mkdir(parents=True, exist_ok=True)
        saved = path / "config.json"
        if saved.exists() and json.loads(saved.read_text()) != config:
            raise SystemExit(f"{path} was started with different settings. Use --study to give this search a new name.")
        saved.write_text(json.dumps(config, indent=2))
        lines = self.file.read_text().splitlines() if self.file.exists() else []
        self.records = {record["key"]: record for record in map(json.loads, filter(None, lines))}

    def get(self, key):
        return self.records.get(key)

    def add(self, key, **data):
        self.records[key] = {"key": key, **data}
        with self.file.open("a") as file:
            file.write(json.dumps(self.records[key]) + "\n")
            file.flush()
            os.fsync(file.fileno())
        return self.records[key]


class SearchSpace:
    """Random settings and random changes to them, where doubling is always the same size of step."""

    def __init__(self, ranges):
        self.ranges = ranges

    def _tidy(self, name, value):
        low, high = self.ranges[name]
        value = min(high, max(low, value))
        return round(value) if isinstance(low, int) else float(f"{value:.3g}")

    def random(self, rng):
        return {name: self._tidy(name, math.exp(rng.uniform(math.log(low), math.log(high))))
                for name, (low, high) in self.ranges.items()}

    def crossover(self, rng, mum, dad):
        """Each setting comes from one parent or the other."""
        return {name: rng.choice((mum[name], dad[name])) for name in self.ranges}

    def mutate(self, rng, settings, strength):
        """Nudge every setting. Strength 0.3 means roughly +/-30%."""
        return {name: self._tidy(name, value * math.exp(rng.gauss(0, strength))) for name, value in settings.items()}


def describe(settings):
    return ", ".join(f"{name} {value:g}" for name, value in settings.items())


def train(config, settings, minutes, seed, save_as=None):
    """Train the starting network on with these settings. Returns it, or None if it broke."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = Namespace(net=config.get("net", "circles"), resume=False, start_from=config["start_from"], minutes=minutes,
                     learn="walks", tidy=True, sync_every=200, batch=config.get("batch", 4096), seed=seed, **settings)
    trainer = Trainer(save_as, args, device)
    while trainer.progress() < 1:
        trainer.practise()
        if not math.isfinite(trainer.loss):
            return None
    if save_as:
        trainer.check()
        trainer.save("latest.pt", "finished")
        trainer.save("live.pt", "finished")
    return trainer.network


def solution_length(network, seed, count, width, scramble=70):
    """(average turns, share solved) on full scrambles. An unsolved one counts as LIMIT turns."""
    device = next(network.parameters()).device
    batch = Batch(device, seed)
    states = batch.scrambled(torch.full((count,), scramble, device=device))
    plans = [beam_search(network, batch, state, width, LIMIT) for state in states]
    taken = [LIMIT if plan is None else len(plan) for plan in plans]
    return sum(taken) / count, sum(plan is not None for plan in plans) / count


class GeneticAlgorithm:
    def __init__(self, config, study):
        self.config, self.study, self.space = config, study, SearchSpace(config["ranges"])

    def member(self, key, settings, seed):
        """Train and score one member, unless that's already been done."""
        record = self.study.get(key)
        if record is None:
            started = time.monotonic()
            network = train(self.config, settings, self.config["minutes"], seed)
            score, solved = (LIMIT, 0.0) if network is None else solution_length(
                network, VALIDATION, self.config["count"], self.config["width"])
            record = self.study.add(key, settings=settings, score=score, solved=solved,
                                    seconds=round(time.monotonic() - started))
        elif record["settings"] != settings:
            raise SystemExit(f"The saved result for {key} has other settings. Start a new --study.")
        print(f"  {key}: {record['score']:.2f} turns, {record['solved']:.0%} solved  ({describe(settings)})", flush=True)
        return record

    def run(self):
        """Breed settings, and return the best ones."""
        c, members = self.config, []
        for generation in range(1, c["generations"] + 1):
            # Seeded by the generation, so a stopped search rebuilds exactly the same children
            rng = random.Random(f"{c['seed']}-{generation}")
            ranked = sorted(members, key=lambda r: r["score"])
            kept = ranked[:c["elites"]]
            if generation == 1:
                newcomers = [dict(c["settings"])] + [self.space.random(rng) for _ in range(c["population"] - 1)]
            else:
                pick = lambda: min(rng.sample(ranked, c["tournament"]), key=lambda r: r["score"])["settings"]
                newcomers = [self.space.mutate(rng, self.space.crossover(rng, pick(), pick()), c["mutation"])
                             for _ in range(c["population"] - len(kept))]
            print(f"\nGeneration {generation} of {c['generations']}", flush=True)
            for record in kept:
                print(f"  kept {record['key']}: {record['score']:.2f} turns")
            members = kept + [self.member(f"gen{generation}-{i}", settings, c["seed"] * 10_000 + generation * 100 + i)
                              for i, settings in enumerate(newcomers, 1)]
        return min(members, key=lambda r: r["score"])["settings"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "tuning" / "ga.toml")
    parser.add_argument("--study", help="name for this search (default: the settings file's name)")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    name = args.study or args.config.stem
    study = Study(ROOT / "results" / name, config)

    winner = GeneticAlgorithm(config, study).run()
    print(f"\nBest settings: {describe(winner)}", flush=True)

    runs = {f"tuned-{name}": winner, f"control-{name}": config["settings"]}
    for run, settings in runs.items():
        if not study.get(f"trained:{run}"):
            print(f"Training '{run}' for {config['final_minutes']} minutes", flush=True)
            if train(config, settings, config["final_minutes"], config["seed"], save_as=run) is None:
                raise SystemExit(f"'{run}' broke: its loss is no longer a number")
            study.add(f"trained:{run}", settings=settings)

    print(f"\nAverage turns on {config['test_count']} new scrambles, keeping {config['test_width']:,} positions:", flush=True)
    for run in (*runs, config["start_from"]):
        record = study.get(f"test:{run}")
        if record is None:
            network, _ = load_network(run, "cuda" if torch.cuda.is_available() else "cpu")
            score, solved = solution_length(network, TEST, config["test_count"], config["test_width"])
            record = study.add(f"test:{run}", score=score, solved=solved)
        print(f"  {record['score']:6.2f}  {record['solved']:6.1%} solved  {run}", flush=True)


if __name__ == "__main__":
    main()
