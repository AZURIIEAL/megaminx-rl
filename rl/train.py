"""Train a network to estimate how many turns a megaminx is from solved.

    python -m rl.train                               the circle CNN, for 60 minutes
    python -m rl.train --net mlp                     the plain network
    python -m rl.train --watch                       same, with a window showing 100 being solved
    python -m rl.watch                               open that window later, or again after closing it
    python -m rl.train --resume --minutes 120        continue a run, up to 2 hours in total
    python -m rl.train --run finer --from circles --learn lookahead     a new run that starts from another's network

Two ways to learn:

    walks       Scramble a solved megaminx and note how many turns each position took. On average, positions
                that take more turns to reach are further away. This is quick, and is the default.
    lookahead   Value iteration, as in the cube project: a position is one turn further than the best one it
                can reach, judged by an older copy of the network.

Press Ctrl+C to stop; progress is saved.
"""

import argparse
import copy
import math
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from rl.env import Batch
from rl.evaluate import exam
from rl.live import ROOT, folder, read, write
from rl.network import NETWORKS, UNIT, build, guess

SNAPSHOT_SECONDS = 5   # how often a window gets a newer network
SAVE_SECONDS = 60


def targets(older, batch, states):
    """What each position's score should have been: 1 + the best score after one more turn."""
    best = guess(older, states).clamp(min=0.0).amin(1)
    best = best.masked_fill(batch.solved(batch.expand(states)).any(1), 0.0)
    return (1.0 + best).masked_fill(batch.solved(states), 0.0)


class Trainer:
    def __init__(self, run, args, device):
        self.run, self.args, self.device = run, args, device
        torch.manual_seed(args.seed)
        self.network = build(args.net).to(device)
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=args.lr, weight_decay=1e-4,
                                           fused=device == "cuda")
        self.step, self.trained_for, self.positions = 0, 0.0, 0
        self.loss, self.exam, self.history = None, [], []  # history: [minutes, loss, shares solved]
        if args.resume:
            self._load(read(folder(run) / "latest.pt"))
        elif args.start_from:
            self._load(read(folder(args.start_from) / "latest.pt"), progress=False)
        # For lookahead, targets come from an older copy, so the network isn't chasing its own changing answers
        self.older = copy.deepcopy(self.network).requires_grad_(False)
        self.batch = Batch(device, args.seed + self.step)

    def _load(self, saved, progress=True):
        """Take over a saved network, and also its progress if this is the same run."""
        self.network.load_state_dict(saved["weights"])
        self.optimizer.load_state_dict(saved["optimizer"])
        if progress:
            stats = saved["stats"]
            self.step, self.trained_for, self.positions = stats["step"], stats["seconds"], stats["positions"]
            self.history = stats["history"]

    def stats(self, status):
        return {"status": status, "run": self.run, "step": self.step, "minutes": self.args.minutes,
                "positions": self.positions, "seconds": self.trained_for, "max_turns": self.args.max_turns,
                "loss": self.loss, "exam": self.exam, "history": self.history}

    def save(self, name, status):
        contents = {"net": self.args.net, "weights": {k: v.cpu() for k, v in self.network.state_dict().items()},
                    "stats": self.stats(status)}
        if name == "latest.pt":
            contents["optimizer"] = self.optimizer.state_dict()
        write(folder(self.run) / name, contents)

    def progress(self):
        """How much of the run is done, from 0 to 1."""
        return min(1.0, self.trained_for / (self.args.minutes * 60))

    def positions_to_learn(self):
        """Positions from fresh scrambles, shuffled, with the number of turns each one took."""
        size, length = self.args.batch * 10, self.args.max_turns
        walks = self.batch.walks(size // length + 1, length, self.args.tidy)
        turns = torch.arange(1, length + 1, device=walks.device).repeat_interleave(walks.shape[1])
        order = torch.randperm(len(turns), device=walks.device)[:size]
        return walks.flatten(0, 1)[order], turns[order]

    def learn(self, states, turns):
        """One training step. Returns the loss, still on the GPU."""
        goal = turns.float() if self.args.learn == "walks" else targets(self.older, self.batch, states)
        # The network scores turns, not positions. So step back from each position in a random way, and
        # teach it what the turn that leads there is worth.
        actions = self.batch.pick(len(states))
        before = self.batch.step(states, actions ^ 1)
        with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
            scores = self.network(before)
        loss = F.mse_loss(scores.float().gather(1, actions[:, None]).squeeze(1), goal / UNIT)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
        self.step += 1
        self.positions += len(states)
        if self.step % self.args.sync_every == 0:
            self.older.load_state_dict(self.network.state_dict())
        return loss.detach()

    def practise(self):
        """Ten training steps, timed."""
        started = time.monotonic()
        wave = 0.5 * (1 + math.cos(math.pi * self.progress()))
        for group in self.optimizer.param_groups:       # start gently, then slow down towards the end
            group["lr"] = self.args.lr * max(0.02, wave) * min(1.0, (self.step + 10) / 300)
        size = self.args.batch
        states, turns = self.positions_to_learn()
        losses = [self.learn(s, t) for s, t in zip(states.split(size), turns.split(size))]
        self.loss = torch.stack(losses).mean().item()   # waits for the GPU, so the timing is right
        self.trained_for += time.monotonic() - started  # tests and saves aren't counted

    def check(self):
        """Test the network without search, and print how it's doing."""
        self.exam = exam(self.network, self.args.max_turns, 200, self.device)
        self.history.append([self.trained_for / 60, self.loss, [share for _, share, _ in self.exam]])
        shares = "  ".join(f"{length}:{share:4.0%}" for length, share, _ in self.exam)
        print(f"step {self.step:>7,}  {self.trained_for / 60:5.1f} min  loss {self.loss:.4f}  "
              f"solved by scramble length  {shares}", flush=True)

    def train(self):
        last_snapshot, last_save = -math.inf, time.monotonic()
        next_check = self.trained_for + self.args.check_every
        while self.progress() < 1:
            self.practise()
            if not math.isfinite(self.loss):
                raise SystemExit("The loss is no longer a number. Try a lower --lr.")
            if self.trained_for >= next_check or self.progress() >= 1:
                next_check = self.trained_for + self.args.check_every
                self.check()
            now = time.monotonic()
            if now - last_snapshot >= SNAPSHOT_SECONDS:
                last_snapshot = now
                self.save("live.pt", "running")
            if now - last_save >= SAVE_SECONDS:
                last_save = now
                self.save("latest.pt", "running")


def open_window(run):
    """Opens the live window. It stays open if training is stopped with Ctrl+C."""
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, "-m", "rl.watch", "--run", run], cwd=ROOT, creationflags=flags)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", choices=list(NETWORKS), help="default: circles")
    parser.add_argument("--run", help="name for this run (default: the network's name)")
    parser.add_argument("--from", dest="start_from", metavar="RUN", help="start a new run from this run's network")
    parser.add_argument("--learn", choices=["walks", "lookahead"], default="walks", help="see the top of this file")
    parser.add_argument("--tidy", action="store_true", help="learn from scrambles without wasted turns")
    parser.add_argument("--max-turns", type=int, help="longest training scramble (default 50)")
    parser.add_argument("--minutes", type=float, default=60, help="total training time to reach")
    parser.add_argument("--batch", type=int, default=4096, help="positions per step")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate at the start; it falls during the run")
    parser.add_argument("--sync-every", type=int, default=200, help="for lookahead: steps between newer older copies")
    parser.add_argument("--check-every", type=float, default=120, help="seconds of training between tests")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--watch", action="store_true", help="open a window showing 100 being solved")
    args = parser.parse_args()
    if min(args.max_turns or 1, args.batch, args.sync_every) < 1 or min(args.lr, args.minutes, args.check_every) <= 0:
        parser.error("the numbers must be above 0")

    run = args.run or args.net or "circles"
    saved = read(folder(run) / "latest.pt")
    if saved and not args.resume:
        parser.error(f"run '{run}' already exists: add --resume, or pick another --run name")
    if args.resume and not saved:
        parser.error(f"nothing saved for run '{run}'")
    if saved and args.net and args.net != saved["net"]:
        parser.error(f"run '{run}' uses the {saved['net']} network")
    if args.start_from:
        start = read(folder(args.start_from) / "latest.pt")
        if args.resume or not start:
            parser.error("--from needs a saved run, and can't be combined with --resume")
        if args.net and args.net != start["net"]:
            parser.error(f"run '{args.start_from}' uses the {start['net']} network")
        args.net = start["net"]
    args.net = saved["net"] if saved else args.net or "circles"
    args.max_turns = args.max_turns or (saved["stats"]["max_turns"] if saved else 50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(run, args, device)
    if trainer.progress() >= 1:
        print(f"Already at {trainer.trained_for / 60:.1f} minutes. Ask for more --minutes.")
        return
    weights = sum(p.numel() for p in trainer.network.parameters())
    print(f"Run '{run}': {args.net} network, {weights:,} weights, scrambles of 1 to {args.max_turns} turns, on {device}",
          flush=True)
    (folder(run) / "live.pt").unlink(missing_ok=True)
    if args.watch:
        open_window(run)
    status = "stopped"
    try:
        trainer.train()
        status = "finished"
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if trainer.loss is None or math.isfinite(trainer.loss):
            trainer.save("latest.pt", status)
            trainer.save("live.pt", status)
            print(f"Saved run '{run}' at step {trainer.step:,}")


if __name__ == "__main__":
    main()
