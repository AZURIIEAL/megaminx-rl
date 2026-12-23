"""Batches of megaminxes for training: scrambling, turning and checking thousands at once.

States are (N, 120) colours, and actions are 0 to 23 as in game.rules.ACTIONS. Action a ^ 1 undoes a.
"""

import torch

from game.rules import ACTION_TURNS, FACES, NEIGHBOURS, SOLVED

ACTIONS = len(ACTION_TURNS)


class Batch:
    def __init__(self, device, seed=None):
        self.device = torch.device(device)
        self.turns = torch.as_tensor(ACTION_TURNS, device=self.device)
        self.goal = torch.tensor(SOLVED, dtype=torch.uint8, device=self.device)
        self.random = torch.Generator(self.device)
        if seed is not None:
            self.random.manual_seed(seed)

    def pick(self, count, last=None):
        """Random actions, but never the one that undoes `last`."""
        if last is None:
            return torch.randint(ACTIONS, (count,), device=self.device, generator=self.random)
        actions = torch.randint(ACTIONS - 1, (count,), device=self.device, generator=self.random)
        return actions + (actions >= (last ^ 1))

    def scrambled(self, lengths):
        """One megaminx per entry of `lengths`, mixed by that many random turns."""
        count = len(lengths)
        states, last = self.goal.repeat(count, 1), None
        for turn in range(int(lengths.max()) if count else 0):
            last = self.pick(count, last)
            states = torch.where((turn < lengths)[:, None], self.step(states, last), states)
        return states

    def _no_waste(self):
        """Which action may follow which in a scramble without wasted turns: a (24, 24) table.

        Turning two faces that don't touch gives the same result in either order, so only one order is
        allowed. Which one is drawn at random each time, so that no face is favoured in the long run.
        """
        touching = torch.eye(FACES, dtype=torch.bool)
        for face, around in enumerate(NEIGHBOURS):
            touching[face, around] = True
        rank = torch.randperm(FACES, device=self.device, generator=self.random)
        faces = touching.to(self.device) | (rank[:, None] < rank[None])
        allowed = faces.repeat_interleave(2, 0).repeat_interleave(2, 1)
        actions = torch.arange(ACTIONS, device=self.device)
        allowed[actions, actions ^ 1] = False
        return allowed

    def walks(self, count, length, tidy=False):
        """Scramble `count` solved ones and keep every position on the way: (length, count, 120).

        `tidy` leaves out most wasted turns, so the number of turns says more about the distance.
        """
        states, last, before, kept = self.goal.repeat(count, 1), None, None, []
        allowed = self._no_waste() if tidy else None
        for _ in range(length):
            if tidy and last is not None:
                chance = torch.rand(count, ACTIONS, device=self.device, generator=self.random) * allowed[last]
                if before is not None:      # three turns one way are the same as two the other way
                    again = (last == before).nonzero().squeeze(1)
                    chance[again, last[again]] = 0
                before, last = last, chance.argmax(1)
            else:
                last = self.pick(count, last)
            states = self.step(states, last)
            kept.append(states)
        return torch.stack(kept)

    def step(self, states, actions):
        return states.gather(1, self.turns[actions])

    def expand(self, states):
        """Every state after each of the 24 actions: (N, 120) -> (N, 24, 120)."""
        return states[:, self.turns]

    def solved(self, states):
        """Works for any leading shape."""
        return (states == self.goal).all(-1)
