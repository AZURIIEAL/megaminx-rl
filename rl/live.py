"""Saved networks, and the snapshots that let a window follow training.

Training writes a small snapshot every few seconds. The window is a separate program that
picks up each new one, so opening or closing it never affects training.
"""

import io
import os
import time
from pathlib import Path

import torch

from rl.network import build

ROOT = Path(__file__).resolve().parents[1]
MAIN_RUN = "full-circles"   # the network used unless another --run is given


def folder(run):
    return ROOT / "models" / run


def write(path, contents):
    """Write to a temporary file first, so a crash can't corrupt the save."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    for _ in range(20):
        try:
            return os.replace(temporary, path)
        except PermissionError:     # on Windows, this happens while another program is reading the file
            time.sleep(0.05)
    print(f"Couldn't write {path}; will try again at the next save")


def read(path):
    """Returns the contents, or None if there isn't a readable file."""
    try:
        return torch.load(io.BytesIO(path.read_bytes()), map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError):
        return None


def load_network(run, device="cpu"):
    saved = read(folder(run) / "latest.pt")
    if saved is None:
        raise SystemExit(f"No trained network for run '{run}'. Run python -m rl.train first.")
    network = build(saved["net"]).to(device).eval()
    network.load_state_dict(saved["weights"])
    return network, saved


class LiveNetwork:
    """The newest snapshot of a run."""

    def __init__(self, run):
        self.path = folder(run) / "live.pt"
        self.network = None
        self.stats = None  # stays None until the first snapshot arrives
        self._loaded = None
        self._next_check = 0.0

    def refresh(self):
        """Load a newer snapshot if there is one. Returns True if it did."""
        now = time.monotonic()
        if now < self._next_check:
            return False
        self._next_check = now + 1.0
        try:
            modified = self.path.stat().st_mtime_ns
        except OSError:
            return False
        if modified == self._loaded:
            return False
        snapshot = read(self.path)
        if not snapshot:
            return False
        network = build(snapshot["net"]).eval()
        network.load_state_dict(snapshot["weights"])
        self.network, self.stats, self._loaded = network, snapshot["stats"], modified
        return True
