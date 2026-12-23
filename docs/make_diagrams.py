"""Draws the animated diagrams in the READMEs.

    python docs/make_diagrams.py               rewrites docs/diagrams/*.svg
    python docs/make_diagrams.py --refresh     first collects new examples from the trained network

The SVGs use CSS animation and no scripts, so they play on GitHub. Times are in seconds.
The examples are real, and kept in diagram_data.json, because the trained network isn't in git.
"""

import json
import math
import re
import sys
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "diagrams"
DATA = Path(__file__).resolve().parent / "diagram_data.json"
sys.path.insert(0, str(ROOT))

from game.rules import ACTIONS, CIRCLE_DOTS, FACE_NAMES, POSITIONS, SOLVED, TURNS, MegaminxGame  # noqa: E402
from game.style import COLOURS, Turn  # noqa: E402
from game.view_circles import CENTRES, HOME, RADII, SIZES, moved_dots  # noqa: E402
from game.view_grid import CENTRES_SEEN, FACES_SEEN  # noqa: E402
from rl.evaluate import exam_lengths  # noqa: E402

# The game's colours
BACKDROP, PANEL, TILE, LINE = "#16181f", "#23262f", "#30343f", "#596279"
TEXT, MUTED = "#eef1f8", "#a2a9ba"
GREEN, RED, GOLD, BLUE = "#6ef5aa", "#ff5260", "#ffcd60", "#7cb8ff"
KINDS = {"program": TEXT, "file": GOLD, "rl": BLUE, "game": GREEN}
HEX = ["#%02x%02x%02x" % c for c in COLOURS]


def rounded_path(points, radius=14):
    """A path through the points with rounded corners. Returns (path, length)."""
    d, length, at = f"M{points[0][0]} {points[0][1]}", 0.0, points[0]
    for before, corner, after in zip(points, points[1:], points[2:]):
        a, b = math.dist(before, corner), math.dist(corner, after)
        r = min(radius, a / 2, b / 2)
        enter = [c + (p - c) * r / a for c, p in zip(corner, before)]
        leave = [c + (p - c) * r / b for c, p in zip(corner, after)]
        length += math.dist(at, enter) + 1.62 * r
        d += f"L{enter[0]:g} {enter[1]:g}Q{corner[0]:g} {corner[1]:g} {leave[0]:g} {leave[1]:g}"
        at = leave
    return d + f"L{points[-1][0]} {points[-1][1]}", length + math.dist(at, points[-1])


class Diagram:
    def __init__(self, name, width, height, seconds, title):
        self.name, self.width, self.height, self.seconds, self.title = name, width, height, seconds, title
        self.css, self.back, self.front = [], [], []  # edges go behind nodes

    def animate(self, frames, seconds=None, timing="linear"):
        """Frames are (time, css) pairs. Returns the class name that plays them."""
        seconds = seconds or self.seconds
        name = f"a{len(self.css)}"
        body = "".join(f"{100 * t / seconds:.3f}%{{{css}}}" for t, css in frames)
        self.css.append(f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {seconds:g}s {timing} infinite}}")
        return name

    def lit(self, windows, fade_in=0.12, fade_out=0.45):
        """A class that is visible only during the given (start, end) windows."""
        frames = [(0, "opacity:0")]
        for a, b in windows:
            frames += [(a, "opacity:0"), (a + fade_in, "opacity:1"),
                       (b, "opacity:1"), (b + fade_out, "opacity:0")]
        assert all(x[0] <= y[0] for x, y in zip(frames, frames[1:])), f"{self.name}: {windows} overlap"
        assert frames[-1][0] <= self.seconds, f"{self.name}: {windows} too late"
        return self.animate(frames + [(self.seconds, "opacity:0")])

    def during(self, start, end, shape):
        """Show a shape from start to end, switching at once."""
        first = int(start <= 0)
        frames = [(0, f"opacity:{first}"), (start, "opacity:1"), (end, "opacity:0"), (self.seconds, f"opacity:{first}")]
        if end >= self.seconds:
            frames = [(0, f"opacity:{first}"), (start, "opacity:1"), (self.seconds, "opacity:1")]
        return f'<g class="{self.animate(frames, timing="step-end")}" opacity="{first}">{shape}</g>'

    def text(self, x, y, words, size=14, color=MUTED, anchor="middle", weight=400, extra=""):
        self.front.append(label(x, y, words, size, color, anchor, weight, extra))

    def node(self, x, y, width, height, title, lines=(), kind="program", lit=()):
        """A box centred on x, y."""
        left, top = x - width / 2, y - height / 2
        box = f'x="{left:g}" y="{top:g}" width="{width}" height="{height}" rx="12"'
        stroke = LINE if kind == "program" else KINDS[kind]
        dash = ' stroke-dasharray="5 4"' if kind == "file" else ""
        self.front.append(f'<rect {box} fill="{PANEL}" stroke="{stroke}" stroke-opacity=".7" stroke-width="1.5"{dash}/>')
        if lit:
            self.front.append(f'<g class="{self.lit(lit)}" opacity="0" fill="none" stroke="{GREEN}">'
                              f'<rect {box} stroke-width="10" stroke-opacity=".18"/><rect {box} stroke-width="2.5"/></g>')
        y0 = y + 5 - 9.5 * len(lines)
        self.text(x, y0, title, 16, KINDS[kind], weight=600)
        for i, line in enumerate(lines, 1):
            self.text(x, y0 + 19 * i + 1, line, 13)

    def edge(self, points, runs=(), dashed=False):
        """An arrow. Three coloured dots slide along it during each (start, end) run."""
        d, length = rounded_path(points)
        (x0, y0), (x1, y1) = points[-2:]
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        self.back.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2"{dash}/>')
        turn = math.degrees(math.atan2(y1 - y0, x1 - x0))
        self.back.append(f'<path d="M0 0L-10 -5.5V5.5Z" fill="{LINE}" transform="translate({x1:g} {y1:g}) rotate({turn:g})"/>')
        if not runs:
            return
        gap = min(13, length / 5)
        for i, color in enumerate((HEX[1], HEX[3], HEX[2])):
            behind = 12 + gap * i
            hidden, gone = f"stroke-dashoffset:{behind:.1f}px", f"stroke-dashoffset:{behind - length - 2 * gap - 24:.1f}px"
            frames = [(0, hidden)]
            for a, b in runs:
                frames += [(a, hidden), (b, gone), (min(b + 0.001, self.seconds), hidden)]
            cls = self.animate(frames + [(self.seconds, hidden)])
            self.back.append(f'<path class="{cls}" d="{d}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" '
                             f'stroke-dasharray=".1 {2 * length + 200:.0f}" stroke-dashoffset="{behind:.1f}"/>')

    def save(self):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
               f'viewBox="0 0 {self.width} {self.height}" role="img" font-family="\'Segoe UI\',system-ui,'
               f'-apple-system,Helvetica,Arial,sans-serif">\n<title>{escape(self.title)}</title>\n<style>\n'
               + "\n".join(self.css)
               + '\n@media (prefers-reduced-motion:reduce){*{animation:none!important}}\n</style>\n'
               + f'<rect width="{self.width}" height="{self.height}" rx="18" fill="{BACKDROP}"/>\n'
               + "\n".join(self.back + self.front) + "\n</svg>\n")
        OUT.mkdir(exist_ok=True)
        (OUT / f"{self.name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"{self.name}.svg  {len(svg) / 1024:.0f} KB")


def label(x, y, words, size=14, color=MUTED, anchor="middle", weight=400, extra=""):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{extra}>{escape(words)}</text>')


def small_solid(x, y, size, state):
    """The megaminx from the front, standing still. `size` is from its middle to a face."""
    points = lambda corners: " ".join(f"{x + px * size:.1f},{y + py * size:.1f}" for px, py in corners)
    shapes = [(state[i], corners) for i, corners in FACES_SEEN] + CENTRES_SEEN
    return "".join(f'<polygon points="{points(corners)}" fill="{HEX[colour]}"/>' for colour, corners in shapes)


def small_circles(x, y, scale, state):
    """The twelve circles, standing still, centred on x, y."""
    rings = "".join(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}"/>' for (cx, cy), r in zip(CENTRES, RADII))
    dots = "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{SIZES[i]:.1f}" fill="{HEX[state[i]]}"/>' for i, (px, py) in enumerate(HOME))
    return (f'<g transform="translate({x:g} {y:g}) scale({scale:g})">'
            f'<g fill="none" stroke="{LINE}" stroke-width="1.5">{rings}</g>{dots}</g>')


def turned(state, action):
    circle, direction = ACTIONS[action]
    return [state[i] for i in TURNS[circle][direction]]


# ---------------------------------------------------------------- real examples

def collect():
    """Solve a real scramble with the trained network, and save what the diagrams need."""
    import torch
    from rl.env import Batch
    from rl.live import MAIN_RUN, load_network, folder, read
    from rl.look_inside import PLACES, read_weights
    from rl.network import guess
    from rl.search import WIDTHS, beam_search

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, _ = load_network(MAIN_RUN, device)
    batch, width = Batch(device, 1), WIDTHS[0]
    scores = lambda states: guess(network, torch.tensor(states, dtype=torch.uint8, device=device))

    best = None                     # the shortest of a few full scrambles, so the animation isn't too long
    for seed in range(12):
        game, record = MegaminxGame(seed), []
        game.scramble(game.scramble_turns(70))
        plan = beam_search(network, batch, game.state, width, record=record)
        if plan and (best is None or len(plan) < len(best[1])):
            best = list(game.state), plan, record
    if best is None:
        raise SystemExit("The network solved none of the full scrambles, so there is nothing to draw")
    start, plan, record = best
    states = [start]
    for action in plan:
        states.append(turned(states[-1], action))
    assert states[-1] == SOLVED
    # Where the winning position stood in the beam after each turn (1 = the network's favourite)
    ranks = []
    for (*_, beam), state in zip(record, states[1:]):
        same = (beam == torch.tensor(state, dtype=torch.uint8, device=device)).all(1).nonzero()
        ranks.append(same[0, 0].item() + 1)
    left = [round(max(0.0, v) + 1, 2) for v in scores(states).amin(1).tolist()]
    left[-1] = 0.0
    data = {"state": start, "plan": plan, "guesses": left, "ranks": ranks, "width": width}
    data["choices"] = [{"state": states[-1 - n], "scores": [round(v, 2) for v in scores([states[-1 - n]])[0].tolist()]}
                       for n in (9, 6, 3, 1)]

    walk, state = [], list(SOLVED)          # a short scramble for the learning diagram
    for circle, direction in MegaminxGame(4).scramble_turns(6):
        state = [state[i] for i in TURNS[circle][direction]]
        walk.append(state)
    data["walk"] = {"states": walk, "guesses": [round(max(0.0, v) + 1, 2) for v in scores(walk).amin(1).tolist()]}

    # The filter that fires hardest on the start position, on the circle where it does
    colours, places = read_weights(network)
    found = (-1.0,)
    for which in range(len(colours)):
        for circle, dots in enumerate(CIRCLE_DOTS):
            base = [float(places[which, dot, [p[0] for p in PLACES[dot]].index(circle)]) for dot in dots]
            shown = [start[dot] for dot in dots]
            sums = [base[i] + sum(float(colours[which, s, shown[(i + s - 1) % 15]]) for s in range(3)) for i in range(15)]
            found = max(found, (max(sums), which, circle, shown, base))
    _, which, circle, shown, base = found
    data["filter"] = {"number": which, "likes": np.round(colours[which], 2).tolist(), "circle": circle,
                      "colours": shown, "places": np.round(base, 2).tolist()}
    data["training"] = {}
    for run in ("circles", "mlp"):
        saved = read(folder(run) / "latest.pt")
        if saved:
            data["training"][run] = {"history": [[round(m, 1), [round(100 * s) for s in shares]] for m, _, shares in saved["stats"]["history"]],
                                     "lengths": exam_lengths(saved["stats"]["max_turns"])}
    DATA.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    print(f"diagram_data.json: {len(plan)} turns, ranks {ranks}")


# ---------------------------------------------------------------- pictures of the megaminx

def arrow(action):
    return "↻" if ACTIONS[action][1] == 0 else "↺"


def hero(data):
    """Every dot followed through a whole solution on the circles, with the solid beside it."""
    lead, move, rest, end = 1.0, .24, .04, 2.6
    plan, states = data["plan"], [data["state"]]
    for action in plan:
        states.append(turned(states[-1], action))
    beat = move + rest
    total = lead + beat * len(plan) + end
    starts = [lead + beat * k for k in range(len(plan))]
    d = Diagram("hero", 880, 560, total, "The trained network solving a scrambled megaminx on the circles, with the solid beside it")
    d.text(36, 50, "MEGAMINX", 26, TEXT, "start", 700)
    d.text(36, 74, "Solved by the trained circle CNN", 14, anchor="start")
    for x in (24, 448):
        d.back.append(f'<rect x="{x}" y="96" width="408" height="408" rx="18" fill="{PANEL}"/>')
    d.text(844, 46, "TURNS", 12, anchor="end", extra=' letter-spacing="1"')
    d.text(730, 46, "GUESS: TURNS LEFT", 12, anchor="end", extra=' letter-spacing="1"')
    marks = [0.0] + [s + move for s in starts] + [total]
    for k, (a, b) in enumerate(zip(marks, marks[1:])):
        words = label(844, 80, str(k), 28, GREEN, "end", 700) + label(730, 80, f"{data['guesses'][k]:.1f}", 28, GOLD, "end", 700)
        if k == len(plan):
            words += label(440, 538, f"Solved in {len(plan)} turns", 18, GREEN, weight=600)
        d.front.append(d.during(a, b, words))
    d.front.append(d.during(0, lead, label(440, 538, "Scrambled by 70 random turns", 18, MUTED)))

    scale, cx, cy = .72, 228, 292
    place = lambda p: (cx + p[0] * scale, cy + p[1] * scale)
    for (x, y), r in zip(CENTRES, RADII):
        sx, sy = place((x, y))
        d.back.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r * scale:.1f}" fill="none" stroke="{LINE}" stroke-width="1.2"/>')
    for circle in sorted({ACTIONS[a][0] for a in plan}):
        sx, sy = place(CENTRES[circle])
        frames = [(0, "opacity:0")]
        for s, a in zip(starts, plan):
            if ACTIONS[a][0] == circle:
                frames += [(s, "opacity:1"), (s + move, "opacity:0")]
        cls = d.animate(frames + [(total, "opacity:0")], timing="step-end")
        d.back.append(f'<circle class="{cls}" opacity="0" cx="{sx:.1f}" cy="{sy:.1f}" r="{RADII[circle] * scale:.1f}" '
                      f'fill="none" stroke="{GOLD}" stroke-width="3"/>')
    at = {dot: dot for dot in range(POSITIONS)}        # position now -> position at the start
    tracks = {dot: [(0, place(HOME[dot]))] for dot in range(POSITIONS)}
    steps = 2
    for start, action in zip(starts, plan):
        circle, direction = ACTIONS[action]
        source = TURNS[circle][direction]
        paths = [moved_dots(Turn(circle, (1 - 2 * direction) * k / steps))[0] for k in range(steps + 1)]
        for to in range(POSITIONS):
            if source[to] != to:
                track = tracks[at[source[to]]]
                track += [(start + move * k / steps, place(paths[k][source[to]])) for k in range(steps)]
                track.append((start + move, place(HOME[to])))
        at = {to: at[source[to]] for to in range(POSITIONS)}
    for dot, track in tracks.items():
        track.append((total - .02, track[-1][1]))
        frames = [(t, f"transform:translate({x:.0f}px,{y:.0f}px)") for t, (x, y) in track]
        (x, y), cls = track[0][1], d.animate(frames)
        d.front.append(f'<circle class="{cls}" style="transform:translate({x:.0f}px,{y:.0f}px)" r="4.3" fill="{HEX[data["state"][dot]]}"/>')

    # The solid changes at once after each turn. Each sticker only lists the moments its colour changes.
    size, ox, oy = 150, 652, 300
    points = lambda corners: " ".join(f"{ox + px * size:.0f},{oy + py * size:.0f}" for px, py in corners)
    for i, corners in FACES_SEEN:
        frames = [(0, f"fill:{HEX[states[0][i]]}")]
        for start, before, after in zip(starts, states, states[1:]):
            if before[i] != after[i]:
                frames.append((start + move, f"fill:{HEX[after[i]]}"))
        frames.append((total, frames[-1][1]))
        d.front.append(f'<polygon class="{d.animate(frames, timing="step-end")}" points="{points(corners)}" fill="{HEX[states[0][i]]}"/>')
    for face, corners in CENTRES_SEEN:
        d.front.append(f'<polygon points="{points(corners)}" fill="{HEX[face]}"/>')
    d.save()


def decision(data):
    scene, scenes = 4.6, data["choices"]
    d = Diagram("decision", 880, 400, scene * len(scenes), "The network scores all 24 turns at once, and the lowest score wins")
    for x, words in ((115, "The position now"), (455, "A score for all 24 turns"), (795, "The choice")):
        d.text(x, 42, words, 16, TEXT, weight=600)
    d.text(455, 64, "about how many turns would be left after it", 13)
    d.text(440, 382, "Real positions and scores, from the end of the solution at the top of the page.", 13)
    starts = [scene * k for k in range(len(scenes))]
    d.edge([(196, 205), (232, 205)], [(t + .3, t + .9) for t in starts])
    d.edge([(676, 205), (712, 205)], [(t + 2.5, t + 3.0) for t in starts])
    spot = lambda a: (274 + 72 * (a // 2 % 6), 100 + 62 * (a % 2) + 134 * (a // 12))
    for a in range(24):
        x, y = spot(a)
        d.back.append(f'<rect x="{x - 33}" y="{y - 13}" width="66" height="54" rx="9" fill="{PANEL}"/>')
        d.front.append(f'<circle cx="{x - 12}" cy="{y + 4}" r="7.5" fill="{HEX[ACTIONS[a][0]]}"/>')
        d.text(x + 11, y + 10, arrow(a), 18, TEXT)
    for t, choice in zip(starts, scenes):
        state, scores, end = choice["state"], choice["scores"], t + scene - .4
        after = [turned(state, a) for a in range(24)]
        pick = next((a for a in range(24) if after[a] == SOLVED), min(range(24), key=lambda a: scores[a]))
        d.front.append(f'<g class="{d.lit([(t + .05, end)], .2, .3)}" opacity="0">{small_solid(105, 205, 66, state)}</g>')
        for a in range(24):
            x, y = spot(a)
            d.front.append(f'<g class="{d.lit([(t + 1.0 + .03 * a, end)], .15, .3)}" opacity="0">'
                           + label(x, y + 32, f"{max(0, scores[a]):.1f}", 14, GREEN if a == pick else MUTED, weight=600) + "</g>")
        x, y = spot(pick)
        d.front.append(f'<g class="{d.lit([(t + 2.4, end)], .2, .3)}" opacity="0">'
                       f'<rect x="{x - 33}" y="{y - 13}" width="66" height="54" rx="9" fill="none" stroke="{GREEN}" stroke-width="2.5"/></g>')
        d.front.append(f'<g class="{d.lit([(t + 2.9, end)], .2, .3)}" opacity="0">{small_solid(795, 205, 66, after[pick])}'
                       + label(795, 318, "solved!" if after[pick] == SOLVED else "lowest score", 16, GREEN, weight=600) + "</g>")
    d.save()


def learning(data):
    walk, guesses = data["walk"]["states"], data["walk"]["guesses"]
    beat, start = 1.6, .6
    total = start + beat * len(walk) + 2.6
    d = Diagram("learning", 880, 350, total, "A scramble gives every position on the way a number: how many turns it took to get there")
    d.text(440, 40, "The first hour: learning by counting", 18, TEXT, weight=600)
    d.text(440, 62, "It scrambles a solved megaminx, and every position on the way becomes a lesson", 13)
    spot = lambda k: 74 + 122 * k
    d.front.append(small_solid(spot(0), 150, 40, SOLVED) + label(spot(0), 222, "solved", 14, GREEN, weight=600))
    d.text(20, 262, "turns so far", 13, GREEN, "start")
    d.text(20, 292, "its guess", 13, GOLD, "start")
    for k, (state, guess) in enumerate(zip(walk, guesses), 1):
        t = start + beat * (k - 1)
        d.edge([(spot(k) - 76, 150), (spot(k) - 47, 150)], [(t, t + .5)])
        d.front.append(f'<g class="{d.lit([(t + .4, total - .5)], .2, .3)}" opacity="0">{small_solid(spot(k), 150, 40, state)}'
                       + label(spot(k), 262, str(k), 18, GREEN, weight=600) + "</g>")
        d.front.append(f'<g class="{d.lit([(t + 1.0, total - .5)], .2, .3)}" opacity="0">' + label(spot(k), 292, f"{guess:.1f}", 18, GOLD, weight=600) + "</g>")
    d.text(440, 330, "Training nudges each guess towards the turns so far. No one shows it how to solve anything.", 13)
    d.save()


def lookahead():
    d = Diagram("lookahead", 880, 270, 7, "Learning by looking ahead: a position is one turn further than the best one it can reach")
    d.text(440, 40, "After that: learning by looking ahead", 18, TEXT, weight=600)
    for x, name, lines, t in ((130, "A position", ["its guess: 21.4"], .2), (440, "All 24 turns", ["scored by an older copy", "the best says 18.9"], 1.9),
                              (750, "The goal", ["18.9 + 1 = 19.9", "so 21.4 was too high"], 3.6)):
        d.node(x, 130, 220, 96, name, lines, lit=[(t, t + 1.1)])
    d.edge([(240, 130), (328, 130)], [(1.0, 2.0)])
    d.edge([(550, 130), (638, 130)], [(2.7, 3.7)])
    d.edge([(750, 178), (750, 222), (130, 222), (130, 180)], [(4.4, 6.2)], dashed=True)
    d.text(440, 246, "nudge its guess towards the goal (made-up numbers)", 13)
    d.save()


def conv(data):
    f = data["filter"]
    likes, colours, places = np.array(f["likes"]), f["colours"], f["places"]
    count = len(colours)
    rows = [[likes[s][colours[(i + s - 1) % count]] for s in range(3)] for i in range(count)]
    sums = [places[i] + sum(rows[i]) for i in range(count)]
    beat, start = 1.4, .4
    total = start + count * beat + 2.6
    d = Diagram("conv", 880, 400, total, "One filter sliding round one circle")
    for x, words, under in ((130, "One circle", "its 15 dots, on a scrambled megaminx"), (450, f"Filter #{f['number']}", "its liking for each colour in each slot"),
                            (752, "Its output", "one number for each dot")):
        d.text(x, 40, words, 16, TEXT, weight=600)
        d.text(x, 61, under, 13)
    radius, cy, step = 98, 212, 360 / count
    point = lambda cx, i: (cx + radius * math.sin(math.radians(i * step)), cy - radius * math.cos(math.radians(i * step)))
    for cx in (130, 752):
        d.back.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{LINE}" stroke-width="2"/>')
    arc = " ".join(f"{x:.1f} {y:.1f}" for x, y in (point(130, i / 4) for i in range(-4, 5)))
    frames = [(0, "transform:rotate(0deg)")]
    for i in range(1, count):
        frames += [(start + i * beat - .25, f"transform:rotate({step * (i - 1):g}deg)"), (start + i * beat, f"transform:rotate({step * i:g}deg)")]
    frames += [(total - .6, f"transform:rotate({360 - step:g}deg)"), (total, "transform:rotate(360deg)")]
    d.css.append(f".turn{{transform-origin:130px {cy}px}}")
    d.back.append(f'<g class="turn {d.animate(frames)}"><polyline points="{arc}" fill="none" stroke="{GOLD}" stroke-opacity=".35" stroke-width="36" '
                  f'stroke-linecap="round" stroke-linejoin="round"/><circle cx="130" cy="{cy - radius}" r="16" fill="none" stroke="{GOLD}" stroke-width="3"/></g>')
    for i, colour in enumerate(colours):
        x, y = point(130, i)
        d.front.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{HEX[colour]}"/>')
        x, y = point(752, i)
        d.back.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="{TILE}"/>')
    left, top, w, h, peak = 322, 112, 27, 32, np.abs(likes).max()
    for c in range(12):
        d.front.append(f'<circle cx="{left + w * c + w / 2}" cy="{top - 14}" r="7" fill="{HEX[c]}"/>')
    for s, name in enumerate(("before", "this dot", "after")):
        d.text(left - 8, top + h * s + 21, name, 12, anchor="end")
        for c in range(12):
            v = likes[s][c]
            shade = f'fill="{"#ff963c" if v > 0 else "#4696ff"}" fill-opacity="{.08 + .8 * abs(v) / peak:.2f}"'
            d.back.append(f'<rect x="{left + w * c + 1}" y="{top + h * s + 1}" width="{w - 2}" height="{h - 2}" rx="4" {shade}/>')
            d.text(left + w * c + w / 2, top + h * s + 20, f"{v:.1f}".replace("-0.0", "0.0").replace("-", "−"), 10, TEXT)
    most = max(max(sums), .01)
    for i in range(count):
        a, b, out = start + i * beat, start + (i + 1) * beat - .25, max(sums[i], 0)
        boxes = "".join(f'<rect x="{left + w * c}" y="{top + h * s}" width="{w}" height="{h}" rx="5" fill="none" stroke="{TEXT}" stroke-width="2.5"/>'
                        for s, c in enumerate(colours[(i + s - 1) % count] for s in range(3)))
        work = label(450, 254, "  ".join(f"{v:+.1f}" for v in rows[i]) + f"   and this place {places[i]:+.1f}", 14, TEXT)
        work += label(450, 284, f"= {sums[i]:+.1f}" + ("" if sums[i] > 0 else ", below zero, so 0"), 18, GREEN if sums[i] > 0 else MUTED, weight=600)
        d.front.append(d.during(a, b, boxes + work))
        x, y = point(752, i)
        frames = [(0, "opacity:0"), (a + .5, "opacity:1"), (total - .3, "opacity:0"), (total, "opacity:0")]
        d.front.append(f'<g class="{d.animate(frames, timing="step-end")}" opacity="0"><circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="{GREEN}" '
                       f'fill-opacity="{.06 + .85 * out / most:.2f}" stroke="{GREEN}" stroke-opacity=".5"/>'
                       + label(x, y + 4, f"{out:.1f}" if out else "0", 11, BACKDROP if out > most * .45 else TEXT, weight=600) + "</g>")
    d.text(440, 352, f"A real circle ({FACE_NAMES[f['circle']]}) and a real filter. Nobody chose its numbers: training did.", 14, TEXT)
    d.text(440, 376, "It slides round all 12 circles like this, and so do the 31 others. (The dots are spaced evenly here to keep it simple.)", 13)
    d.save()


def network(data):
    scenes = [(data["state"], data["guesses"][0])] + [(c["state"], 1 + max(0, min(c["scores"]))) for c in data["choices"]]
    scene, mid = 3.2, 170
    d = Diagram("network", 880, 440, scene * len(scenes), "120 colours go in, pass through three circle blocks and dense layers, and 24 scores come out")
    starts = [scene * k for k in range(len(scenes))]
    d.text(125, 36, "120 colours", 16, TEXT, weight=600)
    for t, (state, guess) in zip(starts, scenes):
        d.front.append(f'<g class="{d.lit([(t + .05, t + scene - .4)], .2, .25)}" opacity="0">{small_circles(125, mid, .43, state)}</g>')
        d.front.append(f'<g class="{d.lit([(t + 1.9, t + scene - .4)], .2, .25)}" opacity="0">'
                       + label(806, mid + 12, f"{guess:.1f}", 36, GOLD, weight=700) + "</g>")
    d.edge([(240, mid), (270, mid)], [(t + .3, t + .8) for t in starts])
    for i in range(3):
        x = 316 + 104 * i
        d.node(x, mid, 84, 120, f"Block {i + 1}", ["32", "filters"], "rl", lit=[(t + .7 + .25 * i, t + .88 + .25 * i) for t in starts])
        d.edge([(x + 42, mid), (x + 60, mid)])
    d.node(652, mid, 136, 120, "Dense layers", ["1,024 numbers", "see every dot"], "rl", lit=[(t + 1.5, t + 1.7) for t in starts])
    d.edge([(720, mid), (752, mid)], [(t + 1.65, t + 2.1) for t in starts])
    d.text(806, 36, "24 scores", 16, TEXT, weight=600)
    d.text(806, mid + 40, "the lowest + 1:", 13)
    d.text(806, mid + 57, "turns left", 13)
    d.back.append(f'<path d="M274 {mid + 62}L60 296M566 {mid + 62}L820 296" stroke="{LINE}" stroke-dasharray="4 5"/>')
    d.back.append(f'<rect x="40" y="296" width="800" height="122" rx="16" fill="{PANEL}" fill-opacity=".5" stroke="{TILE}" stroke-width="1.5"/>')
    d.text(60, 322, "Inside a block", 14, TEXT, "start", 600)
    for x, w, title, lines in ((165, 200, "Slide", ["3-wide filters go round", "all twelve circles"]),
                               (420, 190, "Merge", ["each dot combines what", "its two sides found"]),
                               (675, 200, "Add", ["the result is added to", "what the dot already knew"])):
        d.node(x, 368, w, 76, title, lines)
    d.edge([(265, 368), (323, 368)])
    d.edge([(515, 368), (573, 368)])
    d.save()


def search(data):
    ranks, width, turns = data["ranks"], data["width"], len(data["plan"])
    beat, start = min(.3, 20 / turns), .5
    total = start + beat * turns + 3.0
    d = Diagram("search", 880, 470, total, f"Beam search on a real scramble: where the winning path ranked among the {width:,} positions kept at each turn")
    d.text(440, 38, "A real search, turn by turn", 18, TEXT, weight=600)
    d.text(440, 60, f"Each column is the {width:,} best positions at that turn, the network's favourite at the top", 13)
    left, right, top, bottom = 96, 850, 92, 352
    gap = (right - left - 30) / max(1, turns - 1)
    x = lambda k: left + 15 + gap * k
    y = lambda rank: top + 10 + (bottom - top - 20) * math.log10(rank) / math.log10(width)
    for rank in (1, 10, 100, 1000, width):
        d.text(left - 12, y(rank) + 4, f"{rank:,}", 12, anchor="end")
        d.back.append(f'<path d="M{left} {y(rank):.1f}H{right}" stroke="{TILE}"/>')
    d.text(0, 0, "place in the beam", 12, extra=f' transform="translate(34 {(top + bottom) / 2}) rotate(-90)"')
    points = [(x(k), y(rank)) for k, rank in enumerate(ranks)] + [(x(turns - 1), y(1))]
    for k in range(turns):
        t = start + beat * k
        cls = d.animate([(0, "opacity:0"), (t, "opacity:0"), (t + .12, "opacity:1"), (total - .5, "opacity:1"), (total - .1, "opacity:0"), (total, "opacity:0")])
        if (k + 1) % (5 if turns < 60 else 10) == 0:
            d.text(x(k), bottom + 20, str(k + 1), 12)
        d.back.append(f'<rect class="{cls}" opacity="0" x="{x(k) - gap * .4:.1f}" y="{top}" width="{gap * .8:.1f}" height="{bottom - top}" rx="3" fill="{BLUE}" fill-opacity=".16"/>')
        if k:
            (ax, ay), (bx, by) = points[k - 1], points[k]
            d.front.append(f'<path class="{cls}" opacity="0" d="M{ax:.1f} {ay:.1f}L{bx:.1f} {by:.1f}" stroke="{GOLD}" stroke-width="2.5"/>')
        last = k == turns - 1
        d.front.append(f'<circle class="{cls}" opacity="0" cx="{points[k][0]:.1f}" cy="{points[k][1]:.1f}" r="4" fill="{GREEN if last else GOLD}"/>')
        words = f"turn {turns}: solved!" if last else f"turn {k + 1}: the winning path is number {ranks[k]:,}"
        d.front.append(d.during(t, total - .3 if last else t + beat, label(440, 424, words, 15, GREEN if last else TEXT, weight=600)))
    d.text(440, bottom + 42, "turn", 12)
    d.text(440, 452, f"Gold: the path that ends up solving it. Its lowest place was {max(ranks):,}, so keeping only the favourite would have lost it.", 13)
    d.save()


def progress(data):
    """How the share solved without search grew during training, for both networks."""
    runs = [(run, name, colour, data["training"][run]) for run, name, colour in
            (("circles", "Circle CNN", GREEN), ("mlp", "Plain network", BLUE)) if run in data["training"]]
    lengths = runs[0][3]["lengths"]
    frames_count = 1 + max(len(r[3]["history"]) for r in runs)
    tick = .28
    total = tick * frames_count + 2.8
    d = Diagram("progress", 880, 370, total, "The share of test scrambles solved without search, by scramble length, during training")
    d.text(40, 44, "Learning, without any search", 18, TEXT, "start", 600)
    d.text(40, 66, "Test scrambles solved by taking the single best turn each time", 13, anchor="start")
    base, high, wide = 312, 200, 24
    d.css.append(".grow{transform-box:fill-box;transform-origin:center bottom}")
    for share in (0, 50, 100):
        y = base - high * share / 100
        d.back.append(f'<path d="M78 {y}H846" stroke="{TILE}"/>')
        d.text(68, y + 4, f"{share}%", 12, anchor="end")
    for r, (_, name, colour, run) in enumerate(runs):
        d.front.append(f'<rect x="{470 + 130 * r}" y="33" width="12" height="12" rx="3" fill="{colour}"/>' + label(488 + 130 * r, 44, name, 13, anchor="start"))
        history = [[0, [0] * len(lengths)]] + run["history"]
        for i in range(len(lengths)):
            x = 92 + 76 * i + (wide + 4) * r
            frames = [(tick * k, f"transform:scaleY({shares[i] / 100:.2f})") for k, (_, shares) in enumerate(history)]
            frames += [(total - .5, frames[-1][1]), (total, "transform:scaleY(0)")]
            last = history[-1][1][i]
            d.front.append(f'<rect class="grow {d.animate(frames)}" x="{x}" y="{base - high}" width="{wide}" height="{high}" rx="3" fill="{colour}" '
                           f'style="transform:scaleY({last / 100})"/>')
            d.front.append(f'<g class="{d.lit([(tick * frames_count, total - .5)], .2, .3)}" opacity="0">'
                           + label(x + wide / 2, base - high * last / 100 - 6, str(last), 11, TEXT, weight=600) + "</g>")
    for i, length in enumerate(lengths):
        d.text(92 + 76 * i + wide + 2, base + 20, str(length), 13, TEXT)
    d.text(462, 354, "random turns in the scramble", 13)
    longest = max(runs, key=lambda r: len(r[3]["history"]))[3]["history"]
    for k, minutes in enumerate([0] + [m for m, _ in longest]):
        d.front.append(d.during(tick * k, tick * (k + 1) if k < len(longest) else total, label(846, 50, f"{minutes:.0f} min", 24, GOLD, "end", 700)))
    d.save()


# ---------------------------------------------------------------- how the programs fit together

def pipeline():
    d = Diagram("pipeline", 880, 430, 8, "Training saves the network, which the other programs read")
    d.node(125, 215, 180, 72, "rl.train", ["trains the network"], lit=[(0, .7), (6.8, 7.4)])
    d.node(405, 160, 220, 72, "latest.pt", ["saved every minute"], "file", lit=[(1.5, 2.2)])
    d.node(405, 340, 220, 72, "live.pt", ["saved every 5 seconds"], "file", lit=[(1.5, 2.2)])
    for y, name, line in ((70, "rl.evaluate", "scores it without search"), (145, "rl.search", "scores it with beam search"),
                          (220, "game.play --player ai", "watch it solve one"), (295, "rl.look_inside", "draws the brain page"),
                          (370, "rl.watch", "watch 100 during training")):
        d.node(735, y, 230, 62, name, [line], lit=[(3.2, 5)])
    out, use = [(.5, 1.8)], [(2.2, 3.5)]
    d.edge([(215, 215), (255, 215), (255, 160), (293, 160)], out)
    d.edge([(215, 215), (255, 215), (255, 340), (293, 340)], out)
    for y in (70, 145, 220, 295):
        d.edge([(515, 160), (566, 160), (566, y), (618, y)], use)
    d.edge([(515, 340), (566, 340), (566, 370), (618, 370)], use)
    d.edge([(405, 124), (405, 50), (125, 50), (125, 177)], [(5.2, 7)], dashed=True)
    d.text(265, 40, "--resume continues a stopped run", 13)
    d.save()


def training_loop():
    dwell, travel = .75, .65
    step = dwell + travel
    total = 2 * 6 * step + 2.4
    d = Diagram("training-loop", 880, 410, total, "The training loop: scramble, set the goals, step back, learn, repeat")
    places = [(150, 85), (440, 85), (730, 85), (730, 225), (440, 225), (150, 225)]
    stages = [("Scramble", ["hundreds of solved ones,", "up to 60 random turns"]),
              ("Set the goals", ["count the turns, or look", "one turn ahead"]),
              ("Step back", ["undo a random turn, to ask", "what that turn is worth"]),
              ("Learn", ["move its scores towards", "the goals"]),
              ("Refresh", ["every 200 steps, update the", "copy that looks ahead"]),
              ("Out of time?", ["set with --minutes"])]
    last = 2 * 6 * step
    for i, ((x, y), (name, lines)) in enumerate(zip(places, stages)):
        d.node(x, y, 212, 90, name, lines, lit=[((i + 6 * lap) * step, (i + 6 * lap) * step + dwell) for lap in (0, 1)])
    ends = [[(256, 85), (332, 85)], [(546, 85), (622, 85)], [(730, 130), (730, 178)],
            [(624, 225), (548, 225)], [(334, 225), (258, 225)], [(150, 180), (150, 132)]]
    for i, points in enumerate(ends):
        runs = [((i + 6 * lap) * step + dwell - .2, (i + 6 * lap + 1) * step + .15) for lap in (0, 1)]
        d.edge(points, runs[:1] if i == 5 else runs)
    d.edge([(150, 270), (150, 350), (333, 350)], [(last - travel - .2, last + .25)])
    d.node(440, 350, 212, 66, "Finished", ["saves latest.pt"], lit=[(last + .1, last + 1.7)])
    d.text(162, 161, "no", 13, anchor="start")
    d.text(162, 305, "yes", 13, anchor="start")
    d.save()


def watching():
    d = Diagram("watching", 880, 260, 5, "Training writes live.pt, and the window reads it")
    for x, w, name in ((20, 220, "Training program"), (470, 390, "Window program")):
        d.back.append(f'<rect x="{x}" y="24" width="{w}" height="170" rx="16" fill="{PANEL}" fill-opacity=".45" stroke="{TILE}" stroke-width="1.5"/>')
        d.text(x + 18, 52, name, 14, anchor="start", weight=600)
    d.node(130, 125, 170, 72, "rl/train.py", ["keeps training"], lit=[(.1, .7)])
    d.node(355, 125, 150, 72, "live.pt", ["weights and stats"], "file", lit=[(1.3, 1.9)])
    d.node(570, 125, 166, 72, "rl/live.py", ["loads the new network"], lit=[(2.9, 3.4)])
    d.node(765, 125, 160, 72, "rl/watch.py", ["solves 100 at a time"], lit=[(3.9, 4.5)])
    d.edge([(215, 125), (278, 125)], [(.5, 1.6)])
    d.edge([(430, 125), (485, 125)], [(2.1, 3.1)])
    d.edge([(653, 125), (683, 125)], [(3.3, 4.2)])
    d.text(570, 228, "checks for a new one every second", 13)
    d.text(130, 228, "writes every 5 seconds or so", 13)
    for x, period in ((130, 5), (570, 1)):
        cls = d.animate([(0, "opacity:1"), (period * .12, "opacity:1"), (min(period * .6, 1), "opacity:.15"), (period, "opacity:.15")], period)
        d.front.append(f'<circle class="{cls}" cx="{x}" cy="206" r="4" fill="{GREEN}"/>')
    d.save()


def find_imports():
    """What each file imports from the project, read from the code: {file: {file: only when needed}}."""
    files = {f"{folder}.{path.stem}": f"{folder}/{path.name}" for folder in ("game", "rl")
             for path in (ROOT / folder).glob("*.py") if path.stem != "__init__"}
    found = {}
    for module, name in files.items():
        found[name] = {}
        for indent, target in re.findall(r"^( *)(?:from|import) ((?:game|rl)\.\w+)", (ROOT / name).read_text(encoding="utf-8"), re.M):
            found[name][files[target]] = bool(indent) and found[name].get(files[target], True)
    return found


def dependencies():
    """The programs on the left and what each one uses, read from the import lines."""
    imports = find_imports()
    columns = ((150, ["game/play.py", "rl/train.py", "rl/watch.py", "rl/evaluate.py", "rl/search.py", "rl/look_inside.py", "rl/tune.py",
                     "rl/export_web.py"]),
               (440, ["rl/live.py", "rl/network.py", "rl/env.py", "rl/brain_page.py"]),
               (730, ["game/rules.py", "game/view.py", "game/view_circles.py", "game/view_megaminx.py", "game/view_grid.py", "game/style.py"]))
    spots = {}
    for x, names in columns:
        for i, name in enumerate(names):
            spots[name] = x, 100 + i * 66 + (66 if len(names) == 4 else 0)
    assert set(spots) == set(imports), set(spots) ^ set(imports)
    roots, hold = columns[0][1], 2.6
    d = Diagram("dependencies", 880, 656, hold * len(roots), "Which files each program uses")
    for x, words in ((150, "Programs"), (440, "Learning"), (730, "The game")):
        d.text(x, 44, words, 16, TEXT, weight=600)
    for name, (x, y) in spots.items():
        kind = name.split("/")[0]
        d.front.append(f'<rect x="{x - 95}" y="{y - 22}" width="190" height="44" rx="11" fill="{PANEL}" stroke="{KINDS[kind]}" stroke-opacity=".55" stroke-width="1.5"/>')
        d.text(x, y + 5, name, 14, KINDS[kind], weight=600)
    for i, root in enumerate(roots):
        # Everything it needs, directly or through another file
        needed, queue = {root: False}, [root]
        while queue:
            here = queue.pop(0)
            for other, lazy in imports[here].items():
                if not lazy and other not in needed:
                    needed[other] = False
                    queue.append(other)
        for other, lazy in imports[root].items():
            if lazy:
                needed.setdefault(other, True)
        x, y = spots[root]
        parts = f'<rect x="{x - 95}" y="{y - 22}" width="190" height="44" rx="11" fill="{GREEN}" fill-opacity=".14" stroke="{GREEN}" stroke-width="3"/>'
        for other, lazy in needed.items():
            if other == root:
                continue
            ox, oy = spots[other]
            dash = ' stroke-dasharray="5 5"' if lazy else ""
            parts += f'<rect x="{ox - 95}" y="{oy - 22}" width="190" height="44" rx="11" fill="{GREEN}" fill-opacity=".07" stroke="{GREEN}" stroke-width="2"{dash}/>'
            if ox > x and other in imports[root]:
                bend = (x + 95 + ox - 95) / 2 if ox - x < 400 else None
                path = (f"M{x + 95} {y}C{bend} {y} {bend} {oy} {ox - 95} {oy}" if bend else
                        f"M{x + 95} {y}C{x + 125} {y} {x + 125} 78 {x + 175} 78H{ox - 175}C{ox - 125} 78 {ox - 125} {oy} {ox - 95} {oy}")
                parts += f'<path d="{path}" fill="none" stroke="{GREEN}" stroke-opacity=".75" stroke-width="2"{dash}/>'
        d.back.append(f'<g class="{d.lit([(hold * i + .05, hold * (i + 1) - .4)], .2, .3)}" opacity="0">{parts}</g>')
    d.back.reverse()
    d.text(440, 640, "Lit up: everything the program needs. Lines: what it imports itself. Dashed: loaded only when it's used.", 13)
    d.save()


def main():
    import pygame
    pygame.font.init()
    if "--refresh" in sys.argv:
        collect()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for draw in (hero, decision, learning, conv, network, search, progress):
        draw(data)
    for draw in (lookahead, pipeline, training_loop, watching, dependencies):
        draw()


if __name__ == "__main__":
    main()
