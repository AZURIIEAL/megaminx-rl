"""Draws the page that rl.look_inside writes: pictures, tables and explanations, from saved results."""

from html import escape

import numpy as np
import torch

from game.rules import FACE_NAMES as COLOUR_NAMES
from game.rules import FACES, MegaminxGame
from game.style import COLOURS
from game.view_circles import CENTRES, HOME, RADII, SIZES
from rl.env import Batch
from rl.look_inside import BLOCKS, FILTERS, GROUPS, LONGEST, PLACES, TEST_LENGTHS, hear, turns_left

SLOTS = ["before", "this dot", "after"]

# The game's colours
BACKDROP, PANEL, TILE, TEXT, MUTED = "#16181f", "#23262f", "#30343f", "#eef1f8", "#a2a9ba"
GREEN, RED, GOLD = "#6ef5aa", "#ff5260", "#ffcd60"
WARM, COOL = (255, 150, 60), (70, 150, 255)
HEX = ["#%02x%02x%02x" % c for c in COLOURS]


# ---------------------------------------------------------------- drawing

def tint(rgb, amount):
    base = (48, 52, 63)  # TILE
    return "#%02x%02x%02x" % tuple(round(b + (c - b) * amount) for b, c in zip(base, rgb))


def heat(value, scale):
    """Orange for positive, blue for negative, dark for zero."""
    return tint(WARM if value > 0 else COOL, min(abs(value) / scale, 1.0) if scale else 0.0)


RINGS = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>' for (x, y), r in zip(CENTRES, RADII))


def circles_svg(fills, size, place=None, dot=1.0):
    """The twelve circles with one fill per dot, `dot` times the usual size. If `place` (dot * 2 + side) is given, it and its neighbours stand out."""
    marked, arc = (), ""
    if place is not None:
        middle, side = divmod(int(place), 2)
        circle, before, after = PLACES[middle][side]
        marked = (before, middle, after)
        if circle is not None:
            (x, y), r = CENTRES[circle], RADII[circle]
            arc = f'<circle class="on" cx="{x:.1f}" cy="{y:.1f}" r="{r}"/>'
    dots = []
    for i, (x, y) in enumerate(HOME):
        kind = "" if place is None else "no" if i not in marked else "it" if i == marked[1] else "by"
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{SIZES[i] * dot * (1.35 if i in marked else 1):.1f}" fill="{fills[i]}"'
                    + (f' class="{kind}"' if kind else "") + "/>")
    return (f'<svg class="rings" width="{size}" height="{size}" viewBox="-272 -272 544 544">'
            f'<use href="#rings"/>{arc}{"".join(dots)}</svg>')


def position_svg(state, size, **options):
    return circles_svg([HEX[c] for c in state], size, **options)


def weights_table(values, scale, numbers):
    """One filter's 3 x 12 table: a row for each slot, a column for each colour."""
    head = "".join(f'<th><span class="dot" style="background:{c}"></span></th>' for c in HEX)
    rows = "".join(
        f"<tr><th>{slot}</th>" + "".join(
            f'<td style="background:{heat(v, scale)}" title="{COLOUR_NAMES[k]}, {slot}: {v:+.2f}">'
            f'{f"{v:+.1f}" if numbers else ""}</td>' for k, v in enumerate(values[s])) + "</tr>"
        for s, slot in enumerate(SLOTS))
    return f'<table class="weights{"" if numbers else " small"}"><tr><th></th>{head}</tr>{rows}</table>'


def describe(values, count=3):
    """The strongest weights, in words."""
    spots = ["just before it", "on the dot itself", "just after it"]
    return [f"{'likes' if values.flat[i] > 0 else 'dislikes'} <b>{COLOUR_NAMES[i % FACES]}</b> "
            f"{spots[i // FACES]} ({values.flat[i]:+.1f})" for i in map(int, np.argsort(-np.abs(values).ravel())[:count])]


def scale_key(negative=True):
    stops = "".join(f'<span style="background:{heat(v, 1)}"></span>'
                    for v in ([-1, -.5, 0, .5, 1] if negative else [0, .33, .66, 1]))
    left, right = ("dislikes", "likes") if negative else ("silent (0)", "fires hard")
    return f'<div class="scale">{left} {stops} {right}</div>'


def bar(share, width, colour):
    return f'<div class="bar" style="width:{max(share, 0) * width:.0f}px;background:{colour}"></div>'


def code(text):
    return f"<details><summary>How the script does this</summary><pre>{escape(text.strip())}</pre></details>"


CSS = f"""
body {{ background:{BACKDROP}; color:{TEXT}; font:15px/1.6 system-ui, sans-serif; margin:0; }}
main {{ max-width:1120px; margin:auto; padding:24px 24px 80px; }}
nav {{ position:sticky; top:0; background:{BACKDROP}ee; padding:10px 0; z-index:2;
       border-bottom:1px solid {TILE}; display:flex; flex-wrap:wrap; gap:6px 18px; font-size:13px; }}
nav a {{ color:{MUTED}; text-decoration:none; }} nav a:hover {{ color:{TEXT}; }}
h1 {{ margin:28px 0 4px; font-size:30px; }}
h2 {{ margin:56px 0 8px; padding-top:20px; border-top:1px solid {TILE}; font-size:24px; scroll-margin-top:40px; }}
h3 {{ margin:28px 0 6px; font-size:17px; }}
p, li {{ color:#c4cde0; max-width:780px; }} b {{ color:{TEXT}; }} p a {{ color:{GOLD}; }}
.lead {{ font-size:17px; color:{MUTED}; }}
.box {{ background:{PANEL}; border-left:3px solid {GOLD}; border-radius:6px; padding:10px 16px; margin:16px 0; max-width:780px; }}
.box.plain {{ border-color:{GREEN}; }} .box.warn {{ border-color:{RED}; }}
.box h4 {{ margin:0 0 4px; font-size:13px; text-transform:uppercase; letter-spacing:.05em; color:{MUTED}; }}
.box p, .box li {{ margin:4px 0; }}
.cards {{ display:flex; flex-wrap:wrap; gap:10px; }}
.card {{ background:{PANEL}; border-radius:8px; padding:8px 10px; }}
.card h5 {{ margin:0 0 4px; font-size:13px; }}
.card small {{ display:block; color:{MUTED}; font-size:11px; line-height:1.4; margin-top:4px; }}
.card.star {{ outline:2px solid {GOLD}; }}
.row {{ display:flex; gap:24px; align-items:center; flex-wrap:wrap; }} .row .box {{ flex:1 1 320px; }}
.trio {{ display:flex; gap:6px; }}
.lab {{ font-size:11px; color:{MUTED}; font-weight:400; }}
.scale {{ font-size:12px; color:{MUTED}; margin:10px 0; }}
.scale span {{ display:inline-block; width:14px; height:14px; vertical-align:middle; }}
.dot {{ display:inline-block; width:12px; height:12px; border-radius:50%; vertical-align:middle; }}
table {{ border-collapse:collapse; }}
.results td, .results th {{ padding:3px 12px; text-align:left; }} .results th {{ color:{MUTED}; font-weight:500; }}
.weights td {{ width:34px; height:28px; text-align:center; font:12px ui-monospace, monospace; border:1px solid {PANEL}; }}
.weights th {{ font-size:11px; font-weight:400; color:{MUTED}; text-align:right; padding:0 6px 0 0; white-space:nowrap; }}
.weights tr:first-child th {{ text-align:center; padding:2px; }}
.weights.small td {{ width:17px; height:14px; padding:0; }} .weights.small th {{ font-size:10px; }}
.weights.small .dot {{ width:8px; height:8px; }}
svg {{ max-width:100%; }}
.rings {{ height:auto; }}
#rings circle, .rings .on {{ fill:none; stroke:#4c5468; stroke-width:1.5; }}
.rings .on {{ stroke:{GOLD}; stroke-width:4; opacity:.6; }}
.rings .it {{ stroke:{GOLD}; stroke-width:4; }} .rings .by {{ stroke:{TEXT}; stroke-width:3; }} .rings .no {{ opacity:.28; }}
.bar {{ height:10px; border-radius:3px; }}
.flow {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:14px 0; font-size:13px; }}
.flow div {{ background:{PANEL}; border-radius:6px; padding:6px 10px; text-align:center; }}
.flow .here {{ outline:2px solid {GOLD}; }} .flow i {{ color:{MUTED}; font-style:normal; }}
details {{ margin:12px 0; max-width:780px; }} summary {{ cursor:pointer; color:{MUTED}; font-size:13px; }}
pre {{ background:{PANEL}; padding:12px; border-radius:6px; overflow:auto; font-size:12px; }}
dl {{ max-width:780px; }} dt {{ font-weight:600; margin-top:12px; }} dd {{ margin:2px 0 0 0; color:#c4cde0; }}
"""


# ---------------------------------------------------------------- the sections

def section_start(network, data, state, maps, best):
    # One of the filters that matter most, where it fires hardest on this cube
    which = max(best, key=lambda f: maps[0][:, :, f].max())
    place = int(maps[0][:, :, which].argmax())
    dot, side = divmod(place, 2)
    _, before, after = PLACES[dot][side]
    trio = [state[before], state[dot], state[after]]
    parts = [data["colours"][which, slot, colour] for slot, colour in enumerate(trio)]
    base = data["places"][which, dot, side]
    total = base + sum(parts)
    lines = "".join(
        f'<tr><td>{slot}</td><td><span class="dot" style="background:{HEX[colour]}"></span> {COLOUR_NAMES[colour]}</td>'
        f"<td><b>{part:+.2f}</b></td></tr>" for slot, colour, part in zip(SLOTS, trio, parts))
    device = next(network.parameters()).device
    guess = turns_left(network, Batch(device), torch.tensor([state], dtype=torch.uint8, device=device)).item()
    flow = "&rarr;".join(
        f'<div{" class=here" if here else ""}>{name}<br><i>{what}</i></div>' for name, what, here in (
            ("120 dots", "one colour each", False), ("block 1", "32 filters", True), ("block 2", "32 filters", False),
            ("block 3", "32 filters", True), ("dense layers", "1,024 numbers", False),
            ("24 scores", "one per turn", False)))
    return f"""
<h2 id="start">0. Start here: how a filter works</h2>
<p>The network gets one position and answers 24 questions at once: <b>if I made this turn, about how many turns
would be left?</b> The turn with the lowest answer looks best. Here is the whole network:</p>
<div class="flow">{flow}</div>
<p>The highlighted blocks are the parts this page looks at. Block 1 is the easiest to understand, because
its input is the megaminx itself, so most of the page is about block 1.</p>

<h3>What the network receives</h3>
<p>It never sees a picture or a 3D shape. It gets <b>120 colours</b>, one for each dot, always in the same order.
This one was scrambled by 70 random turns, and the network's guess for it is <b>{guess:.1f} turns</b>:</p>
{position_svg(state, 330)}
<p>Each of the 12 circles is one face. Turning it slides the 15 dots on the circle, and moves the ten dots of the face itself.</p>

<h3>A filter, worked out by hand</h3>
<p>A <b>filter</b> looks at <b>three dots in a row on one circle</b>: the dot it's sitting on, the one before it and
the one after it. A corner dot is on two circles, so a filter can sit there in two ways. An edge dot is on only one
circle, so its second way is different: there the filter sees the <b>other half of the same edge piece</b>, in both outer slots.
That makes 120 &times; 2 = 240 places to sit.
Here is <b>filter #{which}</b> at the place where it fired hardest here, ringed in gold:</p>
<div class="row">{position_svg(state, 330, place=place)}
<div><table class="results"><tr><th>dot</th><th>colour</th><th>adds</th></tr>{lines}
<tr><td colspan="2">this place's own number</td><td><b>{base:+.2f}</b></td></tr>
<tr><td colspan="2">total</td><td><b>{total:+.2f}</b></td></tr></table>
<p style="max-width:360px">The total is above zero, so it stays as it is. A total below zero would become 0, a step
called <b>ReLU</b>. The network's own output here is {maps[0][dot, side, which]:.2f}.</p></div></div>
<div class="box plain"><h4>In plain words</h4>
<p>A filter likes or dislikes each colour in each of its three slots. It adds those numbers up for the
colours it finds. The more it likes what it sees, the harder it <b>fires</b>.</p>
<p>It then does the same at all 240 places, with the same likes and dislikes. That's why this is called a
<b>circle CNN</b>: the filter slides round the circles, the same way the dots do when you turn a face.</p></div>
<p><b>Nobody chose these numbers.</b> They started out random, and training nudged them thousands of times
towards better guesses. So the only way to know what a filter looks for is to look.</p>
<p>The colours on the rest of the page:</p>{scale_key()}"""


def section_weights(data, best):
    colours = data["colours"]
    favourite = colours.argmax(2)                               # each slot's best-liked colour
    runs = [f for f in range(FILTERS) if len(set(favourite[f])) == 1]
    found = (f"<p><b>{len(runs)} of the 32</b> like the same colour best in all three slots: "
             + ", ".join(f"#{f} ({COLOUR_NAMES[favourite[f][0]]})" for f in runs)
             + ". They look for a run of one colour, which is what a solved face is made of.</p>") if runs else ""

    def card(f, numbers):
        words = "<br>".join(describe(colours[f], 3 if numbers else 1))
        star = " star" if f in best and not numbers else ""
        return (f'<div class="card{star}"><h5>Filter #{f}</h5>'
                f"{weights_table(colours[f], np.abs(colours[f]).max(), numbers)}<small>{words}</small></div>")

    return f"""
<h2 id="weights">1. Read the weights</h2>
<p class="lead">The simplest way to look inside: print the numbers and colour them in.</p>
<div class="box"><h4>What you are looking at</h4>
<p>Each card is one filter of block 1. The rows are its three slots: the dot <b>before</b>, <b>this dot</b> and the dot
<b>after</b>. The columns are the twelve colours. Orange means "I fire more when I see this colour here", and blue means
"I fire less". Hover over a square for its number.</p></div>
<h3>The 5 filters that shift the guess most</h3>
<p>These 5 change the network's answer the most when they're switched off (section 4).</p>
<div class="cards">{"".join(card(f, True) for f in best)}</div>
<div class="box warn"><h4>Some are easy to read, most aren't</h4>
{found}
<p>Most of the others are a mix of likes and dislikes with no clean name. That's normal: training only cares that the <b>whole</b> network guesses well,
never that one filter is easy for a person to read.</p></div>
<h3>All 32 filters of block 1</h3>
<p>Gold outline = one of the 5 above.</p>{scale_key()}
<div class="cards">{"".join(card(f, False) for f in range(FILTERS))}</div>
{code('''
# A dot's colour becomes 32 numbers before the filters see it. Multiplying the two tables
# together gives each filter's real liking for each colour: (32 filters, 3 slots, 12 colours)
weights = network.blocks[0].filters.weight.view(3, 32, 32)      # slot, filter, input
likes = torch.einsum("sfc,kc->fsk", weights, network.colour.weight)
likes = likes - likes.mean(2, keepdim=True)                     # compared with the average colour
''')}"""


def section_maps(state, maps, best):
    blocks = []
    for block in (0, BLOCKS - 1):
        strongest = maps[block].max(1)                          # the stronger of each dot's two sides
        scale = np.quantile(strongest, 0.995)                   # so a few extreme dots don't darken the rest
        blocks.append("<div class='cards'>" + "".join(
            f'<div class="card{" star" if block == 0 and f in best else ""}"><h5>#{f}</h5>'
            f"{circles_svg([tint(WARM, min(v / scale, 1)) for v in strongest[:, f]], 150, dot=1.1)}</div>"
            for f in range(FILTERS)) + "</div>")
    return f"""
<h2 id="maps">2. Activation maps</h2>
<p class="lead">Instead of reading the weights, watch the filters at work on a real position.</p>
<div class="row">{position_svg(state, 330)}
<div class="box"><h4>What you are looking at</h4>
<p>This position went through the network. Each small picture below is one filter's output, laid out on the
same circles. A dot is <b>bright</b> where the filter fired hard, and <b>dark</b> where it stayed silent. This is called
an <b>activation map</b>. Each dot has two sides, so it shows the stronger of the two.</p></div></div>
{scale_key(negative=False)}
<h3>Block 1: straight from the colours</h3>
{blocks[0]}
<div class="box plain"><h4>Why block 3 is different</h4>
<p>A block 1 filter sees 3 neighbouring dots. After each block, every dot merges what its two sides told it, so news
spreads from circle to circle. By block 3, a filter's output can depend on dots far away from it. Its maps
mean things about larger parts of the megaminx, which makes them much harder to name.</p></div>
<h3>Block 3: after the circles have shared what they saw</h3>
{blocks[1]}
{code('''
def keep(module, inputs):       # a "hook": PyTorch calls it every time this layer runs
    saved = inputs[0]           # (positions, 120 dots, 64): 32 filters on each of the dot's 2 sides

network.blocks[0].merge.register_forward_pre_hook(keep)
network(position)               # run it through: keep() is called
''')}"""


def section_favourites(data, best):
    states, blocks = data["states"], []
    for block in (0, BLOCKS - 1):
        values, where, firing = (data[f"{name}{block}"] for name in ("peak", "where", "firing"))
        order = list(best) + [f for f in range(FILTERS) if f not in best] if block == 0 else range(FILTERS)
        cards = []
        for f in order:
            chosen, seen = [], set()
            for i in np.argsort(-values[:, f]):                 # the hardest firings, at different places
                if where[i, f] not in seen:
                    seen.add(where[i, f])
                    chosen.append(i)
                if len(chosen) == 3:
                    break
            pictures = "".join(position_svg(states[i], 170, place=where[i, f], dot=1.1) for i in chosen)
            star = " star" if block == 0 and f in best else ""
            cards.append(f'<div class="card{star}"><h5>#{f} <span class="lab">fires at {firing[f]:.0%} of places</span></h5>'
                         f'<div class="trio">{pictures}</div></div>')
        blocks.append(f"<div class='cards'>{''.join(cards)}</div>")
    return f"""
<h2 id="favourites">3. What excites each filter most</h2>
<p class="lead">One position is just one example. Here we look at {len(states):,}.</p>
<div class="box"><h4>What you are looking at</h4>
<p>We scrambled {len(states):,} megaminxes by 1 to {LONGEST} turns and scored them all. For every position and filter we noted how hard the
filter fired, and where. Each card shows the hardest firings found at 3 different places. The gold
ring is the dot the filter sat on, the white rings are its two neighbours, and the gold line is the circle it was following. Where there is no gold line, it was looking at the two halves of one edge piece.</p></div>
<div class="box"><h4>How to read it</h4>
<p>In block 1, look at the three ringed dots on one card and ask: <b>do the three pictures share colours in the same slots?</b>
Then check them against the likes in section 1.</p>
<p><b>"Fires at X% of places"</b> tells you how picky the filter is.</p></div>
<h3>Block 1</h3><p>The 5 filters from section 1 come first.</p>
{blocks[0]}
<h3>Block 3</h3>
<p>Here the rings only show where the filter <b>sat</b>. By now its input also carries news from other circles, so
the three pictures on a card may seem to have nothing in common.</p>
{blocks[1]}"""


def section_switch_off(data, best):
    normal, off, moved = data["solved"], data["off"], data["moved"]
    count, base, each = len(normal), normal.mean(), off.mean(1)
    # The same scrambles are tried each time, so compare one by one to judge luck
    margin = 2 * float((off.astype(float) - normal).std(1, ddof=1).mean() / np.sqrt(count))
    clear = int((base - each > margin).sum())
    rows = "".join(
        f'<tr><td>#{f}{" &#9733;" if f in best else ""}</td><td>{moved[f]:.2f}</td>'
        f"<td>{bar(moved[f] / moved.max(), 240, GOLD)}</td><td>{each[f]:.1%}</td><td>{(each[f] - base) * 100:+.1f}</td></tr>"
        for f in np.argsort(-moved))
    groups = "".join(
        f"<tr><td>{size} of 32</td><td>{share:.1%}</td><td>{bar(share, 300, GREEN)}</td></tr>"
        for size, share in [(0, base), *zip(GROUPS, data["group_solved"].mean(1))])
    blocks = [float(share) for share in data["block_solved"]]
    least, most = blocks.index(max(blocks)) + 1, blocks.index(min(blocks)) + 1
    layers = "".join(f"<tr><td>{i}</td><td>{share:.1%}</td><td>{bar(share, 300, GREEN)}</td></tr>"
                     for i, share in [*((f"Block {n}", share) for n, share in enumerate(data["block_solved"], 1)), ("All three", float(data["none_solved"]))])
    return f"""
<h2 id="switch">4. Switch it off</h2>
<p class="lead">The most direct test: take a filter out and see what breaks.</p>
<div class="box"><h4>What we did</h4>
<p>The network tried to solve {count:,} megaminxes, scrambled by {TEST_LENGTHS[0]} to {TEST_LENGTHS[-1]} turns. It took its single best turn
each time, without beam search, and solved <b>{base:.1%}</b>. Then it tried the <b>same ones</b> again with one
block 1 filter forced to output 0. Nothing was retrained.</p></div>
<h3>One filter at a time</h3>
<div class="box plain"><h4>What this says about the network</h4>
<ul><li><b>No single filter is essential.</b> The worst one to lose costs {(base - each.min()) * 100:.1f} percentage points.</li>
<li>Changes smaller than about <b>&plusmn;{margin * 100:.1f} points</b> could be luck. <b>{clear}</b> of the 32 filters cost more than that.</li>
<li>So the share solved can't rank the filters well. "Guess moves by" can: it's how far the network's guess shifts, on
average, when that filter goes silent. The 5 starred filters come from it.</li></ul></div>
<details><summary>All 32 filters, by how far the guess moves</summary>
<table class="results"><tr><th>filter</th><th>guess moves by (turns)</th><th></th><th>solved</th><th>change (points)</th></tr>{rows}</table></details>
<h3>Many filters at once</h3>
<p>If one filter doesn't matter, how many can go? Each group size is the average of 3 random choices.</p>
<table class="results"><tr><th>switched off</th><th>solved</th><th></th></tr>{groups}</table>
<p>With all 32 off, the share it solves is <b>{data["group_solved"][-1].mean():.1%}</b>.</p>
<h3>A whole block at once</h3>
<p>Here all 32 filters of one block go silent, so in that block no dot can see its neighbours.</p>
<table class="results"><tr><th>switched off</th><th>solved</th><th></th></tr>{layers}</table>
<div class="box plain"><h4>What this says about the blocks</h4>
<p>Losing block {least} leaves {max(blocks):.1%} solved, and losing block {most} leaves {min(blocks):.1%}. With all three silent, it's working
from the colours alone, and <b>{float(data["none_solved"]):.1%}</b> is what's left.</p>
<p>Each block only <b>adds</b> to what the dots already know, so the colours still reach the dense layers when a block goes silent. But
those layers learned to expect what the blocks add. A big drop shows that this network <b>relies</b> on its circles. It doesn't show
that solving needs them: a network trained without circles from the start finds its own way.</p></div>
{code('''
def switch_off(module, inputs):
    out = inputs[0].clone()
    out[:, :, [17, 17 + 32]] = 0        # filter #17, on both of each dot's sides
    return (out,)                       # what this hook returns replaces the layer's input

network.blocks[0].merge.register_forward_pre_hook(switch_off)     # then solve the same ones again
''')}"""


def chart(data):
    """The network's guess against the scramble length."""
    left, top, wide, high, across = 60, 20, 640, 320, 70
    up = max(45, 5 * int(np.ceil(data["guess_high"].max() / 5)))
    x = lambda v: left + wide * v / across
    y = lambda v: top + high * (1 - v / up)
    path = lambda values: "L".join(f"{x(n):.1f} {y(v):.1f}" for n, v in enumerate(values, 1))
    back = "L".join(reversed(path(data["guess_high"]).split("L")))
    lines = "".join(f'<path d="M{left} {y(v):.1f}H{left + wide}" stroke="{TILE}"/>'
                    f'<text x="{left - 10}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>' for v in range(0, up + 1, 5))
    lines += "".join(f'<text x="{x(v):.1f}" y="{top + high + 22}" text-anchor="middle">{v}</text>'
                     for v in range(0, across + 1, 10))
    return f"""<svg width="740" viewBox="0 0 740 400" font-size="13" fill="{MUTED}" role="img"
 aria-label="The average guess rises with the scramble length at first, then flattens near {data["guess_mean"][-1]:.0f}.">
<rect x="{left}" y="{top}" width="{x(LONGEST) - left:.1f}" height="{high}" fill="{GREEN}" opacity=".06"/>{lines}
<text x="{x(34):.1f}" y="{top + high - 14}" text-anchor="middle" fill="{GREEN}">trained on these</text>
<path d="M{x(0)} {y(0)}L{x(up):.1f} {y(up)}" stroke="{MUTED}" stroke-dasharray="4 5" fill="none"/>
<text x="{x(up) + 10:.1f}" y="{y(up) + 14}">guess = scramble length</text>
<path d="M{path(data["guess_low"])}L{back}Z" fill="{GOLD}" opacity=".18"/>
<path d="M{path(data["guess_mean"])}" stroke="{GOLD}" stroke-width="3" fill="none"/>
<text x="{x(70)}" y="{y(data["guess_mean"][-1]) + 74:.1f}" text-anchor="end" fill="{GOLD}">average guess (band: the middle 80%)</text>
<text x="{left + wide / 2}" y="{top + high + 48}" text-anchor="middle">random turns in the scramble</text>
<text transform="translate(16 {top + high / 2}) rotate(-90)" text-anchor="middle">guess (turns left)</text></svg>"""


def section_guesses(data):
    rows = "".join(f"<tr><td>{n}</td><td>{count:,}</td><td>{mean:.2f}</td><td>{near:.1%}</td></tr>"
                   for n, (count, mean, near) in enumerate(zip(data["true_count"], data["true_mean"], data["true_near"])))
    return f"""
<h2 id="guesses">5. Are its guesses any good?</h2>
<p class="lead">The network has one job: say how many turns are left. For positions near solved, we can check the answer.</p>
<h3>Close to solved: checked against the truth</h3>
<p>Only {int(data["true_count"].sum()):,} positions are within 4 turns of solved, so a computer can list them all and know each true distance.</p>
<table class="results"><tr><th>true distance</th><th>positions</th><th>average guess</th><th>guess within one turn</th></tr>{rows}</table>
<h3>Further away: it loses count</h3>
{chart(data)}
<div class="box"><h4>How to read it</h4>
<p>Training used scrambles of up to {LONGEST} turns. At first the network learned from how many turns each scramble took. After that it
learned by looking one turn ahead: a position should be one turn further than the best one it can reach. Scrambles of 15 turns get {data["guess_mean"][14]:.1f} on average, 30 turns get
{data["guess_mean"][29]:.1f} and 70 turns get {data["guess_mean"][69]:.1f}.</p>
<p>The curve flattens because well mixed is well mixed: after enough turns, more scrambling changes nothing you can see.
The dashed line isn't the truth either. A long scramble can often be solved in fewer turns than it took to make, and nobody
can check the true distance out there.</p></div>
<div class="box plain"><h4>Why it can still solve full scrambles</h4>
<p>The guess only has to be <b>a little</b> lower, on average, for positions that are a little closer. Taking the single best turn
fails on long scrambles, because one wrong guess leads it astray. <b>Beam search</b> keeps the best 4,000 positions or more open at
every turn, so a good path survives even when the network doesn't rank it near the top. Close to solved, the guesses become sharp and lead it home.</p></div>"""


def section_summary(run, steps, best, data):
    likes = data["colours"][best[0]]
    slot, colour = divmod(int(likes.argmax()), FACES)
    return f"""
<h2 id="summary">6. Putting it together</h2>
<ul><li><b>Section 0</b>: a filter adds up its likes for three neighbouring dots on a circle.</li>
<li><b>Section 1</b> shows <b>what each filter likes</b>, straight from its numbers.</li>
<li><b>Section 2</b> shows <b>where</b> the filters fire on one real position.</li>
<li><b>Section 3</b> shows <b>when</b> each filter fires hardest, across thousands of positions.</li>
<li><b>Section 4</b> shows <b>how much it matters</b>: one filter a little, a whole block far more.</li>
<li><b>Section 5</b> shows <b>how good the result is</b>: sharp close to solved, vague far away.</li></ul>
<p>To understand one filter, use sections 1 to 4 together. Take <b>#{best[0]}</b>, the one that shifts the guess most. What it likes
best is <b>{COLOUR_NAMES[colour]}</b> in the "{SLOTS[slot]}" slot. Find it in section 3 and check whether the ringed dots agree.</p>
<h3>Things to try</h3>
<p>Run these in the project folder, with the virtual environment active:</p>
<pre>python -m rl.look_inside --run other          look inside another circle CNN
python -m rl.look_inside --count 2000         more test scrambles: steadier numbers, slower
python -m game.play --player ai               watch the network solve one</pre>
<p class="lab">This page: run "{escape(run)}" after {steps:,} training steps.</p>"""


def section_glossary():
    terms = [
        ("CNN (convolutional neural network)", "A network built from filters that slide over their input, doing the same sum everywhere. "
         "It's mostly used for pictures. Here the filters slide round circles."),
        ("Filter", "A small set of numbers that looks for one pattern. Here: a liking for each colour in each of three neighbouring dots."),
        ("Weights", "The numbers inside the network. Training is the process of adjusting them."),
        ("Fire (activation)", "A filter's output at one place. A high number means it found what it looks for."),
        ("ReLU", "Turns anything below zero into zero, so a filter that finds nothing stays silent."),
        ("Block", "One round of sliding the filters round all twelve circles, then letting each dot merge what its two sides told it."),
        ("Dense layer", "A layer where every output looks at every input. Together they turn all the dots' numbers into the 24 scores."),
        ("Guess", "About how many turns are left. It is one more than the network's lowest score for a turn."),
        ("Beam search", "Solving by keeping many promising positions open at once, instead of betting on the best one."),
        ("Turn", "A fifth of a full turn of one face, in either direction."),
    ]
    return ('<h2 id="glossary">Glossary</h2><dl>'
            + "".join(f"<dt>{escape(name)}</dt><dd>{escape(text)}</dd>" for name, text in terms) + "</dl>")


def page(network, data, run, steps):
    """The whole page, as HTML."""
    position = MegaminxGame(seed=3)
    position.scramble(position.scramble_turns(70))
    device, found = next(network.parameters()).device, []
    handles = [hear(network, block, found) for block in (0, BLOCKS - 1)]
    with torch.no_grad():
        network(torch.tensor([position.state], device=device))
    for handle in handles:
        handle.remove()
    maps = {block: out[0].cpu().numpy() for block, out in zip((0, BLOCKS - 1), found)}       # (120, 2, 32) each
    best = [int(f) for f in np.argsort(-data["moved"])[:5]]
    links = [("start", "0. How a filter works"), ("weights", "1. Read the weights"), ("maps", "2. Activation maps"),
             ("favourites", "3. What excites it"), ("switch", "4. Switch it off"), ("guesses", "5. Its guesses"),
             ("summary", "6. Putting it together"), ("glossary", "Glossary")]
    nav = "".join(f'<a href="#{at}">{name}</a>' for at, name in links)
    weights = sum(p.numel() for p in network.parameters())
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Inside the megaminx solver's brain</title>
<style>{CSS}</style></head><body><main>
<svg width="0" height="0" style="position:absolute"><defs><g id="rings">{RINGS}</g></defs></svg>
<nav>{nav}</nav>
<h1>Inside the megaminx solver's brain</h1>
<p class="lead">This network taught itself how far a megaminx is from solved. Its brain is {weights / 1e6:.1f} million numbers
nobody chose. This page uses five simple experiments to find out what some of those numbers do.</p>
<p>Run <b>{escape(run)}</b> &middot; trained for <b>{steps:,}</b> steps &middot; new words are explained in the
<a href="#glossary">glossary</a> at the bottom.</p>
{section_start(network, data, position.state, maps, best)}
{section_weights(data, best)}
{section_maps(position.state, maps, best)}
{section_favourites(data, best)}
{section_switch_off(data, best)}
{section_guesses(data)}
{section_summary(run, steps, best, data)}
{section_glossary()}
</main></body></html>
"""
