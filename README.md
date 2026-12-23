# megaminx-rl

[![Tests](https://github.com/AZURIIEAL/megaminx-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/AZURIIEAL/megaminx-rl/actions/workflows/tests.yml)

Training a neural network to solve a megaminx with reinforcement learning. The megaminx is shown two ways at once: as twelve flat circles and as a 3D solid. Turn either one and the other follows. The network is a CNN whose filters slide round the circles, written in PyTorch, and the game is written in Python with pygame.

![The trained network solving a scrambled megaminx. The coloured dots slide round the circles while the solid makes the same turns.](docs/diagrams/hero.svg)

**[Try it in your browser](https://azuriieal.github.io/megaminx-rl/play.html)**: scramble the megaminx, press Start, and the network solves it.

It's the megaminx version of [cube-rl](https://github.com/AZURIIEAL/cube-rl), which does the same for a Rubik's cube.

## Results

Each scramble is 70 random turns. "Normal" search keeps 4,096 positions open and "wide" keeps 32,768. In each row, every network got the same scrambles:

| | Circle CNN, 6.7 hours (main) | Circle CNN, 1 hour | Plain network, 1 hour |
|---|---|---|---|
| Solved, normal search | **50 of 50** | 47 of 50 | 44 of 50 |
| Average solution | 173 turns | 186 turns | 170 turns |
| Thinking time | 6.1 s | 6.9 s | **1.8 s** |
| Solved, wide search | **20 of 20** | not tested | 13 of 20 |
| Average solution | 126 turns | not tested | 119 turns |
| Thinking time | 32 s | not tested | 11 s |

The averages only count solved scrambles, so the plain network's leave out the ones it failed. The main network also solved 20 of 20 megaminxes scrambled by 1,000 turns, in 150 turns on average with the normal search.

**The solutions are long.** The scrambles took 70 turns and the network needs well over 100 to undo them, so it solves reliably but not efficiently. A search gives up after 300 turns.

## Setup

Needs Python 3.13. These commands are for Windows PowerShell, and install the PyTorch build for NVIDIA GPUs.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Download the trained networks

To skip training, download the networks from the [v1.0 release](https://github.com/AZURIIEAL/megaminx-rl/releases/tag/v1.0). Run this in the project folder:

```
$release = "https://github.com/AZURIIEAL/megaminx-rl/releases/download/v1.0"
foreach ($run in "full-circles", "circles", "mlp") {
    mkdir models\$run
    curl.exe -L "$release/$run.pt" -o models\$run\latest.pt
    copy models\$run\latest.pt models\$run\live.pt
}
python -m game.play --player ai
```

| Run | What it is | Size |
|---|---|---|
| `full-circles` | The main network: the circle CNN after 6.7 hours | 32.7 MB |
| `circles` | The circle CNN after one hour | 32.7 MB |
| `mlp` | The plain network after one hour | 24.5 MB |

They're for playing, watching and scoring. They can't be trained further with `--resume` or `--from`, because the optimizer's state isn't included.

## Commands

```
python -m game.play                      play it yourself
python -m game.play --player ai          watch the trained network solve one
python -m game.play --player ai --manual scramble it yourself, then let the network solve it
python -m game.play --player undo        watch a bot take the scramble back
python -m rl.watch                       a window showing 100 being solved by the network, without search
python -m rl.train --run test --watch    train a new network with that window open
python -m rl.evaluate                    score the network without search
python -m rl.search                      score it with beam search
python -m rl.look_inside                 see what the network's filters learned
python -m rl.tune                        tune the training settings with a genetic algorithm
python -m rl.export_web                  prepare the network for the web page (needs pip install onnx onnxscript)
python -m pytest                         run the tests
```

The programs use the run called `full-circles`. Add `--run circles` or `--run mlp` to use the one-hour networks. The game's controls are in [game/README.md](game/README.md), and training is covered in [rl/README.md](rl/README.md).

### Scramble it yourself

```
python -m game.play --player ai --manual
```

1. **Scramble:** turn it with the keys, or drag the circles or the solid. `Z` takes a turn back, and `S` adds a random scramble.
2. **Start:** click **Start** or press `Enter`. The network thinks for several seconds, then solves it while you watch.
3. **Go again:** turn the solved megaminx to begin a new scramble.

In a normal `--player ai` window, press `M` or click **Scramble by hand** to switch to this mode, and `M` to switch back.

### In the browser

[The web page](https://azuriieal.github.io/megaminx-rl/play.html) runs on the visitor's own computer, on the graphics card if the browser allows it (WebGPU) and on the processor otherwise. iPhones and iPads always use the processor, because a [Safari bug](https://bugs.webkit.org/show_bug.cgi?id=304810) closes the page when they use the graphics card. It times the network when it loads, then picks how many positions to keep open so that a full scramble takes about 15 seconds. The network is a 16 MB download, and ONNX Runtime Web comes from the internet, so the page needs a connection. After training a new main network, run `python -m rl.export_web` to update it. To try the page on your own computer, run `python -m http.server -d docs` and open http://localhost:8000/play.html.

## How the network learns

| | |
|---|---|
| Sees | The colours of the 120 dots |
| Does | Turns one of twelve circles, clockwise or anticlockwise: 24 possible turns |
| Learns | To guess how many turns would be left after each one |
| Network | Three circle blocks of 32 filters and dense layers, about 8.2 million weights |

Nobody shows it how to solve a megaminx.

### How it picks a turn

It scores all 24 turns in one go and takes the lowest.

![The network gives each of the 24 turns a score, and the lowest one is chosen.](docs/diagrams/decision.svg)

### How it teaches itself

It starts by counting. It scrambles a solved megaminx, and every position on the way becomes a lesson: this one took 1 turn, this one 2, and so on. Those counts are often too high, because a scramble can wander back towards solved, but on average further means more turns.

![A scramble of six turns. Each position is labelled with the turns so far and the network's guess.](docs/diagrams/learning.svg)

Then it looks ahead, as in the cube project: a position must be one turn further than the best one it can reach. An older copy of the network judges those, so the network isn't chasing its own changing answers.

![A position's guess is compared with the best score one turn ahead plus one, and nudged towards it.](docs/diagrams/lookahead.svg)

The first hour of both networks, without any search:

![Bars for scrambles of 1 to 28 turns growing during an hour of training, for the circle CNN and the plain network.](docs/diagrams/progress.svg)

### How it solves a full scramble

Taking the single best turn stops working beyond about 20 turns, because one wrong guess is enough to get lost. **Beam search** keeps the 4,096 most promising positions at every turn and drops the rest, until one of them can be solved.

![A chart of one real search over 118 turns. The path that solves it keeps falling far down the beam and climbing back.](docs/diagrams/search.svg)

In this search the path that solved it once ranked 3,935th of 4,096. It only just survived, which is why a wider search finds shorter solutions.

## Workflow

### From training to a solved megaminx

![rl.train writes latest.pt and live.pt. rl.evaluate, rl.search, game.play and rl.look_inside read latest.pt, and rl.watch reads live.pt.](docs/diagrams/pipeline.svg)

Dashed yellow boxes are files. Pressing Ctrl+C during training saves both before exiting.

### The training loop

One step trains on 4,096 positions. The main network's last 5.5 hours came to 159,250 steps and about 652 million positions.

![Each step scrambles megaminxes, sets the goals, steps back one turn, and learns. The older copy is refreshed every 200 steps.](docs/diagrams/training-loop.svg)

The network scores turns, not positions. So each step undoes one random turn, and asks what the turn that leads back is worth.

### Watching it learn

With `--watch`, training opens a window that shows 100 megaminxes being solved by the newest network. It's a separate program that shares one file with training, so closing it doesn't stop anything.

![The training program writes live.pt. The window program checks it every second and solves megaminxes with the newest network.](docs/diagrams/watching.svg)

## The network

![120 colours pass through three circle blocks and dense layers, and come out as 24 scores. Inside a block: slide, merge and add.](docs/diagrams/network.svg)

Each dot is one sticker. A turn slides dots along a circle, so dots that are neighbours on a circle belong together. That's why the filters slide round the circles and not over a flat picture of the megaminx.

A corner dot is on two circles, so it's seen from both. An edge dot is on one, so its other side sees the other half of its own piece.

### What a circle filter does

A filter looks at three neighbouring dots on a circle. It has a number for each colour in each of the three slots: above 0 means it likes that colour there, below 0 means it doesn't. At each dot it adds up the numbers for the colours it finds, plus one for the place, and turns negative results into 0.

![A three-dot window steps round a circle of 15 dots. At each step, three numbers from the filter's table are added up and the result fills in one dot of the output.](docs/diagrams/conv.svg)

Nobody chose these numbers. This filter, number 9, taught itself to like a pink dot, and a sky blue dot after it.

## Looking inside the network

**[Open the page](https://azuriieal.github.io/megaminx-rl/look_inside.html)**. It looks inside the trained network with five simple experiments, explained for someone new to neural networks: read the weights, see where filters fire, find what excites them, switch them off, and check the guesses.

- **Without search it solved 72% of the test scrambles** (8 to 16 turns). Switching off any one filter cost at most 2 percentage points.
- **Whole blocks matter.** Without any one of the three, it solved at most 0.2%, so it does rely on its circles.
- **Its guesses are sharp close to solved.** They're within one turn for every one of the 96,785 positions up to 4 turns away. Further out it loses count.

The page is [docs/look_inside.html](docs/look_inside.html), published with GitHub Pages from the `docs/` folder, along with a [front page](https://azuriieal.github.io/megaminx-rl/). To redraw it from your own network: `python -m rl.look_inside --out docs/look_inside.html`.

## Circle CNN or plain network?

The plain network (an MLP) sees the same 120 colours as one long list and knows nothing about circles. Both trained for one hour on the same RTX 3050, on scrambles of up to 45 turns:

| | Circle CNN | Plain network |
|---|---|---|
| Weights | 8.2 million | 6.1 million |
| Positions trained on | 164 million | 900 million |
| Solves 7-turn scrambles, no search | **89.8%** | 85.4% |
| Solves 10-turn scrambles, no search | **63.7%** | 56.6% |
| Solves 13-turn scrambles, no search | **30.7%** | 21.8% |
| Solves full scrambles, normal search | 47 of 50 | 44 of 50 |
| Thinking time, normal search | 6.9 s | **1.8 s** |

**The CNN learns more from each position.** It did better without search after seeing less than a fifth as many. **The plain network is almost four times as fast.** The gap on full scrambles is small enough to be luck, and these are single runs. The plain network also lost about a minute of graphics card time to another test during its hour.

## Making it better

Without search, 1,000 scrambles per length:

| Circle CNN | 7 turns | 10 turns | 13 turns | 16 turns | 19 turns |
|---|---|---|---|---|---|
| 1 hour | 89.8% | 63.7% | 30.7% | 12.7% | 2.6% |
| 6.7 hours (main) | **98.4%** | **88.8%** | **64.9%** | **38.6%** | **18.1%** |

**Yes, clearly, without search.** With search it went from 47 to 50 of 50, but solutions only became about 7% shorter. A search eight times as wide shortens them far more. Only the CNN had the extra time, so the main network's results aren't a fair race against the plain one.

The main network was made in steps: the 1-hour CNN, 13 minutes of trial runs that looked ahead, then 5.5 hours of the same with scrambles of up to 60 turns. To make a similar one:

```
python -m rl.train
python -m rl.train --run longer --from circles --learn lookahead --tidy --max-turns 60 --lr 5e-4 --minutes 345
```

The genetic algorithm (`rl.tune`) has been tested but not run in full. It takes about 6.5 hours, and longer training was the better use of the night.

## Code structure

```
game/              the game; see game/README.md
  rules.py         megaminx logic
  view.py          the window
  view_circles.py  the twelve circles
  view_megaminx.py the 3D solid
  view_grid.py     100 small megaminxes, for watching training
  style.py         colours, keys and the turn in progress
  play.py          play it or watch a bot
rl/                learning; see rl/README.md
  env.py           scrambles and turns thousands of megaminxes at once
  network.py       the circle CNN and the plain network
  train.py         trains a network
  watch.py         shows 100 being solved while it trains
  evaluate.py      scores a network without search
  search.py        beam search
  live.py          saved networks
  look_inside.py   experiments on what the filters learned
  brain_page.py    draws the page that shows them
  export_web.py    prepares the network and rules for the web page
  tune.py          a genetic algorithm that tunes the training settings
configs/tuning/    settings for rl.tune
docs/              pictures and pages
  make_diagrams.py   redraws the animated diagrams
  diagram_data.json  the real examples they show
  diagrams/          the animated diagrams on this page
  look_inside.html   a guided look inside the trained network
  index.html         front page
  play.html, play/   the web page where the network solves your scrambles
tests/             run with python -m pytest; GitHub also runs them on every push
models/            saved networks (from training or the release, not in git)
results/           what rl.tune tried and how each one scored (not in git)
```

### What depends on what

![Eight programs on the left light up in turn, with the files each one needs. All of them use rules.py.](docs/diagrams/dependencies.svg)

`rules.py` imports nothing from the rest of the project.

### The diagrams

Every diagram on this page is an animated SVG drawn by code, in `docs/make_diagrams.py`. The hero, the scores, the scramble, the filter, the search and the progress bars show real data from the trained networks. "What depends on what" is read from the import lines in the code.

```
python docs/make_diagrams.py               redraw them all
python docs/make_diagrams.py --refresh     collect new examples from your own trained network first
```

## Design principles

| Principle | In this project | Why |
|---|---|---|
| One source of truth | Both views, training and scoring all use the turns in `rules.py` | The network trains on the same megaminx you watch |
| One state, two views | The circles and the solid draw the same 120 colours | They can't disagree |
| Rules separate from graphics | `rules.py` doesn't know about pygame | Training runs fast, with no window |
| Load only what's needed | `play.py` imports PyTorch only for the AI | Playing it yourself starts quickly |
| Keep the window smooth | The AI searches in the background | You can look around while it thinks |
| Safe saves | Networks are saved under a temporary name, then swapped in | A crash can't corrupt a saved network |
| Fair scoring | Networks are scored on the same scrambles, made from a fixed seed | Scores can be compared |

### Design patterns

| Pattern | Where | What it does |
|---|---|---|
| Model-View-Controller | `rules.py`, the views, `play.py` | Splits the game into logic, graphics and control |
| Strategy | `make_player()` in `play.py` | Each bot is a function from game to turn, so they're interchangeable |
| Strategy | `CirclesView` and `MegaminxView` | Both offer `draw`, `pick` and `drag`, so the controller treats them alike |
| Registry | `NETWORKS` in `network.py` | Networks are picked by name with `--net` |

[game/README.md](game/README.md) covers the game's own design in more detail, and [rl/README.md](rl/README.md) covers training.

## Licence

[MIT](LICENSE)
