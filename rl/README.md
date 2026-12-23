# Training

A network learns to estimate how many turns a megaminx is from solved. It scores all 24 turns in one go. For full scrambles, beam search keeps the best positions open at each turn.

The [main README](../README.md) explains how it learns, with animated diagrams. This page covers the commands and the code.

```
python -m rl.train                                the circle CNN for an hour, as the run `circles`
python -m rl.train --net mlp                      the plain network for an hour, as the run `mlp`
python -m rl.train --run finer --from circles --learn lookahead --tidy --max-turns 60 --minutes 300 --lr 5e-4
                                                  a new run that carries on from another one's network
python -m rl.train --run circles --resume --minutes 120     carry on until 2 hours in total
python -m rl.train --run test --minutes 5 --watch           a short run, with the window open
python -m rl.watch                                open the window at any time
python -m rl.evaluate                             score a network without search
python -m rl.search                               score it with beam search
python -m rl.look_inside                          draw a page about what its filters learned
python -m rl.tune                                 tune the training settings with a genetic algorithm
```

Ctrl+C stops training and saves it in `models/<run>/`. All commands except `rl.train` use the run `full-circles` unless you add `--run name`. To change that, edit `MAIN_RUN` in `live.py`.

## Watching

The window shows 100 test megaminxes being solved by the newest network, without search. Each row has its own scramble length. Green ones are solved, red ones ran out of turns, and the number is the network's guess of turns left.

| Key | Action |
|---|---|
| Click one | See it large, as circles and in 3D |
| C | Switch the small pictures between solids and circles |
| V | Turn the view off or on. While it's off, nothing is solved and only the numbers update |
| `+` / `-` | Change speed |
| Esc | Back to all of them, or close |

The window is a separate program, so you can close it and open it again without stopping training. They do share the graphics card.

## How it learns

There are two ways to set the goals, chosen with `--learn`:

| | `walks` (default) | `lookahead` |
|---|---|---|
| A position's goal | How many turns the scramble took to get there | 1 + the best score one turn ahead, judged by an older copy of the network |
| Good for | Starting from nothing, fast | Improving a network that already knows something |

Each step:

1. Scramble solved megaminxes by up to `--max-turns` random turns. `--tidy` leaves out turns that undo or repeat earlier ones. Every position on the way is used, so nothing is wasted.
2. Set each position's goal in one of the two ways above.
3. The network scores *turns*, not positions. So undo one random turn from each position, and ask what the turn that leads back is worth.
4. Move that score towards the goal (mean squared error, AdamW), 4,096 positions at a time.

For `lookahead`, the older copy is refreshed every 200 steps (`--sync-every`), so the network isn't chasing its own changing answers.

## Files

| File | Job |
|---|---|
| `network.py` | The circle CNN and the plain network (MLP) |
| `env.py` | Scrambles and turns thousands at once |
| `train.py` | The learning loop, and saving |
| `evaluate.py` | Solves with the network alone, and counts how many it gets |
| `search.py` | Beam search. `game.play --player ai` uses it |
| `live.py` | Saved networks, and the snapshots the window reads |
| `look_inside.py` | Experiments on what the circle CNN's filters learned |
| `brain_page.py` | Draws the page that shows them |
| `export_web.py` | Prepares the network and the rules for the web page in `docs/play/` |
| `tune.py` | A genetic algorithm that tunes the training settings |
| `watch.py` | The window. It's drawn by `game/view_grid.py` |

## Tuning with a genetic algorithm

`python -m rl.tune` looks for a better learning rate and scramble length. Its own settings are in [configs/tuning/ga.toml](../configs/tuning/ga.toml), and a full run takes about 6.5 hours on an RTX 3050.

1. Every member of the population starts from the same trained network and trains on for 8 minutes with its own settings.
2. Each member is scored by how short its solutions to 30 full scrambles are, with a narrow search. An unsolved one counts as 300 turns.
3. The best 2 carry over unchanged. The rest are children of two parents, each picked by a tournament. A child takes each setting from one parent or the other, then every setting is nudged by about 30%.
4. After 4 generations of 8, the best settings train for an hour. So does a control with the normal settings. Both are scored on 100 new scrambles.

**It has been tested but not run in full here.** In the cube project it didn't beat its control, so the graphics card's time went into longer training instead.

Results are saved in `results/<study>/` as they come. If it stops, run the same command to carry on.

## The circle CNN

| Step | Shape |
|---|---|
| 120 colours, each turned into 32 features, plus which position it is | `(B, 120, 32)` |
| 3 blocks: slide 3-wide filters round all twelve circles, then each dot merges its two sides | `(B, 120, 32)` |
| Flatten, then dense layers of 1,024 | `(B, 1024)` |
| A score for each turn | `(B, 24)` |

A corner dot sits on two circles, so it gets a filter's view from each. An edge dot sits on one, so its second view is of the other half of its own piece.

It has 8.2 million weights, and the plain network has 6.1 million.
