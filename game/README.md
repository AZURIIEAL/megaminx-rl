# The megaminx game

A megaminx shown as twelve circles and as a 3D solid. Turn either one and the other follows.

![The circles and the solid side by side, part-way through the same turn.](../docs/screenshot.png)

Run these from the project folder (the one above this), with the virtual environment active:

```
python -m game.play                         play it yourself
python -m game.play --player ai             watch the trained network solve one
python -m game.play --player ai --manual    scramble it yourself, then let the network solve it
python -m game.play --player undo           watch a bot take the scramble back
python -m game.play --player random         watch random turns
```

`--scramble 5` sets how many turns a scramble has (70 if you don't say), `--speed 8` sets the turns per second, `--seed 1` makes the scrambles repeatable, and `--run name` uses another network.

## Scramble it yourself

With any bot, press `M` or click **Scramble by hand** (or start with `--manual`). The megaminx goes back to solved and waits for you:

1. Turn it with the keys or the mouse, as below. `S` adds a random scramble and `Z` takes a turn back.
2. Press `Enter` or click **Start**, and the bot solves it from there.
3. When it's done, turn it again for another go, or press `M` for automatic scrambles.

## Controls

Pick a face, then turn it.

| Key | Action |
|---|---|
| `W` | Select white, in the middle |
| `1` to `5` | Select an inner face, clockwise from the top: yellow, blue, red, green, purple |
| `6` to `0` | Select an outer face, clockwise from the top right: lime, pink, beige, sky blue, orange |
| `G` | Select grey, the outside |
| Right / Left | Turn the selected face clockwise / anticlockwise |
| `S` / `Z` / `R` | Scramble / undo / reset to solved |
| `C` | Reset the camera |
| `+` / `-` | Change speed |
| `M`, `Enter`, `Space` | With a bot: scramble by hand, start the bot, pause |
| `Esc` | Quit |

| Drag | Result |
|---|---|
| A circle's line, or a dot | Turns that circle. A corner dot is on two circles, and the drag direction decides |
| A sticker on the solid | Slides it along one of the layers it can move in |
| A centre on the solid | Twists that face |
| The space around the solid | Moves the camera |

## How the circles work

- **One circle per face.** Turning a face slides the 15 dots on its circle three places along, and spins the face's own ten dots.
- **Corner stickers** sit where two circles cross, because a corner touches two other faces.
- **Edge stickers** sit on one circle, between two crossings.
- **Centres** aren't drawn on the circles, because they never move.
- **Grey is everything outside,** as if the solid were opened at the back and flattened. You see it from behind, so a clockwise turn of grey goes anticlockwise on the circles.

## Architecture

```
        play.py                          rl/  (training)
  window, input, timing                    |
      |            |                       |
      v            v                       |
   view.py      rules.py  <----------------+
      |         megaminx logic
      |---- view_circles.py
      |---- view_megaminx.py
```

| File | Job | Main contents |
|---|---|---|
| `rules.py` | Decides what happens | `MegaminxGame`, `TURNS`, `ACTIONS`, `step_many()` |
| `view_circles.py` | Draws the circles and reads drags on them | `CirclesView` |
| `view_megaminx.py` | Draws the solid and reads drags on it | `MegaminxView` |
| `view.py` | Lays out the window | `View` |
| `view_grid.py` | Draws 100 small ones, for watching training | `GridView` |
| `style.py` | What the views share | Colours, keys, `Turn` |
| `play.py` | Runs it: input, time, choice of player | `Session`, `main()`, `make_player()` |

### How the two views stay together

They never talk to each other. `Session` holds the game and at most one `Turn`: which circle, and how far it has gone. Both views draw that same turn every frame, and a drag in either view only changes the turn.

## Design patterns

- **Model-View-Controller**: `rules.py` is the model, the views only draw, and `play.py` is the controller.
- **Strategy**: every bot is a function that takes a game and returns a `(circle, direction)`, `THINKING` while it's still working it out, or `None` to give up. Both views offer the same methods (`draw`, `pick` and `drag`), so `Session` treats them alike.
- **Game loop**: up to 60 frames a second, with turns animated over several frames.

## Using the rules without a window

```python
from game.rules import MegaminxGame

game = MegaminxGame(seed=1)
game.scramble(game.scramble_turns(70))
game.step(0)               # one of the 24 actions, 0 to 23
print(game.state, game.solved)
```

`state` is a list of 120 colours, ten per face. Action `2 * face` is clockwise and `2 * face + 1` is anticlockwise. `step_many()`, `expand_many()` and `solved_many()` work on thousands at once, and `CIRCLE_DOTS` lists the 15 positions on each circle in order.

## Making changes

| To change | Edit |
|---|---|
| Colours | `style.py` |
| Circle positions and sizes | The constants at the top of `view_circles.py` |
| Keys | The key tables in `style.py` and `play.py`, and `Session.key()` |
| Add a bot | Add its name to the `--player` choices and the label list in `main()`, and return its function from `make_player()` |

After changing colours or circle positions, run `python -m rl.export_web` so the web page matches.
