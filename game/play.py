"""Play with the megaminx, or watch a bot.

    python -m game.play                   play it yourself
    python -m game.play --player ai       watch the trained network solve it
    python -m game.play --player ai --manual     scramble it yourself, then let the network solve it
    python -m game.play --player undo     watch a bot that takes the scramble back
    python -m game.play --player random   watch random turns

W: white   1-5: inner faces   6-0: outer faces   G: grey   Right/Left: turn the selected face
S: scramble   Z: undo   R: reset   C: camera   Space: pause bot   +/-: speed   Esc: quit
With a bot, M: scramble by hand, or go back to automatic scrambles   Enter: start the bot
"""

import argparse
import os
import random
from collections import deque

import pygame

from game.rules import ACTIONS, ANTICLOCKWISE, CLOCKWISE, MegaminxGame
from game.style import FACE_KEYS, Turn
from game.view import BOT_KEYS, KEYS, View

SELECT_KEYS = {ord(name.lower()): face for face, name in enumerate(FACE_KEYS)}
SELECT_KEYS |= {getattr(pygame, f"K_KP{name}"): face for face, name in enumerate(FACE_KEYS) if name.isdigit()}
TURN_KEYS = {pygame.K_RIGHT: CLOCKWISE, pygame.K_LEFT: ANTICLOCKWISE}
SCRAMBLE_SPEED = 20  # turns per second
THINKING = "thinking"  # what a bot returns while it is still working out its turn


def undo_move(game):
    """Take back the last turn that is still in the way."""
    circle, direction = game.trail[-1]
    return circle, 1 - direction


def make_player(name, run=None):
    """Returns a function that picks a (circle, direction) for a game.

    It can also return THINKING, to be asked again on the next frame, or None to give up.
    """
    if name == "ai":
        from rl.search import MAIN_RUN, SearchPlayer     # only the AI needs PyTorch
        return SearchPlayer(run or MAIN_RUN)
    if name == "undo":
        return undo_move
    return lambda game: random.choice(ACTIONS)


class Session:
    """Connects the input, the game and the view. At most one turn is in progress at a time."""

    def __init__(self, game, view, choose=None, speed=5, scramble=70, manual=False):
        self.game, self.view, self.choose = game, view, choose
        self.speed, self.scramble_length = speed, scramble
        self.selected, self.hover, self.paused = 0, None, False
        self.manual = manual     # with a bot: the player mixes the megaminx, then starts the bot
        self.clear()

    def clear(self):
        self.turn = None         # what both views draw
        self.target = None       # where the turn is heading once nobody is holding it
        self.drag = None         # the mouse's hold on a circle or sticker
        self.orbiting = False
        self.waiting = deque()   # turns to make next: (kind, circle, direction)
        self.scrambling = False
        self.over_for = 0.0
        self.gave_up = self.thinking = False
        self.arranging = self.manual    # the player is mixing the megaminx, and the bot is waiting
        self.starting = False           # Start was pressed, and takes effect after the current turn
        if self.manual:
            self.paused = False

    @property
    def human(self):
        """The player may turn the megaminx."""
        return self.choose is None or self.arranging

    @property
    def busy(self):
        return bool(self.turn or self.waiting or self.drag)

    # What the player can ask for

    def ask(self, circle, direction):
        if not self.scrambling and not self.drag and len(self.waiting) < 4:
            self.waiting.append(("turn", circle, direction))

    def undo(self):
        if not self.busy and self.game.history:
            circle, direction = self.game.history[-1]
            self.waiting.append(("undo", circle, 1 - direction))

    def scramble(self):
        if not self.busy:
            self.scrambling = True
            self.waiting.extend(("scramble", *turn) for turn in self.game.scramble_turns(self.scramble_length))

    def reset(self):
        self.clear()
        self.game.reset()

    def switch_manual(self):
        """Change between scrambling by hand and automatic scrambles."""
        if self.choose:
            self.manual = not self.manual
            self.reset()

    def start(self):
        """Hand the megaminx to the bot."""
        if self.arranging and not self.scrambling:
            self.starting = True

    def button(self):
        """The label of the button in the header, or None for no button."""
        if self.choose is None or (self.manual and not self.arranging):
            return None
        return "Start" if self.arranging else "Scramble by hand"

    # Input

    def key(self, key):
        if key == pygame.K_r:
            self.reset()
        elif key == pygame.K_c:
            self.view.solid.reset_camera()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
            self.speed = min(30, self.speed + 1)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed = max(1, self.speed - 1)
        elif key == pygame.K_m:
            self.switch_manual()
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.start()
        elif not self.human:
            if key == pygame.K_SPACE:
                self.paused = not self.paused
        elif key in SELECT_KEYS:
            self.selected = SELECT_KEYS[key]
        elif key in TURN_KEYS:
            self.ask(self.selected, TURN_KEYS[key])
        elif key == pygame.K_s:
            self.scramble()
        elif key == pygame.K_z:
            self.undo()

    def press(self, point):
        if self.button() and self.view.on_button(point):
            self.start() if self.arranging else self.switch_manual()
            return
        view, at = self.view.view_at(point), self.view.scaled(point)
        hit = view.pick(at) if view else None
        if hit and self.human and not self.busy:
            self.drag = view.drag(hit, at)
            if hit[0] != "sticker":
                self.selected = hit[1]
        elif not hit and view is self.view.solid:
            self.orbiting = True

    def motion(self, point, moved):
        if self.orbiting:
            self.view.solid.orbit(*self.view.scaled(moved))
        elif self.drag:
            result = self.drag.move(self.view.scaled(point))
            if result:
                self.selected = result[0]
                self.turn = Turn(*result)
        else:
            view = self.view.view_at(point)
            self.hover = view.pick(self.view.scaled(point)) if view else None

    def release(self):
        if self.drag and self.turn:
            self.kind, self.target = "turn", round(self.turn.amount)
            self.turn_speed = max(self.speed, 6)
        self.orbiting, self.drag = False, None

    def handle(self, event):
        if event.type == pygame.KEYDOWN:
            self.key(event.key)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.press(event.pos)
        elif event.type == pygame.MOUSEMOTION:
            self.motion(event.pos, event.rel)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.release()

    # Time passing

    def update(self, dt):
        if self.paused:
            return
        if self.starting and not self.busy:
            self._hand_over()
        if not self.human and not self.busy:
            self._play_bot(dt)
        if self.waiting and not self.turn and not self.drag:
            self.kind, circle, direction = self.waiting.popleft()
            self.turn, self.target = Turn(circle), 1 if direction == CLOCKWISE else -1
            self.turn_speed = SCRAMBLE_SPEED if self.kind == "scramble" else self.speed
        if self.turn and not self.drag:
            step, left = dt * self.turn_speed, self.target - self.turn.amount
            if abs(left) > step:
                self.turn.amount += step if left > 0 else -step
            else:
                self._finish()

    def _hand_over(self):
        self.starting = False
        if not self.game.solved:
            self.game.scramble([])      # the turns so far are the scramble, not moves
            self.arranging = self.gave_up = False

    def _play_bot(self, dt):
        if not self.game.scrambled:
            self.scramble()
        elif self.manual and (self.game.over or self.gave_up):
            self.arranging = True       # the result stays up until the player turns something
        elif self.game.over or self.gave_up:
            self.over_for += dt
            if self.over_for > 1.6:
                self.reset()
        else:
            choice = self.choose(self.game)
            self.thinking = choice == THINKING
            if self.thinking:
                return
            if choice is None:
                self.gave_up = True
                return
            circle, direction = choice
            self.selected = circle
            self.waiting.append(("turn", circle, direction))

    def _finish(self):
        circle, quarters = self.turn.circle, self.target
        self.turn = self.target = None
        direction = CLOCKWISE if quarters > 0 else ANTICLOCKWISE
        if self.arranging and quarters:
            self.gave_up = False
            if self.game.scrambled and self.kind == "turn":     # the first turn of a new scramble
                self.game.scrambled, self.game.history = False, []
        if self.kind == "undo":
            self.game.undo()
        elif self.kind == "scramble":
            self.game.scramble([(circle, direction)])
            self.scrambling = bool(self.waiting)
        else:
            for _ in range(abs(quarters)):
                self.game.turn(circle, direction)

    def status(self):
        if self.paused:
            return "Paused"
        if self.scrambling:
            return "Scrambling"
        if self.game.over:
            return f"Solved in {self.game.moves} moves!"
        if self.thinking:
            return "Thinking..."
        if self.gave_up:
            return "Gave up on this one"
        if self.arranging:
            return "Turn it to scramble it" if self.game.solved else "Press Start when you're ready"
        return "" if self.game.scrambled or self.choose else "Press S to scramble"

    def draw(self):
        hover = None if self.turn or self.drag or not self.human else self.hover
        self.view.draw(self.game, self.turn, self.selected, hover, self.speed, self.status(), self.button())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", choices=["human", "ai", "undo", "random"], default="human")
    parser.add_argument("--run", help="which trained network the ai player uses (default: the circle CNN)")
    parser.add_argument("--speed", type=float, help="turns per second")
    parser.add_argument("--scramble", type=int, default=70, help="how many turns a scramble has")
    parser.add_argument("--manual", action="store_true", help="scramble it yourself, then start the bot")
    parser.add_argument("--seed", type=int, help="the same seed gives the same scrambles")
    parser.add_argument("--screenshot", help="save a picture of a scrambled megaminx part-way through a turn, then exit")
    args = parser.parse_args()
    if args.scramble < 1:
        parser.error("--scramble must be at least 1")
    if args.speed is not None and args.speed <= 0:
        parser.error("--speed must be above 0")

    if args.manual and args.player == "human":
        parser.error("--manual needs a bot, such as --player ai")

    if args.screenshot:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    human = args.player == "human"
    game = MegaminxGame(args.seed)
    view = View({"human": "You", "ai": "AI", "undo": "Undo bot", "random": "Random turns"}[args.player],
                keys=KEYS if human else BOT_KEYS)
    session = Session(game, view, None if human else make_player(args.player, args.run),
                      args.speed or {"human": 5, "ai": 8}.get(args.player, 3), args.scramble, args.manual)

    if args.screenshot:
        game.scramble(game.scramble_turns(args.scramble))
        session.turn = Turn(session.selected, 0.4)
        session.draw()
        pygame.image.save(view.window, args.screenshot)
        return

    ticker = pygame.time.Clock()
    while True:
        dt = min(ticker.tick(60) / 1000, 0.1)
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return
            session.handle(event)
        session.update(dt)
        session.draw()


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
