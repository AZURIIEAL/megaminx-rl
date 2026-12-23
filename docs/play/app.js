// The page: scramble the megaminx (by hand or with the button), press Start, and the network solves it.
import { ACTIONS, COLOURS, NAMES, TURNS } from "./rules.js";
import { CirclesView, SolidView } from "./views.js";

const $ = id => document.getElementById(id);
const SOLVED = Array.from({ length: 120 }, (_, i) => i / 10 | 0);
const SCRAMBLE = 70;
const KEYS = "W1234567890G";        // the key for each face

const circles = new CirclesView($("circles")), solid = new SolidView($("solid"));
const worker = new Worker(new URL("search.js", import.meta.url), { type: "module" });

let state = [...SOLVED];
let history = [];           // the player's turns, for undo
let waiting = [];           // turns to play: {circle, direction, kind}
let current = null;         // the turn in progress: {circle, amount, target, kind}
let drag = null, hover = null;
let picked = null;          // the face chosen with the keyboard
let phase = "mixing";       // mixing: the player's go   thinking: searching   solving: playing the solution
let starting = false;       // Start was pressed, and takes effect after the current turns
let brain = "loading";      // loading, ready or broken
let plan = [], played = 0, job = 0;
let note = "", loading = "Loading the network...";

const isSolved = () => state.every((colour, i) => colour === SOLVED[i]);
const busy = () => Boolean(current || drag || waiting.length);
const canTurn = () => phase === "mixing" && !starting;
const plural = (count, word) => `${count.toLocaleString("en")} ${word}${count === 1 ? "" : "s"}`;

// ---- What the player can do ----

function turn(circle, direction, kind = "turn") {
  if (!canTurn() || drag) return;
  clearResult();
  waiting.push({ circle, direction, kind });
  refresh();
}

function scramble() {
  if (!canTurn() || busy()) return;
  clearResult();
  let last = null;
  while (waiting.length < SCRAMBLE) {
    const [circle, direction] = ACTIONS[Math.random() * ACTIONS.length | 0];
    if (last?.circle === circle && last.direction !== direction) continue;      // don't undo the last turn
    waiting.push(last = { circle, direction, kind: "scramble" });
  }
  refresh();
}

function undo() {
  if (!canTurn() || busy() || !history.length) return;
  const [circle, direction] = history.pop();
  turn(circle, 1 - direction, "undo");
}

function reset() {
  worker.postMessage({ type: "stop" });
  job++;
  state = [...SOLVED];
  history = [];
  waiting = [];
  current = drag = null;
  starting = false;
  phase = "mixing";
  clearResult();
  refresh();
}

function start() {
  if (!canTurn() || brain !== "ready" || drag || (isSolved() && !busy())) return;
  starting = true;
  refresh();
}

function clearResult() {
  plan = [];
  note = "";
}

// ---- The network ----

function think() {
  starting = false;
  if (!isSolved()) {
    clearResult();
    phase = "thinking";
    note = "Thinking...";
    worker.postMessage({ type: "solve", id: ++job, state });
  }
  refresh();
}

worker.onmessage = ({ data }) => {
  if (data.id !== undefined && data.id !== job) return;         // about one that was reset
  if (data.type === "loading") {
    loading = `Loading the network${data.part === null ? "..." : `: ${Math.round(data.part * 100)}%.`}`;
  } else if (data.type === "starting") {
    loading = "Starting the network...";
  } else if (data.type === "ready") {
    brain = "ready";
    $("device").textContent = `Running on your ${data.device === "gpu" ? "graphics card" : "processor"}, ` +
      `keeping the ${data.width.toLocaleString("en")} most promising positions at each turn.`;
  } else if (data.type === "thinking") {
    note = `Thinking ${plural(data.turn, "turn")} ahead. ${plural(data.looked, "position")} checked.`;
  } else if (data.type === "answer" && data.actions) {
    plan = data.actions.map(action => ACTIONS[action]);
    played = 0;
    phase = "solving";
    note = `Found a solution of ${plural(plan.length, "turn")} in ${data.seconds.toFixed(1)} seconds.`;
    waiting = plan.map(([circle, direction]) => ({ circle, direction, kind: "solve" }));
  } else if (data.type === "answer") {
    phase = "mixing";
    note = "It couldn't find a solution this time. Turn it a little and try again.";
  } else if (data.type === "error") {
    fail(data.message);
  }
  refresh();
};

worker.onerror = event => {
  fail(event.message || "The network's worker couldn't start");
  refresh();
};

function fail(message) {
  console.error(message);
  brain = "broken";
  if (phase === "thinking") phase = "mixing";
  starting = false;
  note = "";
}

// ---- Turning ----

function finish() {
  const { circle, kind, target } = current, direction = target > 0 ? 0 : 1;
  for (let i = 0; i < Math.abs(target); i++) {
    state = TURNS[circle][direction].map(from => state[from]);
    if (kind === "turn" || kind === "scramble") history.push([circle, direction]);
  }
  current = null;
  if (kind === "solve" && ++played === plan.length) {
    phase = "mixing";
    history = [];
    note = `Solved in ${plural(plan.length, "turn")}! Scramble it again for another go.`;
  }
  refresh();
}

let before = performance.now();

function frame(now) {
  const passed = Math.min(0.05, Math.max(0, now - before) / 1000);
  before = now;
  if (waiting.length && !current && !drag) {
    const next = waiting.shift();
    current = { circle: next.circle, amount: 0, target: next.direction ? -1 : 1, kind: next.kind };
  }
  if (current) {
    const speed = { scramble: 20, solve: Number($("speed").value) }[current.kind] ?? 6;
    const left = current.target - current.amount, step = passed * speed;
    if (Math.abs(left) <= step) finish();
    else current.amount += Math.sign(left) * step;
  }
  if (starting && !busy()) think();

  const shown = drag ? drag.turn : current && { circle: current.circle, amount: ease(current) };
  const pointed = !shown && canTurn() ? hover ?? (picked === null ? null : { circle: picked }) : null;
  circles.draw(state, shown, pointed);
  solid.draw(state, shown, pointed);
  requestAnimationFrame(frame);
}

// Whole turns start and stop gently. One that was let go of part-way just carries on.
function ease({ amount, target, released }) {
  if (released) return amount;
  const part = amount / target;
  return target * part * part * (3 - 2 * part);
}

// ---- The controls ----

function refresh() {
  const solved = isSolved() && !busy();
  $("scramble").disabled = !canTurn() || busy();
  $("undo").disabled = !canTurn() || busy() || !history.length;
  $("start").disabled = !canTurn() || brain !== "ready" || solved;
  document.querySelectorAll("#turns button").forEach(button => { button.disabled = !canTurn(); });
  $("start").textContent = { thinking: "Thinking...", solving: "Solving..." }[phase] ?? "Start";
  $("status").textContent = status(solved);
  $("status").classList.toggle("done", phase === "mixing" && plan.length > 0);
  drawPlan();
}

function status(solved) {
  if (note) return note;
  if (waiting.concat(current ?? []).some(next => next.kind === "scramble")) return "Scrambling...";
  if (brain === "broken") {
    return "The network couldn't load. Check your connection, then reload the page. You can still turn it.";
  }
  if (brain === "loading") return `${loading} You can scramble it while you wait.`;
  return solved ? "Press Scramble, or turn it yourself." : "Press Start, and the network will solve it.";
}

let listed = null;

function drawPlan() {
  if (listed !== plan) {
    listed = plan;
    $("plan").replaceChildren(...plan.map(([circle, direction]) => {
      const item = document.createElement("li");
      item.textContent = direction ? "↺" : "↻";
      item.title = `${NAMES[circle]}, ${direction ? "anticlockwise" : "clockwise"}`;
      item.style.setProperty("--face", `rgb(${COLOURS[circle].join()})`);
      return item;
    }));
  }
  [...$("plan").children].forEach((item, i) => {
    item.className = i < played ? "played" : i === played && phase === "solving" ? "now" : "";
  });
}

NAMES.forEach((name, circle) => {
  const row = document.createElement("div");
  row.style.setProperty("--face", `rgb(${COLOURS[circle].join()})`);
  row.innerHTML = `<span>${name}</span>`;
  for (const direction of [1, 0]) {
    const button = document.createElement("button");
    button.textContent = direction ? "↺" : "↻";
    button.setAttribute("aria-label", `Turn ${name} ${direction ? "anticlockwise" : "clockwise"}`);
    button.onclick = () => turn(circle, direction);
    button.onpointerenter = event => { if (event.pointerType === "mouse") hover = { circle }; };
    button.onpointerleave = () => { hover = null; };
    row.append(button);
  }
  $("turns").append(row);
});

$("scramble").onclick = scramble;
$("start").onclick = start;
$("undo").onclick = undo;
$("reset").onclick = reset;

addEventListener("keydown", event => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  const face = KEYS.indexOf(event.key.toUpperCase());
  if (event.key.length === 1 && face >= 0) {
    picked = face;
  } else if (picked !== null && (event.key === "ArrowRight" || event.key === "ArrowLeft") && event.target.id !== "speed") {
    event.preventDefault();
    turn(picked, event.key === "ArrowRight" ? 0 : 1);
  } else if (event.key === "Backspace") {
    undo();
  } else if (event.key === "Enter" && !event.target.closest("button, a")) {
    start();
  }
});

// ---- Dragging ----

function listen(view) {
  const canvas = view.element;
  const at = event => {
    const box = canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  const pick = event => view.pick(at(event), event.pointerType === "touch" ? 9 : 3);
  let orbit = null;

  // Touching the empty space around the circles still scrolls the page
  canvas.addEventListener("touchstart", event => {
    if (view === solid || view.pick(at(event.touches[0]), 9)) event.preventDefault();
  }, { passive: false });

  canvas.onpointerdown = event => {
    if (event.button || drag) return;
    const hit = pick(event);
    if (hit && canTurn() && !busy()) {
      clearResult();
      drag = { hand: view.drag(hit, at(event)), turn: null, pointer: event.pointerId };
      refresh();
    } else if (view === solid && !hit) {
      orbit = at(event);
    } else {
      return;
    }
    canvas.setPointerCapture(event.pointerId);
  };

  canvas.onpointermove = event => {
    if (orbit) {
      const [x, y] = at(event);
      solid.orbit(x - orbit[0], y - orbit[1]);
      orbit = [x, y];
    } else if (drag?.pointer === event.pointerId) {
      drag.turn = drag.hand.move(at(event));
    } else if (event.pointerType === "mouse") {
      hover = pick(event);
      canvas.style.cursor = hover ? (canTurn() ? "grab" : "") : view === solid ? "move" : "";
    }
  };

  canvas.onpointerup = canvas.onpointercancel = event => {
    orbit = null;
    if (drag?.pointer !== event.pointerId) return;
    if (drag.turn) {                    // let go: settle on the nearest fifth of a turn
      const { circle, amount } = drag.turn;
      current = { circle, amount, target: Math.round(amount), kind: "turn", released: true };
    }
    drag = null;
    refresh();
  };

  canvas.onpointerleave = () => { hover = null; };
}

listen(circles);
listen(solid);
new ResizeObserver(() => {
  circles.fit();
  solid.fit();
}).observe($("circles"));

// Safari on iPhones and iPads closes the page when the network runs on the graphics card, so they use the
// processor (https://bugs.webkit.org/show_bug.cgi?id=304810). iPads call themselves Macs, but Macs have no touch screen.
const isIOS = /iPhone|iPad|iPod/.test(navigator.userAgent) ||
  (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);

// Add ?device=cpu or ?device=gpu to the address to choose for yourself
const device = new URLSearchParams(location.search).get("device") ?? (isIOS ? "cpu" : null);
worker.postMessage({ type: "load", device });
refresh();
requestAnimationFrame(frame);
