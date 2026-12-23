// Beam search, as in rl/search.py: keep the most promising positions open at once until one is solved.
import { ACTIONS, TURNS } from "./rules.js";

const DOTS = 120, MOVES = ACTIONS.map(([circle, direction]) => TURNS[circle][direction]), COUNT = MOVES.length;

const random = () => Uint32Array.from({ length: DOTS * 12 }, () => Math.random() * 2 ** 32);
const [KEYS_A, KEYS_B] = [random(), random()];

// One number per position, to spot the same one reached in two ways.
function fingerprint(states, start) {
  let a = 0, b = 0;
  for (let i = 0; i < DOTS; i++) {
    const at = i * 12 + states[start + i];
    a ^= KEYS_A[at];
    b ^= KEYS_B[at];
  }
  return (a >>> 0) * 2 ** 21 + (b >>> 11);
}

const GOAL = fingerprint(Uint8Array.from({ length: DOTS }, (_, i) => i / 10 | 0), 0);

// `score` takes a Uint8Array of positions (120 colours each) and resolves to 24 scores for each, one per action.
// `onTurn` hears about each turn, and stops the search by returning false.
// Resolves to a list of actions, or null if there's no solution.
export async function beamSearch(score, state, width, onTurn = () => true, maxTurns = 300) {
  let beam = Uint8Array.from(state);
  if (fingerprint(beam, 0) === GOAL) return [];
  const seen = new Set([fingerprint(beam, 0)]), steps = [];
  for (let turn = 1; turn <= maxTurns; turn++) {
    const scores = await score(beam);
    const order = Uint32Array.from(scores, (_, i) => i).sort((a, b) => scores[a] - scores[b]);
    if (onTurn(turn, scores[order[0]], scores.length) === false) return null;
    const room = Math.min(width, order.length), next = new Uint8Array(room * DOTS), kept = [];
    for (const pick of order) {                                 // best first
      const from = (pick / COUNT | 0) * DOTS, to = kept.length * DOTS, move = MOVES[pick % COUNT];
      for (let i = 0; i < DOTS; i++) next[to + i] = beam[from + move[i]];
      const print = fingerprint(next, to);
      if (print === GOAL) return trace(steps, pick);
      if (seen.has(print)) continue;                            // the next one overwrites this
      seen.add(print);
      kept.push(pick);
      if (kept.length === room) break;
    }
    if (!kept.length) return null;
    beam = next.slice(0, kept.length * DOTS);
    steps.push(kept);
  }
  return null;
}

// Follow a solved position back to the start. Pick = parent's place in the beam * 24 + action.
function trace(steps, pick) {
  const actions = [pick % COUNT];
  for (let i = steps.length - 1; i >= 0; i--) {
    pick = steps[i][pick / COUNT | 0];
    actions.push(pick % COUNT);
  }
  return actions.reverse();
}
