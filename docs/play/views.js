// Draws the megaminx as twelve circles and in 3D, and works out what the pointer is doing to each.
// The same as game/view_circles.py and game/view_megaminx.py, which also provide the shapes in rules.js.
import { CENTRES, CIRCLE_DOTS, COLOURS, DEPTH, FACE_DOTS, HOME, LABELS, LAYERS, NORMALS, PLACES, RADII, SIDE_FACE,
         SIDES, SIZES, STICKERS, WALLS, WAY } from "./rules.js";

const LINE = "#626c86", GOLD = "#ffcd60", TEXT = "#eef1f8";
const PLASTIC = [12, 13, 17], GOLD_RGB = [255, 205, 96];
const TAU = Math.PI * 2, FIFTH = TAU / 5, FACES = 12, DOTS = 120;

const rgb = (colour, shade = 1) => `rgb(${colour.map(part => Math.round(part * shade)).join()})`;
const mix = (a, b, t) => a.map((part, i) => part + (b[i] - part) * t);
const distance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const wrap = angle => angle - TAU * Math.floor((angle + Math.PI) / TAU);       // from -half a turn to half a turn
const smallest = (list, value) => list.reduce((best, item) => value(item) < value(best) ? item : best);
const layers = LAYERS.map(layer => new Set(layer));

class Canvas {
  constructor(element) {
    this.element = element;
    this.context = element.getContext("2d");
    this.fit();
  }

  fit() {
    this.size = this.element.clientWidth || 400;
    const sharp = Math.min(3, window.devicePixelRatio || 1);
    this.element.width = this.element.height = Math.round(this.size * sharp);
    this.context.setTransform(sharp, 0, 0, sharp, 0, 0);
  }
}

// ---- Circles ----

const angleOn = (circle, [x, y]) => Math.atan2(y - CENTRES[circle][1], x - CENTRES[circle][0]);
const onCircle = (circle, angle) => [CENTRES[circle][0] + RADII[circle] * Math.cos(angle),
                                     CENTRES[circle][1] + RADII[circle] * Math.sin(angle)];

// The angle of each dot on each circle, always moving the way a clockwise turn goes
const ANGLES = CIRCLE_DOTS.map((dots, circle) => {
  let last = null;
  return dots.map(i => {
    const angle = angleOn(circle, HOME[i]);
    return last = last === null ? angle : last + wrap(angle - last);
  });
});

// Slide along a looping list by `amount` steps of `places` entries. Each full loop adds `lap`.
function between(values, index, places, amount, lap = 0) {
  const count = values.length, at = i => values[((i % count) + count) % count] + lap * Math.floor(i / count);
  const whole = Math.floor(amount), start = index + places * whole;
  return at(start) + (at(start + places) - at(start)) * (amount - whole);
}

const slidAngle = (circle, index, amount) => between(ANGLES[circle], index, 3, amount, WAY[circle] * TAU);

// Neighbouring dots on a face are joined by an arc of a circle, so a turning face's own dots follow the lines
function alongFace(face, index, amount) {
  const steps = index + 2 * amount, whole = Math.floor(steps);
  const [here, after] = [whole, whole + 1].map(i => FACE_DOTS[face][((i % 10) + 10) % 10]);
  const circle = STICKERS[here][1].find(other => STICKERS[after][1].includes(other));
  const start = angleOn(circle, HOME[here]);
  return onCircle(circle, start + wrap(angleOn(circle, HOME[after]) - start) * (steps - whole));
}

export class CirclesView extends Canvas {
  fit() {
    super.fit();
    this.scale = this.size / 564;
  }

  toScreen([x, y]) {
    return [this.size / 2 + x * this.scale, this.size / 2 + y * this.scale];
  }

  toDesign([x, y]) {
    return [(x - this.size / 2) / this.scale, (y - this.size / 2) / this.scale];
  }

  // Where every dot is now, and how big, in design units
  dots(turn) {
    if (!turn) return [HOME, SIZES];
    const points = [...HOME], sizes = [...SIZES], { circle, amount } = turn;
    CIRCLE_DOTS[circle].forEach((sticker, index, dots) => {
      points[sticker] = onCircle(circle, slidAngle(circle, index, amount));
      sizes[sticker] = between(dots.map(i => SIZES[i]), index, 3, amount);
    });
    FACE_DOTS[circle].forEach((sticker, index, dots) => {
      points[sticker] = alongFace(circle, index, amount);
      sizes[sticker] = between(dots.map(i => SIZES[i]), index, 1, 2 * amount);
    });
    return [points, sizes];
  }

  draw(state, turn, hover) {
    const c = this.context, lit = turn ? turn.circle : hover?.circle;
    c.clearRect(0, 0, this.size, this.size);
    const ring = (circle, colour, width) => {
      c.beginPath();
      c.arc(...this.toScreen(CENTRES[circle]), RADII[circle] * this.scale, 0, TAU);
      c.strokeStyle = colour;
      c.lineWidth = width;
      c.stroke();
    };
    for (let circle = 0; circle < FACES; circle++) ring(circle, LINE, 1.3);
    if (lit !== undefined) ring(lit, GOLD, 3);
    const [points, sizes] = this.dots(turn);
    points.forEach((point, sticker) => {
      const colour = COLOURS[state[sticker]], pointed = hover?.sticker === sticker;
      c.beginPath();
      c.arc(...this.toScreen(point), sizes[sticker] * this.scale, 0, TAU);
      c.fillStyle = rgb(colour);
      c.fill();
      c.strokeStyle = pointed ? TEXT : rgb(colour, 0.4);
      c.lineWidth = pointed ? 2.5 : 1;
      c.stroke();
    });
  }

  // What is under the pointer: {sticker}, {circle} or null. `reach` is larger for fingers.
  pick(point, reach = 3) {
    const at = this.toDesign(point), all = [...Array(DOTS).keys()];
    const near = smallest(all, i => distance(HOME[i], at));
    if (distance(HOME[near], at) <= SIZES[near] + reach - 2) return { sticker: near };
    const gap = circle => Math.abs(distance(CENTRES[circle], at) - RADII[circle]);
    const circle = smallest([...Array(FACES).keys()], gap);
    return gap(circle) <= 3 + reach ? { circle } : null;
  }

  drag(hit, point) {
    return new CircleDrag(this, hit, point);
  }
}

// Follows the pointer around a circle.
class CircleDrag {
  constructor(view, hit, point) {
    this.view = view;
    this.start = view.toDesign(point);
    this.sticker = hit.sticker;
    if (hit.circle !== undefined) this.hold(hit.circle);
  }

  hold(circle) {
    this.circle = circle;
    this.last = angleOn(circle, this.start);
    this.dragged = 0;
    // Follow the dot that was grabbed, or the one nearest to where the line was grabbed
    this.index = smallest([...Array(15).keys()], i => distance(HOME[CIRCLE_DOTS[circle][i]], this.start));
  }

  // Of the dot's circles, the one that runs closest to the drag direction
  choose(at) {
    const move = [at[0] - this.start[0], at[1] - this.start[1]], home = HOME[this.sticker];
    return smallest(STICKERS[this.sticker][1], circle => {
      const x = home[0] - CENTRES[circle][0], y = home[1] - CENTRES[circle][1];
      return -Math.abs(move[1] * x - move[0] * y) / Math.hypot(x, y);
    });
  }

  // The turn so far, or null until the direction is clear
  move(point) {
    const at = this.view.toDesign(point);
    if (this.circle === undefined) {
      if (distance(at, this.start) < 4) return null;
      this.hold(this.choose(at));
    }
    const angle = angleOn(this.circle, at);
    this.dragged += wrap(angle - this.last);
    this.last = angle;
    // Which amount slides the grabbed dot this far? The angle always moves one way as the amount grows.
    const way = WAY[this.circle], home = slidAngle(this.circle, this.index, 0);
    let low = -10, high = 10;
    for (let i = 0; i < 24; i++) {
      const middle = (low + high) / 2;
      if ((slidAngle(this.circle, this.index, middle) - home) * way < this.dragged * way) low = middle;
      else high = middle;
    }
    return { circle: this.circle, amount: (low + high) / 2 };
  }
}

// ---- 3D ----

const DISTANCE = 6.5;                   // from the camera to the middle, where a face is 1 away
const LIGHT = [0.25, 0.6, 0.75].map(part => part / Math.hypot(0.25, 0.6, 0.75));

// Returns a function that turns a point by `amount` fifths of a turn, clockwise as seen from outside
function spin(face, amount) {
  const [x, y, z] = NORMALS[face], angle = -amount * FIFTH, cos = Math.cos(angle), sin = Math.sin(angle), rest = 1 - cos;
  const rows = [[cos + x * x * rest, x * y * rest - z * sin, x * z * rest + y * sin],
                [y * x * rest + z * sin, cos + y * y * rest, y * z * rest - x * sin],
                [z * x * rest - y * sin, z * y * rest + x * sin, cos + z * z * rest]];
  return point => [dot(rows[0], point), dot(rows[1], point), dot(rows[2], point)];
}

const still = point => point;

export class SolidView extends Canvas {
  constructor(element) {
    super(element);
    this.shown = [];                    // what was drawn, back to front, for finding the pointer
    this.aim(-0.157, 0.192);
  }

  aim(yaw, pitch) {
    this.yaw = yaw;
    this.pitch = Math.max(-1.5, Math.min(1.5, pitch));
    const [sy, cy, sp, cp] = [Math.sin(yaw), Math.cos(yaw), Math.sin(this.pitch), Math.cos(this.pitch)];
    this.look = [[cy, 0, sy], [sp * sy, cp, -sp * cy], [-cp * sy, sp, cp * cy]];
    this.eye = this.look[2].map(part => part * DISTANCE);
  }

  orbit(dx, dy) {
    this.aim(this.yaw + dx * 0.01, this.pitch + dy * 0.01);
  }

  get zoom() {
    return this.size * 0.345 * DISTANCE;
  }

  project(point) {
    const size = this.zoom / (DISTANCE - dot(this.look[2], point));
    return [this.size / 2 + dot(this.look[0], point) * size, this.size / 2 - dot(this.look[1], point) * size];
  }

  polygon(points, fill, edge, width = 1) {
    const c = this.context;
    c.beginPath();
    points.forEach(point => c.lineTo(...point));
    c.closePath();
    c.fillStyle = fill;
    c.fill();
    if (edge) {
      c.strokeStyle = edge;
      c.lineWidth = width;
      c.stroke();
    }
  }

  draw(state, turn, hover) {
    this.context.clearRect(0, 0, this.size, this.size);
    this.shown = [];
    const everything = [...SIDES.keys()], lit = turn ? turn.circle : hover?.circle;
    const part = (sides, rotate) => this.drawPart(sides, rotate, state, lit, hover);
    if (!turn) return part(everything, still);
    // A turning layer and the rest are two solids with a flat cut between them. The one on the
    // camera's side of the cut can't be hidden by the other, so it is drawn last.
    const layer = layers[turn.circle], rotate = spin(turn.circle, turn.amount);
    const parts = [[everything.filter(side => !layer.has(side)), still], [everything.filter(side => layer.has(side)), rotate]];
    const layerInFront = dot(NORMALS[turn.circle], this.eye) > DEPTH;
    if (!layerInFront) parts.reverse();
    part(...parts[0]);
    // Only the far solid's side of the cut can face the camera
    const wall = WALLS[turn.circle].map(point => this.project(parts[0][1](point)));
    this.polygon(wall, rgb(PLASTIC));
    part(...parts[1]);
  }

  drawPart(sides, rotate, state, lit, hover) {
    const facings = NORMALS.map(rotate);
    for (const side of sides) {
      const face = SIDE_FACE[side], facing = facings[face];
      if (dot(facing, this.eye) <= 1) continue;                 // the camera is behind this face
      const shade = 0.84 + 0.16 * Math.max(0, dot(facing, LIGHT)), centre = side >= DOTS;
      const outline = SIDES[side].map(point => this.project(rotate(point)));
      const plastic = lit !== undefined && layers[lit].has(side) ? mix(PLASTIC, GOLD_RGB, 0.75) : PLASTIC;
      this.polygon(outline, rgb(plastic, shade), rgb(PLASTIC));
      this.shown.push({ outline, hit: centre ? { circle: face } : { sticker: side } });
      const pointed = !centre && hover?.sticker === side;
      this.polygon(LABELS[side].map(point => this.project(rotate(point))),
                   rgb(COLOURS[centre ? face : state[side]], shade), pointed ? TEXT : null, 3);
    }
  }

  // What is under the pointer: {sticker}, {circle} for a centre, or null
  pick([x, y]) {
    for (const { outline, hit } of [...this.shown].reverse()) {
      const crosses = outline.map(([px, py], i) => {
        const [qx, qy] = outline[(i + 1) % outline.length];
        return (qx - px) * (y - py) - (qy - py) * (x - px);
      });
      if (crosses.every(cross => cross >= 0) || crosses.every(cross => cross <= 0)) return hit;
    }
    return null;
  }

  drag(hit, point) {
    return hit.sticker === undefined ? new TwistDrag(this, hit.circle) : new StickerDrag(this, hit.sticker, point);
  }
}

// Pulls a sticker across the surface, keeping it under the pointer.
const STEPS = 24, MIDDLE = 2 * STEPS;   // path points in each fifth of a turn, and where the path starts

class StickerDrag {
  constructor(view, sticker, point) {
    this.start = point;
    this.paths = STICKERS[sticker][1].map(circle => ({ circle, points: this.path(view, sticker, circle) }));
  }

  // Where the sticker goes on screen, up to two fifths of a turn either way, from where it is now
  path(view, sticker, circle) {
    const here = view.project(PLACES[sticker]), usual = view.zoom / DISTANCE * FIFTH / STEPS * 0.8;
    const [back, on] = [-1, 1].map(sign => {
      const points = [[0, 0]];
      let hidden = false, along = null;
      for (let k = 1; k <= MIDDLE; k++) {
        const rotate = spin(circle, sign * k / STEPS), last = points.at(-1);
        hidden ||= dot(rotate(NORMALS[SIDE_FACE[sticker]]), view.eye) < 1.5;
        if (!hidden || !along) {
          const at = view.project(rotate(PLACES[sticker])).map((part, i) => part - here[i]);
          along = [at[0] - last[0], at[1] - last[1]];
          if (!hidden) {
            points.push(at);
            continue;
          }
        }
        const length = Math.hypot(...along);    // out of sight, or nearly: carry straight on
        points.push(along.map((part, i) => last[i] + part / length * usual));
      }
      return points;
    });
    return [...back.slice(1).reverse(), ...on];
  }

  // The turn so far, or null until the direction is clear
  move(point) {
    const move = [point[0] - this.start[0], point[1] - this.start[1]], far = Math.hypot(...move);
    if (!this.settled) {
      if (far < 6 && !this.held) return null;
      this.settled = far > 32;          // on a tilted face both ways can look alike at first
      const best = smallest(this.paths, path => Math.min(...path.points.map(p => distance(p, move))));
      if (best !== this.held) {
        this.held = best;
        this.at = MIDDLE;
      }
    }
    // Look for the nearest point close to the last one, because a path can come back past itself
    const { circle, points } = this.held, gap = i => distance(points[i], move);
    for (;;) {
      const near = [];
      for (let i = Math.max(0, this.at - 6); i <= Math.min(points.length - 1, this.at + 6); i++) near.push(i);
      const nearest = smallest(near, gap);
      if (gap(nearest) >= gap(this.at)) break;
      this.at = nearest;
    }
    // Between the points, so that the turn is smooth
    let best = [Infinity, this.at];
    for (const k of [this.at - 1, this.at]) {
      if (k < 0 || k >= points.length - 1) continue;
      const step = [points[k + 1][0] - points[k][0], points[k + 1][1] - points[k][1]];
      const along = (move[0] - points[k][0]) * step[0] + (move[1] - points[k][1]) * step[1];
      const share = Math.max(0, Math.min(1, along / Math.max(1e-9, step[0] ** 2 + step[1] ** 2)));
      const off = distance([points[k][0] + share * step[0], points[k][1] + share * step[1]], move);
      if (off < best[0]) best = [off, k + share];
    }
    return { circle, amount: (best[1] - MIDDLE) / STEPS };
  }
}

// Grabs a centre and twists its face, by moving the pointer round it.
class TwistDrag {
  constructor(view, circle) {
    this.circle = circle;
    this.centre = view.project(NORMALS[circle]);
    this.last = null;
    this.dragged = 0;
  }

  move(point) {
    const x = point[0] - this.centre[0], y = point[1] - this.centre[1];
    if (Math.hypot(x, y) >= 14) {       // any closer to the middle and the angle can't be told
      const angle = Math.atan2(y, x);
      if (this.last !== null) this.dragged += wrap(angle - this.last);
      this.last = angle;
    }
    return this.last === null ? null : { circle: this.circle, amount: this.dragged / FIFTH };
  }
}
