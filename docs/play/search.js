// The thinking, in a worker so the page stays smooth: loads the network and searches for solutions.
import { beamSearch } from "./beam.js";
import { openNetwork } from "./runtime.js";

const WIDTHS = [8192, 4096, 2048, 1024, 512, 256];
const PATIENCE = 15;                    // seconds; the widest search expected to finish in this time is used
const GPU_BATCH = 1024, CPU_BATCH = 64;

let bytes, score, width, device, job = 0;
let searching = Promise.resolve();      // the network can only work on one search at a time

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The network file gave error ${response.status}`);
  const total = Number(response.headers.get("content-length")), parts = [];
  const compressed = response.headers.get("content-encoding");
  let loaded = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    postMessage({ type: "loading", part: total && !compressed ? Math.min(1, loaded / total) : null });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function openGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter || adapter.info?.isFallbackAdapter) throw new Error("No graphics card available");
  return openNetwork(bytes, "gpu", GPU_BATCH);
}

function ask(worker, message) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data);
    worker.onerror = event => reject(new Error(event.message || "A worker couldn't start"));
    worker.postMessage(message);
  });
}

async function openCpu() {
  const count = Math.max(1, Math.min(8, Math.floor((navigator.hardwareConcurrency || 2) / 2)));
  const workers = Array.from({ length: count }, () =>
    new Worker(new URL("cpu.js", import.meta.url), { type: "module" }));
  await Promise.all(workers.map(worker => ask(worker, { bytes, batch: CPU_BATCH })));
  return async states => {
    const total = states.length / 120, scores = new Float32Array(total * 24);
    let next = 0;
    await Promise.all(workers.map(async worker => {
      while (next < total) {
        const start = next;
        next += CPU_BATCH;
        const part = states.slice(start * 120, (start + CPU_BATCH) * 120);
        scores.set((await ask(worker, { states: part })).scores, start * 24);
      }
    }));
    return scores;
  };
}

// Time the network, then pick how wide this computer can search.
async function measure() {
  const count = device === "gpu" ? GPU_BATCH * 4 : CPU_BATCH * 16;
  const trial = Uint8Array.from({ length: count * 120 }, () => Math.random() * 12);
  await score(trial);                   // the first run is slow while things are set up
  const start = performance.now();
  await score(trial);
  const perSecond = count / (performance.now() - start) * 1000;
  // A solution to a full scramble takes about 150 turns
  width = WIDTHS.find(w => w * 150 / perSecond < PATIENCE) ?? WIDTHS.at(-1);
}

async function open(wanted) {
  device = wanted;
  score = await (device === "gpu" ? openGpu() : openCpu());
  await measure();
  postMessage({ type: "ready", device, width });
}

async function load(wanted) {
  bytes = await download(new URL("network.onnx", import.meta.url));
  postMessage({ type: "starting" });
  if (wanted !== "cpu") {
    try {
      return await open("gpu");
    } catch (error) {
      console.info("Using the processor instead of the graphics card:", error);
    }
  }
  await open("cpu");
}

async function solve(id, state) {
  const start = performance.now();
  let looked = 0;
  const onTurn = (turn, guess, count) => {
    looked += count;
    postMessage({ type: "thinking", id, turn, guess, looked });
    return id === job;
  };
  // If a narrow search finds nothing, try again with a wider one
  for (let wide = width; id === job; wide *= 2) {
    let actions;
    try {
      actions = await beamSearch(score, state, wide, onTurn);
    } catch (error) {
      if (device === "cpu") throw error;
      await open("cpu");                // the graphics card stopped working
      wide = width / 2;
      continue;
    }
    if (id !== job) return;
    if (actions || wide >= WIDTHS[0]) {
      postMessage({ type: "answer", id, actions, looked, seconds: (performance.now() - start) / 1000 });
      return;
    }
  }
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "load") await load(data.device);
    if (data.type === "stop") job = 0;
    if (data.type === "solve") {
      job = data.id;                    // this also stops the search before it
      const search = searching.then(() => solve(data.id, data.state));
      searching = search.catch(() => {});
      await search;
    }
  } catch (error) {
    postMessage({ type: "error", message: String(error.message || error) });
  }
};
