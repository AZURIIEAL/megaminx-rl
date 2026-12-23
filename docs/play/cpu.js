// One of several workers that share the scoring when there's no usable graphics card.
import { openNetwork } from "./runtime.js";

let score;

onmessage = async ({ data }) => {
  try {
    if (data.bytes) {
      score = await openNetwork(data.bytes, "cpu", data.batch);
      postMessage({ ready: true });
    } else {
      postMessage({ scores: await score(data.states) });
    }
  } catch (error) {
    postMessage({ error: String(error) });
  }
};
