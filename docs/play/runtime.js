// Loads ONNX Runtime, the library that runs the network, and wraps the network in a function.
const LIBRARY = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

export async function openNetwork(bytes, device, batch) {
  const ort = await import(`${LIBRARY}ort.${device === "gpu" ? "webgpu" : "wasm"}.min.mjs`);
  ort.env.wasm.wasmPaths = LIBRARY;
  ort.env.wasm.numThreads = 1;          // more would need headers that GitHub Pages can't send
  ort.env.logLevel = "error";
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [device === "gpu" ? "webgpu" : "wasm"],
  });
  // Every batch has the same size, so the graphics card can reuse its memory.
  return async function score(states) {
    const count = states.length / 120, scores = new Float32Array(count * 24);
    for (let start = 0; start < count; start += batch) {
      const part = new Int32Array(batch * 120);
      part.set(states.subarray(start * 120, (start + batch) * 120));
      const input = new ort.Tensor("int32", part, [batch, 120]);
      const output = await session.run({ states: input });
      scores.set(output.scores.data.subarray(0, Math.min(batch, count - start) * 24), start * 24);
    }
    return scores;
  };
}
