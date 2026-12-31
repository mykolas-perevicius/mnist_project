"use strict";

// Fixed-point format from scripts/build_map.py, little endian.
function mapModel(packet) {
  function bytes(encoded) {
    const s = atob(encoded),
      out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  function words(encoded, signed = false) {
    const data = new DataView(bytes(encoded).buffer);
    const out = signed
      ? new Int16Array(data.byteLength / 2)
      : new Uint16Array(data.byteLength / 2);
    for (let i = 0; i < out.length; i++) out[i] = data.getUint16(i * 2, true);
    return out;
  }
  const ids = words(packet.ids),
    labels = bytes(packet.labels),
    limits = words(packet.limits);
  const codes = bytes(packet.codes),
    guesses = words(packet.guesses),
    xy = words(packet.xy);
  const layers = packet.layers.map((s) => words(s, true));
  const distances = Float64Array.from(limits, (v) => v * v);
  function quantize(hidden) {
    // Match float32 extraction and NumPy round-to-even, including half steps.
    return Uint8Array.from(hidden, (v, k) => {
      const value = (Math.fround(v) * 32640) / limits[k],
        lo = Math.floor(value);
      return Math.min(
        255,
        value - lo === 0.5 ? lo + (lo % 2) : Math.round(value),
      );
    });
  }
  function project(code) {
    let x = Float64Array.from(code, (v, k) => (v * limits[k]) / 326400);
    for (let layer = 0; layer < layers.length; layer++) {
      const W = layers[layer],
        n = W.length / (x.length + 1);
      const next = Float64Array.from(W.subarray(x.length * n));
      for (let i = 0; i < x.length; i++) {
        if (!x[i]) continue;
        for (let j = 0; j < n; j++) next[j] += x[i] * W[i * n + j];
      }
      x = next.map((v) => (layer === 2 ? v : Math.max(0, v)) / 4096);
    }
    const [cx, cy, span] = packet.transform;
    return [0, 1].map((k) =>
      Math.round(65535 * (0.5 + (x[k] * 1e6 - (k ? cy : cx)) / span)),
    );
  }
  function closest(query, exclude = -1) {
    // Constant factor (128*255)^-2 cancels when ranking Euclidean distances.
    const best = [],
      scores = [];
    for (let row = 0; row < ids.length; row++) {
      if (row === exclude) continue;
      let d = 0;
      for (let k = 0; k < 128; k++) {
        const diff = codes[row * 128 + k] - query[k];
        d += distances[k] * diff * diff;
        if (d >= scores[4]) break;
      }
      if (d >= scores[4]) continue;
      let i = best.length;
      while (i > 0 && scores[i - 1] > d) i--;
      best.splice(i, 0, row);
      scores.splice(i, 0, d);
      if (best.length > 5) {
        best.pop();
        scores.pop();
      }
    }
    return best;
  }
  return {
    ids,
    labels,
    xy,
    guesses,
    quantize,
    project,
    closest,
    code: (i) => codes.subarray(i * 128, i * 128 + 128),
  };
}
if (typeof module !== "undefined") module.exports = mapModel;
