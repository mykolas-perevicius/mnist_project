"use strict";

// The two original classes stay fixed even when erasing a pixel flips the guess.
function* occlusion(image, classify) {
  const p = classify(image);
  const [first, second] = [...p.keys()].sort((a, b) => p[b] - p[a]);
  const margin = (q) => Math.log(q[first]) - Math.log(q[second]);
  const baseline = margin(p),
    copy = image.slice();
  for (let i = 0; i < copy.length; i++) {
    if (!copy[i]) continue;
    copy[i] = 0;
    const delta = baseline - margin(classify(copy));
    copy[i] = image[i];
    yield { i, delta, first, second };
  }
}

function blend(a, b, t) {
  return a.map((v, i) => v * (1 - t) + b[i] * t);
}

// Transform after centring so a shift is not undone by the next inference.
function distort(image, kind, value) {
  const read = (x, y) =>
    x < 0 || x >= 28 || y < 0 || y >= 28 ? 0 : image[28 * y + x];
  // Separable Gaussian with zero outside the image. Value is sigma in pixels.
  if (kind === "blur") {
    if (!value) return image.slice();
    const r = Math.ceil(3 * value);
    const kernel = Array.from({ length: 2 * r + 1 }, (_, i) =>
      Math.exp(-0.5 * ((i - r) / value) ** 2),
    );
    const sum = kernel.reduce((a, b) => a + b, 0);
    const horizontal = image.map((_, i) => {
      let v = 0;
      for (let k = -r; k <= r; k++)
        v += read((i % 28) + k, Math.floor(i / 28)) * kernel[k + r];
      return v / sum;
    });
    return image.map((_, i) => {
      let v = 0;
      for (let k = -r; k <= r; k++)
        v += (horizontal[i + 28 * k] || 0) * kernel[k + r];
      return v / sum;
    });
  }
  const angle = (value * Math.PI) / 180,
    c = Math.cos(angle),
    s = Math.sin(angle);
  return image.map((v, i) => {
    const x = i % 28,
      y = Math.floor(i / 28);
    if (kind === "shift") return read(x - value, y);
    if (kind === "thicken") {
      const r = Math.ceil(value);
      let inner = v,
        outer = v;
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          const p = read(x + dx, y + dy);
          outer = Math.max(outer, p);
          if (Math.max(Math.abs(dx), Math.abs(dy)) < r)
            inner = Math.max(inner, p);
        }
      return inner + (outer - inner) * (1 + value - r);
    }
    const u = c * (x - 13.5) + s * (y - 13.5) + 13.5,
      w = -s * (x - 13.5) + c * (y - 13.5) + 13.5;
    const a = Math.floor(u),
      b = Math.floor(w),
      f = u - a,
      g = w - b;
    return (
      (1 - g) * ((1 - f) * read(a, b) + f * read(a + 1, b)) +
      g * ((1 - f) * read(a, b + 1) + f * read(a + 1, b + 1))
    );
  });
}

// 14x14 average-pooled input, eight tanh units and one sigmoid P(B).
function features(image) {
  return Float64Array.from({ length: 196 }, (_, i) => {
    const j = 2 * (i % 14) + 56 * Math.floor(i / 14);
    return (image[j] + image[j + 1] + image[j + 28] + image[j + 29]) / 4;
  });
}
class Tiny {
  constructor(random = Math.random) {
    const init = () => (random() - 0.5) * 0.3;
    this.w = Array.from({ length: 8 }, () =>
      Float64Array.from({ length: 196 }, init),
    );
    this.b = new Float64Array(8);
    this.v = Float64Array.from({ length: 8 }, init);
    this.bias = 0;
  }
  forward(x) {
    const h = this.w.map((row, k) =>
      Math.tanh(row.reduce((sum, w, i) => sum + w * x[i], this.b[k])),
    );
    const z = h.reduce((sum, v, k) => sum + v * this.v[k], this.bias);
    return { h, p: 1 / (1 + Math.exp(-z)) };
  }
  epoch(samples) {
    for (const { x, y } of samples) {
      const { h, p } = this.forward(x);
      const update = 0.05 * (y - p);
      this.bias += update;
      for (let k = 0; k < h.length; k++) {
        const d = update * this.v[k] * (1 - h[k] * h[k]);
        this.v[k] += update * h[k];
        this.b[k] += d;
        for (let i = 0; i < x.length; i++) this.w[k][i] += d * x[i];
      }
    }
    let loss = 0,
      correct = 0;
    for (const { x, y } of samples) {
      const { p } = this.forward(x);
      loss -= Math.log(y ? p : 1 - p);
      correct += Number(p >= 0.5 === Boolean(y));
    }
    return { loss: loss / samples.length, correct };
  }
}
if (typeof module !== "undefined")
  module.exports = { occlusion, distort, blend, Tiny, features };
