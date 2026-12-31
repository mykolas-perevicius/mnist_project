"use strict";
// Row-major greyscale in [0,1]. Fit the ink, then align its centre of mass.
// Distribute each input square over output pixels by area (including upscaling).
function prepare(pixels, size, fit = true) {
  let left = size,
    top = size,
    right = -1,
    bottom = -1;
  for (let i = 0; i < pixels.length; i++) {
    if (pixels[i] < 1 / 255) continue;
    const x = i % size,
      y = Math.floor(i / size);
    left = Math.min(left, x);
    right = Math.max(right, x);
    top = Math.min(top, y);
    bottom = Math.max(bottom, y);
  }
  const out = new Float32Array(784);
  if (right < 0) return out;
  const scale = fit
    ? 20 / Math.max(right - left + 1, bottom - top + 1)
    : 28 / size;
  const dx = fit ? 14 - (scale * (left + right + 1)) / 2 : 0;
  const dy = fit ? 14 - (scale * (top + bottom + 1)) / 2 : 0;
  for (let y = top; y <= bottom; y++) {
    for (let x = left; x <= right; x++) {
      const v = pixels[y * size + x];
      if (!v) continue;
      const a = x * scale + dx,
        b = y * scale + dy;
      for (let j = Math.floor(b); j < Math.min(28, b + scale); j++) {
        const h = Math.min(j + 1, b + scale) - Math.max(j, b);
        for (let i = Math.floor(a); i < Math.min(28, a + scale); i++) {
          out[j * 28 + i] +=
            v * h * (Math.min(i + 1, a + scale) - Math.max(i, a));
        }
      }
    }
  }
  if (!fit) return out;
  let mass = 0,
    mx = 0,
    my = 0;
  out.forEach((v, i) => {
    mass += v;
    mx += v * (i % 28);
    my += v * Math.floor(i / 28);
  });
  const sx = Math.round(13.5 - mx / mass),
    sy = Math.round(13.5 - my / mass);
  const centred = new Float32Array(784);
  out.forEach((v, i) => {
    const x = (i % 28) + sx,
      y = Math.floor(i / 28) + sy;
    if (x >= 0 && x < 28 && y >= 0 && y < 28) centred[y * 28 + x] = v;
  });
  return centred;
}

function decode(model) {
  return model.map(
    (s) =>
      new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer),
  );
}

function dense(input, weights, bias, last) {
  const out = Float64Array.from(bias);
  for (let i = 0; i < input.length; i++) {
    if (!input[i]) continue;
    const offset = i * out.length;
    for (let j = 0; j < out.length; j++)
      out[j] += input[i] * weights[offset + j];
  }
  if (!last) return out.map((v) => Math.max(0, v));
  const peak = Math.max(...out);
  const exp = out.map((v) => Math.exp(v - peak));
  const sum = exp.reduce((a, b) => a + b);
  return exp.map((v) => v / sum);
}

// TensorFlow SAME padding, NHWC activations and [y,x,in,out] kernels.
function conv(input, size, weights, bias) {
  const channels = input.length / (size * size),
    count = bias.length;
  const out = new Float32Array(size * size * count);
  const sum = new Float64Array(count);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      sum.set(bias);
      for (let j = -1; j <= 1; j++) {
        if (y + j < 0 || y + j >= size) continue;
        for (let i = -1; i <= 1; i++) {
          if (x + i < 0 || x + i >= size) continue;
          const pos = ((y + j) * size + x + i) * channels;
          const kernel = ((j + 1) * 3 + i + 1) * channels;
          for (let c = 0; c < channels; c++) {
            const value = input[pos + c];
            if (!value) continue;
            const offset = (kernel + c) * count;
            for (let k = 0; k < count; k++)
              sum[k] += value * weights[offset + k];
          }
        }
      }
      for (let k = 0; k < count; k++)
        out[(y * size + x) * count + k] = Math.max(0, sum[k]);
    }
  }
  return out;
}

function pool(input, size, channels) {
  const row = size * channels,
    out = new Float32Array(input.length / 4);
  let index = 0;
  for (let y = 0; y < size; y += 2) {
    for (let x = 0; x < size; x += 2) {
      for (let c = 0; c < channels; c++) {
        const i = y * row + x * channels + c;
        out[index++] = Math.max(
          input[i],
          input[i + channels],
          input[i + row],
          input[i + row + channels],
        );
      }
    }
  }
  return out;
}

function predict(input, weights, trace) {
  let maps,
    i = 0;
  if (weights.length === 8) {
    maps = conv(input, 28, weights[0], weights[1]);
    const second = conv(pool(maps, 28, 32), 14, weights[2], weights[3]);
    input = pool(second, 14, 64);
    if (trace) {
      trace.first = maps;
      trace.second = second;
    }
    i = 4;
  }
  if (trace) {
    trace.inputs = [];
    trace.start = i;
  }
  for (; i < weights.length; i += 2) {
    if (trace) trace.inputs[i] = input;
    input = dense(input, weights[i], weights[i + 1], i === weights.length - 2);
  }
  return { probabilities: input, maps };
}

// Reverse one ReLU + max-pool + SAME convolution. Only the winning positive
// activation receives each upstream derivative (first maximum on ties).
function reverseBlock(up, activation, size, weights, channels, count) {
  const grad = new Float64Array(size * size * channels);
  const row = size * count;
  let index = 0;
  for (let y = 0; y < size; y += 2) {
    for (let x = 0; x < size; x += 2) {
      for (let k = 0; k < count; k++) {
        const delta = up[index++];
        if (!delta) continue;
        const start = (y * size + x) * count + k;
        let best = start;
        for (const shift of [count, row, row + count]) {
          if (activation[start + shift] > activation[best])
            best = start + shift;
        }
        if (!activation[best]) continue;
        const px = x + ((best - start) % row) / count;
        const py = y + Math.floor((best - start) / row);
        for (let j = -1; j <= 1; j++)
          for (let i = -1; i <= 1; i++) {
            if (px + i < 0 || px + i >= size || py + j < 0 || py + j >= size)
              continue;
            const pos = ((py + j) * size + px + i) * channels;
            const kernel = ((j + 1) * 3 + i + 1) * channels;
            for (let c = 0; c < channels; c++)
              grad[pos + c] += delta * weights[(kernel + c) * count + k];
          }
      }
    }
  }
  return grad;
}

// The winner's log odds against the runner-up equal their logit difference.
// Multiplying its derivative by the ink estimates the effect of removing ink.
function inkGradient(image, weights, trace, first, second) {
  let grad = new Float64Array(10);
  grad[first] = 1;
  grad[second] = -1;
  for (let i = weights.length - 2; i >= trace.start; i -= 2) {
    const activations = trace.inputs[i];
    const next = new Float64Array(activations.length);
    for (let j = 0; j < next.length; j++) {
      if (!activations[j]) continue;
      for (let k = 0; k < grad.length; k++)
        next[j] += weights[i][j * grad.length + k] * grad[k];
    }
    grad = next;
  }
  if (trace.start === 4) {
    grad = reverseBlock(grad, trace.second, 14, weights[2], 32, 64);
    grad = reverseBlock(grad, trace.first, 28, weights[0], 1, 32);
  }
  return image.map((v, i) => v * grad[i]);
}

if (typeof module !== "undefined")
  module.exports = { prepare, decode, predict, inkGradient };
