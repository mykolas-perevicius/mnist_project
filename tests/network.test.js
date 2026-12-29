const test = require("node:test");
const assert = require("node:assert/strict");
const { decode, prepare, predict } = require("../docs/network");
require("../docs/weights");
require("../docs/examples");

test("empty pad, scale, aspect ratio and translation", () => {
  const pad = new Float32Array(784);
  assert.deepEqual(prepare(pad, 28), pad);
  function rectangle(offset) {
    pad.fill(0);
    for (let y = 0; y < 10; y++)
      pad.fill(1, offset + y * 28, offset + y * 28 + 5);
    return prepare(pad, 28);
  }
  const a = rectangle(0);
  assert.deepEqual(a, rectangle(18 * 28 + 23));
  assert.equal(
    a.reduce((x, y) => x + y),
    200,
  );
  assert.equal(a.indexOf(1), 4 * 28 + 9);
});

test("centre uses ink mass even when the bounding box is asymmetric", () => {
  const pixels = new Float32Array(784);
  pixels.fill(1, 0, 6);
  pixels[15] = 0.2;
  const fitted = prepare(pixels, 28);
  const x =
    fitted.reduce((s, v, i) => s + v * (i % 28), 0) /
    fitted.reduce((s, v) => s + v);
  assert.ok(Math.abs(x - 13.5) <= 0.5);
});

test("gallery reproduces saved misses and valid probabilities", () => {
  const models = globalThis.weights.map(decode);
  for (const item of globalThis.examples) {
    const input = Float32Array.from(
      atob(item.pixels),
      (c) => c.charCodeAt(0) / 255,
    );
    models.forEach((model, j) => {
      const { probabilities: p, maps } = predict(input, model);
      assert.equal(p.length, 10);
      assert.ok(p.every((v) => v >= 0 && v <= 1));
      assert.ok(Math.abs(p.reduce((s, v) => s + v) - 1) < 1e-6);
      assert.equal(p.indexOf(Math.max(...p)), item.guesses[j]);
      assert.notEqual(item.guesses[j], item.label);
      if (j === 2) {
        assert.equal(maps.length, 784 * 32);
        assert.ok(maps.every((v) => v >= 0) && maps.some((v) => v > 0));
      }
    });
  }
});

const { occlusion, distort, blend, Tiny, features } = require("../docs/lab");
test("ink-only occlusion matches brute-force erasure at all 784 positions", () => {
  const x = Float32Array.from(
    atob(globalThis.examples[0].pixels),
    (c) => c.charCodeAt(0) / 255,
  );
  for (const model of globalThis.weights.map(decode)) {
    const classify = (image) => predict(image, model).probabilities;
    const p = classify(x);
    const first = p.indexOf(Math.max(...p));
    const runner = p.indexOf([...p].sort((a, b) => b - a)[1]);
    const fast = new Float64Array(784);
    for (const { i, delta } of occlusion(x, classify)) fast[i] = delta;
    let maxError = 0;
    for (let i = 0; i < 784; i++) {
      const copy = x.slice();
      copy[i] = 0;
      const q = classify(copy);
      const expected = Math.log(
        (p[first] * q[runner]) / (p[runner] * q[first]),
      );
      maxError = Math.max(maxError, Math.abs(fast[i] - expected));
    }
    assert.ok(maxError < 1e-10, String(maxError));
    assert.ok(fast.some((v) => v > 0) && fast.some((v) => v < 0));
  }
});
test("distortions and pixel morph preserve endpoints", () => {
  const x = new Float32Array(784);
  x[28 * 10 + 9] = 1;
  const b = distort(x, "shift", 4);
  assert.equal(b[28 * 10 + 13], 1);
  assert.equal(
    distort(x, "thicken", 1).reduce((a, b) => a + b),
    9,
  );
  assert.ok(distort(x, "rotate", 90)[9 * 28 + 17] > 0.999);
  for (const mode of ["shift", "rotate", "thicken"])
    assert.deepEqual(distort(x, mode, 0), x);
  assert.deepEqual(blend(x, b, 0), x);
  assert.deepEqual(blend(x, b, 1), b);
  assert.equal(blend(x, b, 0.5)[28 * 10 + 9], 0.5);
});
test("both layers learn distinct symbols and reduce training loss", () => {
  let seed = 71;
  const net = new Tiny(() => (seed = (seed * 16807) % 2147483647) / 2147483647);
  const w = net.w[0].slice(),
    v = net.v.slice();
  const set = Array.from({ length: 20 }, (_, i) => {
    const data = new Float32Array(784);
    for (let j = 4; j < 24; j++) data[i % 2 ? j * 28 + 14 : 14 * 28 + j] = 1;
    return { x: features(data), y: i % 2 };
  });
  const initial = net.epoch(set);
  let final;
  for (let i = 1; i < 21; i++) final = net.epoch(set);
  assert.ok(final.loss < initial.loss);
  assert.equal(final.correct, 20);
  assert.notDeepEqual(net.w[0], w);
  assert.notDeepEqual(net.v, v);
});

test("Gaussian blur preserves a centred impulse's mass and symmetry", () => {
  const x = new Float32Array(784);
  const i = 14 * 28 + 14;
  x[i] = 1;
  assert.deepEqual(distort(x, "blur", 0), x);
  const soft = distort(x, "blur", 1.5);
  assert.ok(soft[i] > soft[i + 1] && soft[i] < 1);
  assert.ok(Math.abs(soft[i + 1] - soft[i - 28]) < 1e-7);
  assert.ok(Math.abs(soft.reduce((a, b) => a + b) - 1) < 1e-6);
});
test("live map estimates the local log-odds change when ink fades", () => {
  const { inkGradient } = require("../docs/network");
  const x = Float32Array.from(
    atob(globalThis.examples[0].pixels),
    (c) => c.charCodeAt(0) / 255,
  );
  for (const model of globalThis.weights.map(decode)) {
    const trace = {};
    const p = predict(x, model, trace).probabilities;
    const [first, second] = [...p.keys()].sort((a, b) => p[b] - p[a]);
    const map = inkGradient(x, model, trace, first, second);
    const margin = (q) => Math.log(q[first] / q[second]);
    let delta = 0,
      error = 0;
    for (const i of [...x.keys()]
      .filter((i) => x[i] > 0.2)
      .filter((_, j) => j % 5 === 0)) {
      const faded = x.slice();
      faded[i] *= 0.999;
      const observed =
        (margin(p) - margin(predict(faded, model).probabilities)) / 0.001;
      error += Math.abs(observed - map[i]);
      delta += Math.abs(observed);
    }
    assert.ok(delta > 0 && error / delta < 0.03, String(error / delta));
  }
});
