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
