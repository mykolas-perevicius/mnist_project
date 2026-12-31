const test = require("node:test");
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const mapModel = require("../docs/projection");
const report = require("../results/map.json");
require("../docs/points");
const data = globalThis.digitPoints;
const model = mapModel(data);
test("map payload, indices and labels agree with the report", () => {
  const size = fs
    .readdirSync("docs")
    .reduce((sum, f) => sum + fs.statSync("docs/" + f).size, 0);
  assert.ok(size - 4109699 < 1500000);
  assert.equal(
    createHash("sha256")
      .update(fs.readFileSync("docs/points.js"))
      .digest("hex"),
    report.sha256,
  );
  assert.equal(model.ids.length, 3000);
  assert.equal(new Set(model.ids).size, 3000);
  assert.ok(model.ids.every((i) => i < 10000));
  assert.deepEqual(data.hits, report.map_hits);
  for (let i = 0; i < 10; i++)
    assert.equal(model.labels.filter((x) => x === i).length, 300);
  assert.equal(model.guesses.length, 9000);
  assert.ok(model.guesses.every((g) => g < 10010 && g % 1001 >= 100));
});
test("all landmark coordinates come from the visitor projection", () => {
  for (let i = 0; i < 3000; i++) {
    assert.deepEqual(
      model.project(model.code(i)),
      Array.from(model.xy.subarray(i * 2, i * 2 + 2)),
    );
  }
});
test("bounded search agrees with full 128-dimensional sort and excludes self", () => {
  const scale = Buffer.from(data.limits, "base64");
  for (const index of [0, 500, 999, 2999]) {
    const q = model.code(index);
    const scores = Array.from(model.ids, (_, i) => {
      const v = model.code(i);
      const d = v.reduce(
        (sum, x, k) => sum + ((x - q[k]) * scale.readUInt16LE(k * 2)) ** 2,
        0,
      );
      return { i, d };
    });
    assert.deepEqual(
      model.closest(q, index),
      scores
        .filter((p) => p.i !== index)
        .sort((a, b) => a.d - b.d)
        .slice(0, 5)
        .map((p) => p.i),
    );
  }
});
