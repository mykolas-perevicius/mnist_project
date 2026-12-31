// The map uses the same inference code as a visitor's drawing.
const fs = require("node:fs");
const { predict, decode } = require("../docs/network");
require("../docs/weights");
const models = globalThis.weights.map(decode);
const bytes = fs.readFileSync(process.argv[2]);
const rows = new Float32Array((bytes.length / 784) * 158);
for (let start = 0; start < bytes.length; start += 784) {
  const x = Float32Array.from(
    bytes.subarray(start, start + 784),
    (v) => v / 255,
  );
  const offset = (start / 784) * 158;
  models.forEach((model, j) => {
    const trace = {};
    const result = predict(x, model, trace);
    rows.set(result.probabilities, offset + 128 + j * 10);
    if (j === 2) rows.set(trace.inputs[6], offset);
  });
}
fs.writeFileSync(process.argv[3], rows);
