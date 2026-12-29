// Batch runner for the same code and weights loaded by docs/index.html.
const fs = require("node:fs");
const { prepare, predict, decode } = require("../docs/network");
require("../docs/weights");
const models = globalThis.weights.map(decode);
const [, , mode, src, dest] = process.argv;
const images = new Float32Array(fs.readFileSync(src).buffer);
const output = new Float32Array(
  (images.length / 784) * (mode === "fit" ? 784 : 30),
);
for (let i = 0; i < images.length / 784; i++) {
  const image = images.subarray(i * 784, (i + 1) * 784);
  if (mode === "fit") output.set(prepare(image, 28), i * 784);
  else
    models.forEach((model, j) =>
      output.set(predict(image, model).probabilities, i * 30 + j * 10),
    );
}
fs.writeFileSync(dest, output);
