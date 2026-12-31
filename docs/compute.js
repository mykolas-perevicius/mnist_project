"use strict";

// The same runtime can execute on the page if a file viewer disables workers.
function computation(models, send) {
  // The job id changes on every redraw. Slider moves keep the same series
  // ticket so an in-flight confidence curve survives rapid scrubbing.
  let latest,
    lastSeries,
    lastEstimate = -Infinity;
  const alpha = new Float32Array(280 * 280);
  return function run({ id, input, explain, series, rgba, mapping }) {
    latest = id;
    if (rgba) {
      for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3] / 255;
      input = prepare(alpha, 280);
    }
    if (!input || !input.some(Boolean)) {
      lastSeries = null;
      send({ id, outputs: [], input: new Float32Array(784) });
      return;
    }
    const raw = input;
    if (series && series.value) input = distort(raw, series.kind, series.value);
    const traces = models.map((_, j) =>
      explain || (mapping && j === 2) ? {} : undefined,
    );
    const outputs = models.map((m, j) => predict(input, m, traces[j]));
    if (mapping) outputs[2].embedding = traces[2].inputs[6];
    send({ id, outputs, input });
    if (explain) {
      // Leave time for newer strokes to supersede this gradient on a busy CPU.
      // Compute at most ten previews per second, including the trailing one.
      function preview() {
        if (id !== latest) return;
        lastEstimate = performance.now();
        const estimates = outputs.map(({ probabilities: p }, j) => {
          const [first, second] = [...p.keys()].sort((a, b) => p[b] - p[a]);
          return inkGradient(input, models[j], traces[j], first, second);
        });
        send({ id, estimates });
      }
      const wait = 100 - (performance.now() - lastEstimate);
      if (wait > 0) setTimeout(preview, wait);
      else preview();
      const tasks = models.map((model) =>
        occlusion(input, (x) => predict(x, model).probabilities),
      );
      const exact = models.map(() => new Float64Array(784));
      function refine() {
        if (id !== latest) return;
        const start = performance.now();
        do {
          for (let j = 0; j < tasks.length; j++) {
            const step = tasks[j].next();
            if (step.done) {
              send({ id, exact });
              return;
            }
            exact[j][step.value.i] = step.value.delta;
          }
        } while (performance.now() - start < 12);
        setTimeout(refine, 0);
      }
      setTimeout(refine, 200);
    }
    if (series && series.ticket !== lastSeries) {
      lastSeries = series.ticket;
      const picks = models.map((model, j) => {
        const p = !series.value
          ? outputs[j].probabilities
          : predict(raw, model).probabilities;
        return p.indexOf(Math.max(...p));
      });
      send({ ticket: lastSeries, picks });
      const curves = [[], [], []];
      const guesses = [[], [], []];
      let i = 0;
      function advance() {
        if (series.ticket !== lastSeries) return;
        const image = distort(raw, series.kind, series.values[i]);
        models.forEach((model, j) => {
          const p = predict(image, model).probabilities;
          curves[j].push(p[picks[j]]);
          guesses[j].push(p.indexOf(Math.max(...p)));
        });
        if (++i < series.values.length) setTimeout(advance, 0);
        else send({ ticket: lastSeries, picks, curves, guesses });
      }
      setTimeout(advance, 150);
    } else if (!series) lastSeries = null;
  };
}

function createCompute(models, receive) {
  const fallback = computation(models, receive);
  let worker, pending;
  try {
    // Inline the exact functions already loaded locally. No network or file fetch.
    const code =
      [
        prepare,
        dense,
        conv,
        pool,
        predict,
        reverseBlock,
        inkGradient,
        occlusion,
        distort,
        computation,
      ].join("\n") +
      "\nlet run; onmessage=({data})=>{if(data.models)run=computation(data.models,m=>postMessage(m));else run(data)};";
    const url = URL.createObjectURL(
      new Blob([code], { type: "text/javascript" }),
    );
    worker = new Worker(url);
    URL.revokeObjectURL(url);
    worker.onmessage = (event) => receive(event.data);
    worker.onerror = () => {
      worker.terminate();
      worker = null;
      if (pending) fallback(pending);
    };
    worker.postMessage({ models });
  } catch {
    worker = null;
  }
  return (message) => {
    pending = message;
    if (worker) worker.postMessage(message);
    else fallback(message);
  };
}
