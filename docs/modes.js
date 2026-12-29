"use strict";
const descriptions = {
  draw: [
    "Draw a digit",
    "Write a number from 0 to 9 and watch three neural networks guess it live.",
  ],
  fool: [
    "Fool the networks",
    "Keep it readable. Earn one point for every model that misses the requested digit. Can you fool all three?",
  ],
  why: [
    "Which pixels matter?",
    "Single-pixel occlusion erases one pixel at a time. Mint helps the winner beat its runner-up. Orange holds it back.",
  ],
  stress: [
    "Break the pattern",
    "Move the slider to change the input after centring. The curves track each model’s original pick, even if the winner changes.",
  ],
  morph: [
    "Between two digits",
    "Draw A, save it, then draw and save B. Slide between their centred pixels. Where do the guesses flip?",
  ],
  teach: [
    "Teach two symbols",
    "Pick two different shapes, like a star and a wave. Draw ten of each. Only this tab remembers your examples.",
  ],
};
let mode = "draw",
  revision = 0,
  A,
  B,
  scored = false;
const textAt = (id, s) => (byId(id).textContent = s);
const pct = (p) => (p * 100).toFixed(1) + "%";
const winner = (p) => p.indexOf(Math.max(...p));
const prob = (x, j) => predict(x, models[j]).probabilities;
function switchMode(next) {
  if (mode === next) return;
  const old = mode;
  mode = next;
  document.body.dataset.view = mode;
  revision++;
  clearTimeout(timer);
  for (const button of document.querySelectorAll("nav button"))
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  for (const id of ["fool", "why", "stress", "morph", "teach"])
    byId(id).hidden = mode !== id;
  byId("plot").hidden = mode !== "stress";
  document.querySelector(".scores").hidden = mode === "teach";
  document.querySelector(".layer").hidden = mode === "teach";
  byId("sample").hidden = ["teach", "fool", "morph"].includes(mode);
  textAt("title", descriptions[mode][0]);
  textAt("intro", descriptions[mode][1]);
  if (mode === "fool") round();
  else if (mode === "morph") restart();
  else if (mode === "teach" || old === "teach") reset();
  else if (!readPad().some(Boolean)) sample();
  schedule();
}
for (const button of document.querySelectorAll("nav button"))
  button.onclick = () => switchMode(button.dataset.mode);

let target = 2,
  score = 0,
  persistent = true;
const key = "digit-lab-score";
try {
  score = Number(localStorage.getItem(key)) || 0;
  localStorage.setItem(key, String(score));
} catch {
  persistent = false;
}
function showScore() {
  textAt("score", score + " pts · " + (persistent ? "on device" : "this tab"));
}
function round() {
  scored = false;
  reset();
  textAt("target", "Draw a " + target);
  textAt("verdict", "");
  textAt("submit", "Check my drawing");
  showScore();
}
function editing() {
  revision++;
  if (mode === "fool") {
    byId("readable").checked = false;
    byId("readable").disabled = scored;
    byId("submit").disabled = !scored;
  }
  if (mode === "morph" && B) {
    A = B = null;
  }
}
byId("readable").onchange = () =>
  (byId("submit").disabled = !byId("readable").checked);
byId("submit").onclick = () => {
  if (scored) {
    target = (target + 7) % 10;
    round();
    return;
  }
  const x = readPad();
  if (!x.some(Boolean) || !byId("readable").checked || replace) {
    textAt("verdict", "Draw the target first.");
    return;
  }
  const hits = models.filter((_, j) => winner(prob(x, j)) !== target).length;
  scored = true;
  byId("readable").disabled = true;
  score += hits;
  try {
    localStorage.setItem(key, String(score));
  } catch {
    persistent = false;
  }
  showScore();
  textAt("verdict", hits + " of 3 fooled · +" + hits + " points");
  textAt("submit", "Next digit →");
};
function restart() {
  A = B = null;
  reset();
}
byId("restart").onclick = restart;
byId("saveA").onclick = () => {
  A = readPad();
  B = null;
  reset();
};
byId("saveB").onclick = () => {
  B = readPad();
  const slider = byId("mix");
  slider.value = 50;
  slider.disabled = false;
  slider.focus({ preventScroll: true });
  replace = true;
  schedule();
};
byId("mix").oninput = schedule;
function morph(x, blank) {
  byId("saveA").disabled = blank || !!A;
  byId("saveB").disabled = blank || !A || !!B;
  byId("mix").disabled = !B;
  const t = byId("mix").value / 100;
  textAt("ratio", B ? Math.round(100 * t) + "%" : "");
  textAt(
    "guide",
    B
      ? "Draw again to start a new pair."
      : A
        ? "A saved. Draw your second digit."
        : "Draw your first digit.",
  );
  const steps = byId("steps");
  steps.replaceChildren();
  if (!B) {
    if (A) {
      const el = tile();
      paint(el, A);
      steps.append(el);
    }
    return x;
  }
  for (const f of [0, t / 2, t, (1 + t) / 2, 1]) {
    const el = tile();
    paint(el, blend(A, B, f));
    steps.append(el);
  }
  return blend(A, B, t);
}

// Yield between frames so drawing can interrupt a long explanation.
const heat = names.map((name, j) => {
  const el = tile(),
    cell = document.createElement("div"),
    caption = document.createElement("span");
  caption.id = "match" + j;
  el.setAttribute("role", "img");
  cell.append(el, caption);
  byId("heat").append(cell);
  return el;
});
function explain(x, blank) {
  const ticket = ++revision;
  heat.forEach((el, j) => {
    paint(el, x, [95, 101, 119]);
    textAt("match" + j, "");
    el.title = "";
    el.setAttribute("aria-label", names[j]);
  });
  textAt(
    "progress",
    blank ? "Draw a digit to explain." : "Measuring each pixel…",
  );
  if (blank) return;
  const tasks = models.map((_, j) => occlusion(x, (image) => prob(image, j)));
  const values = models.map(() => new Float64Array(784));
  const labels = [];
  function work() {
    if (ticket !== revision) return;
    const start = performance.now();
    let done = false;
    while (!done && performance.now() - start < 10) {
      for (let j = 0; j < tasks.length; j++) {
        const step = tasks[j].next();
        if (step.done) {
          done = true;
          break;
        }
        const { i, delta, first, second } = step.value;
        labels[j] = first + " vs " + second;
        values[j][i] = delta;
      }
    }
    values.forEach((v, j) => {
      const context = heat[j].getContext("2d");
      const data = context.createImageData(28, 28);
      const max = Math.max(...v.map(Math.abs)) || 1;
      v.forEach((d, i) =>
        data.data.set(
          [
            ...(d < 0 ? [255, 155, 68] : [93, 255, 202]),
            d ? 255 * Math.sqrt(Math.abs(d) / max) : 45 * x[i],
          ],
          4 * i,
        ),
      );
      context.putImageData(data, 0, 0);
    });
    if (done) {
      textAt("progress", "Change in log odds · Each map has its own scale");
      values.forEach((v, j) => {
        const best = v.indexOf(Math.max(...v));
        const worst = v.indexOf(Math.min(...v));
        const location = (i) =>
          "column " + ((i % 28) + 1) + ", row " + (Math.floor(i / 28) + 1);
        const detail =
          names[j] +
          ", " +
          labels[j] +
          ". Strongest support at " +
          location(best) +
          ". Strongest opposition at " +
          location(worst) +
          ".";
        heat[j].setAttribute("aria-label", detail);
        heat[j].title = detail;
        textAt("match" + j, labels[j]);
      });
    } else requestAnimationFrame(work);
  }
  setTimeout(work, 110);
}

const ranges = {
  rotate: [-60, 6, "°"],
  shift: [-10, 1, " px"],
  thicken: [0, 0.15, " px"],
};
function setting(i) {
  const [start, step, unit] = ranges[byId("kind").value];
  const value = Number((start + step * i).toFixed(2));
  return { value, label: value + unit };
}
byId("kind").onchange = () => {
  byId("level").value = byId("kind").value === "thicken" ? 0 : 10;
  revision++;
  schedule();
};
byId("level").oninput = schedule;
function graph(el, series, position, domain = 1) {
  const c = el.getContext("2d"),
    w = el.width,
    h = el.height;
  c.clearRect(0, 0, w, h);
  const line = (points, color, width = 2) => {
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.strokeStyle = color;
    c.lineWidth = width;
    c.stroke();
  };
  for (let i = 0; i <= 4; i++)
    line(
      [
        [0, (h * i) / 4],
        [w, (h * i) / 4],
      ],
      "#414653",
    );
  series.forEach((points, j) => {
    line(
      points.map((y, i) => [(i * w) / 20, 5 + (h - 10) * (1 - y / domain)]),
      ["#65e5bd", "#b6a0ff", "#ffb568"][j],
      5,
    );
  });
  const x = (w * position) / 20;
  line(
    [
      [x, 0],
      [x, h],
    ],
    "#ffffff",
    3,
  );
}
let lastPlot = -1,
  curves,
  picks;
function stress(x, blank) {
  const kind = byId("kind").value,
    n = Number(byId("level").value);
  textAt("amount", setting(n).label);
  byId("level").setAttribute("aria-valuetext", setting(n).label);
  const output = distort(x, kind, setting(n).value);
  paint(byId("preview"), output);
  const plot = () => graph(byId("curve"), curves, Number(byId("level").value));
  if (lastPlot !== revision) {
    lastPlot = revision;
    const ticket = revision;
    byId("curve").dataset.ready = "no";
    curves = [[], [], []];
    picks = models.map((_, j) => winner(prob(x, j)));
    byId("axis").innerHTML = [0, 10, 20]
      .map((i) => "<span>" + setting(i).label + "</span>")
      .join("");
    let i = 0;
    function advance() {
      if (ticket !== revision) return;
      const image = distort(x, kind, setting(i).value);
      curves.forEach((series, j) => series.push(prob(image, j)[picks[j]]));
      plot();
      if (++i <= 20) requestAnimationFrame(advance);
      else {
        byId("curve").dataset.ready = "yes";
        byId("curve").setAttribute(
          "aria-label",
          curves
            .map(
              (v, j) =>
                names[j] +
                " confidence ranges from " +
                pct(Math.min(...v)) +
                " to " +
                pct(Math.max(...v)),
            )
            .join(". "),
        );
      }
    }
    if (!blank) setTimeout(advance, 100);
    else byId("curve").setAttribute("aria-label", "No drawing");
  }
  plot();
  byId("legend").innerHTML = blank
    ? "Draw a digit first."
    : picks
        .map(
          (k, j) =>
            "<span>" +
            names[j] +
            " · " +
            k +
            " → " +
            pct(prob(output, j)[k]) +
            "</span>",
        )
        .join("");
  return output;
}
function experiment(x, blank) {
  switch (mode) {
    case "morph":
      return morph(x, blank);
    case "stress":
      return stress(x, blank);
    case "why":
      explain(x, blank);
      break;
    case "teach":
      trainingView(x, blank);
      break;
  }
  return x;
}

let samples = [],
  tiny,
  epoch = 0,
  interval;
function collection() {
  const box = byId("collection");
  box.replaceChildren();
  for (const [y, name] of ["A", "B"].entries()) {
    const row = document.createElement("div");
    row.textContent = name;
    const group = samples.filter((s) => s.y === y);
    for (let i = 0; i < 10; i++) {
      const el = tile();
      if (group[i]) paint(el, group[i].image);
      row.append(el);
    }
    box.append(row);
  }
}
function trainingView(x, blank) {
  const n = samples.length;
  const label = n < 10 ? "A" : "B";
  byId("add").disabled = blank || n === 20;
  byId("add").hidden = n === 20;
  byId("train").hidden = n < 20 || !!interval;
  textAt("add", "Save symbol " + label);
  textAt(
    "lesson",
    n < 20
      ? "Draw " + label + " · " + (n % 10) + " of 10 saved"
      : interval
        ? "Learning from 20 examples…"
        : "Draw a fresh symbol to test your network.",
  );
  byId("loss").hidden = !tiny;
  if (!tiny || blank) textAt("answer", "");
  else {
    const p = tiny.forward(features(x)).p;
    textAt("answer", "A  " + pct(1 - p) + "    ·    B  " + pct(p));
  }
}
function train() {
  clearInterval(interval);
  tiny = new Tiny();
  epoch = 0;
  const losses = [];
  interval = setInterval(() => {
    // Alternate symbols to avoid a long run of one label at the end of each epoch.
    const pairs = Array.from({ length: 10 }, (_, i) => [
      samples[i],
      samples[i + 10],
    ]).flat();
    const { loss, correct } = tiny.epoch(pairs);
    losses.push(loss);
    graph(byId("loss"), [losses], epoch, Math.max(0.8, ...losses));
    textAt(
      "metrics",
      "Epoch " +
        ++epoch +
        " / 21 · Loss " +
        loss.toFixed(3) +
        " · " +
        correct +
        "/20 training hits",
    );
    if (epoch === 21) {
      clearInterval(interval);
      interval = null;
    }
    if (mode === "teach") schedule();
  }, 120);
  schedule();
}
byId("add").onclick = () => {
  const image = readPad();
  if (!image.some(Boolean) || samples.length >= 20) return;
  samples.push({ x: features(image), image, y: Number(samples.length >= 10) });
  collection();
  reset();
  if (samples.length === 20) train();
};
byId("train").onclick = train;
byId("forget").onclick = () => {
  clearInterval(interval);
  interval = null;
  tiny = null;
  samples = [];
  collection();
  textAt("metrics", "");
  reset();
};
collection();
sample();
