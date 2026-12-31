"use strict";
const descriptions = {
  map: [
    "The map",
    "Draw a digit to see where the CNN places it. Tap a dot to compare all three guesses.",
  ],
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
    "Watch the strokes that favour the winner or its runner-up. Pause to check the estimate by erasing one pixel at a time.",
  ],
  stress: [
    "Break the pattern",
    "Blur or rotate the digit until a guess changes. The curves track confidence in each model’s original answer.",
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
  for (const id of ["fool", "why", "stress", "morph", "teach", "map"])
    byId(id).hidden = mode !== id;
  byId("nearby").hidden = mode !== "map";
  if (mode === "map") digitMap.open();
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
function readScore() {
  try {
    score = Number(localStorage.getItem(key)) || 0;
  } catch {
    persistent = false;
  }
}
readScore();
window.addEventListener("storage", (event) => {
  if (persistent && (event.key === key || event.key === null)) {
    readScore();
    showScore();
  }
});
async function addScore(hits) {
  function update() {
    if (persistent) readScore();
    score += hits;
    if (persistent) {
      try {
        localStorage.setItem(key, String(score));
      } catch {
        persistent = false;
      }
    }
    showScore();
  }
  // Also serialize simultaneous submissions where Web Locks are available.
  if (persistent && "locks" in navigator) {
    try {
      await navigator.locks.request(key, update);
      return;
    } catch {
      // Some local file origins deny locks even when storage works.
    }
  }
  update();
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
  addScore(hits);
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

// Each column compares its own two most likely digits.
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
function showHeat(image, values, outputs, exact) {
  textAt(
    "progress",
    !values
      ? "Draw a digit to explain."
      : exact
        ? "Pixel removal · Change in log odds"
        : "Live gradient estimate · Checking each pixel…",
  );
  heat.forEach((el, j) => {
    if (!values) {
      paint(el, image);
      textAt("match" + j, "");
      el.title = "";
      el.setAttribute("aria-label", names[j]);
      return;
    }
    const p = outputs[j].probabilities;
    const [first, second] = [...p.keys()].sort((a, b) => p[b] - p[a]);
    const label = first + " vs " + second;
    textAt("match" + j, label);
    const v = values[j],
      context = el.getContext("2d"),
      data = context.createImageData(28, 28);
    const max = Math.max(...v.map(Math.abs)) || 1;
    for (let i = 0; i < v.length; i++) {
      const d = v[i],
        pixels = data.data;
      pixels[4 * i] = d < 0 ? 255 : 93;
      pixels[4 * i + 1] = d < 0 ? 155 : 255;
      pixels[4 * i + 2] = d < 0 ? 68 : 202;
      pixels[4 * i + 3] = d
        ? 255 * Math.sqrt(Math.abs(d) / max)
        : 45 * image[i];
    }
    context.putImageData(data, 0, 0);
    function location(d) {
      if (!d) return "none";
      const i = v.indexOf(d);
      return "column " + ((i % 28) + 1) + ", row " + (Math.floor(i / 28) + 1);
    }
    el.title =
      names[j] +
      ", " +
      label +
      ". Strongest support: " +
      location(Math.max(...v)) +
      ". Strongest opposition: " +
      location(Math.min(...v)) +
      ".";
    el.setAttribute("aria-label", el.title);
  });
}

const ranges = {
  blur: [0, 0.25, " px"],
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
  byId("level").value = ranges[byId("kind").value][0] === 0 ? 0 : 10;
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
function plot() {
  graph(byId("curve"), curves, Number(byId("level").value));
}
function stress(input, blank) {
  paint(byId("preview"), input);
  if (blank) {
    byId("curve").setAttribute("aria-label", "No drawing");
    textAt("crossing", "Draw a digit first.");
  }
  plot();
}
function sweep() {
  const n = Number(byId("level").value);
  textAt("amount", setting(n).label);
  byId("level").setAttribute("aria-valuetext", setting(n).label);
  // Invalidate the old plot before dispatch. Slider moves reuse the same
  // sweep even if its first prediction arrives between two slider events.
  if (lastPlot !== revision) {
    lastPlot = revision;
    byId("curve").dataset.ready = "no";
    curves = [[], [], []];
    picks = null;
    byId("curve").setAttribute("aria-label", "Calculating confidence curves");
    byId("axis").innerHTML = [0, 10, 20]
      .map((i) => "<span>" + setting(i).label + "</span>")
      .join("");
    flips.forEach((button, j) => {
      button.disabled = true;
      button.textContent = names[j];
    });
    textAt("crossing", "Checking for changes…");
  }
  return {
    ticket: revision,
    kind: byId("kind").value,
    value: setting(Number(byId("level").value)).value,
    values: Array.from({ length: 21 }, (_, i) => setting(i).value),
  };
}
const flips = names.map((name) => {
  const el = document.createElement("button");
  el.textContent = name;
  byId("flips").append(el);
  return el;
});
function describeStress(outputs) {
  if (!outputs?.length || !picks) {
    textAt("legend", "");
    return;
  }
  byId("legend").innerHTML = outputs
    .map(({ probabilities: p }, j) => {
      const k = picks[j],
        current = winner(p);
      const change = k === current ? "" : " <b>→ " + current + "</b>";
      return (
        "<span>" +
        names[j] +
        " · " +
        k +
        change +
        "<br>" +
        pct(p[k]) +
        " for " +
        k +
        "</span>"
      );
    })
    .join("");
}
function showSweep(data) {
  picks = data.picks;
  if (!data.curves) return;
  curves = data.curves;
  const guesses = data.guesses;
  plot();
  const curve = byId("curve");
  curve.dataset.ready = "yes";
  curve.setAttribute(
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
  const order = Array.from({ length: 21 }, (_, i) => i).sort(
    (a, b) => Math.abs(setting(a).value) - Math.abs(setting(b).value),
  );
  textAt("crossing", "Jump to the nearest sampled change");
  flips.forEach((button, j) => {
    const i = order.find((i) => guesses[j][i] !== picks[j]);
    button.disabled = i === undefined;
    const change = button.disabled
      ? "No change"
      : setting(i).label + " → " + guesses[j][i];
    button.textContent = names[j] + "\n" + change;
    button.onclick = () => {
      byId("level").value = i;
      schedule();
    };
  });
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
