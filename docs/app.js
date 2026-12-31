"use strict";
const byId = (id) => document.getElementById(id);
const canvas = byId("ink"),
  ctx = canvas.getContext("2d", { willReadFrequently: true });
const models = globalThis.weights.map(decode);
const names = ["Shallow MLP", "Deep MLP", "CNN"];
const cards = names.map((name) => {
  const card = document.createElement("article");
  card.innerHTML = `<div class="name">${name}</div><strong></strong><div class="conf"></div>
    <div class="chart">${Array.from(
      { length: 10 },
      (_, i) => `<div class="bar">${i}<b><i></i></b><span></span></div>`,
    ).join("")}</div>`;
  byId("models").append(card);
  return card;
});

function paint(tile, values, colour = [255, 255, 255]) {
  const context = tile.getContext("2d");
  const data = context.createImageData(28, 28);
  const pixels = data.data;
  for (let i = 0; i < values.length; i++) {
    pixels[4 * i] = colour[0];
    pixels[4 * i + 1] = colour[1];
    pixels[4 * i + 2] = colour[2];
    pixels[4 * i + 3] = values[i] * 255;
  }
  context.putImageData(data, 0, 0);
}
function tile() {
  const el = document.createElement("canvas");
  el.width = el.height = 28;
  return el;
}
const maps = Array.from({ length: 33 }, (_, i) => {
  const frame = document.createElement("figure"),
    label = document.createElement("figcaption");
  const el = tile();
  label.textContent = i ? "Filter " + i : "Input";
  frame.append(el, label);
  frame.hidden = i > 8;
  byId("maps").append(frame);
  return el;
});
byId("more").onclick = (event) => {
  const expand = maps[9].parentElement.hidden;
  for (const el of maps.slice(9)) el.parentElement.hidden = !expand;
  event.currentTarget.setAttribute("aria-expanded", expand);
  event.currentTarget.textContent = expand ? "Show fewer" : "Show all 32";
  schedule();
};

let original,
  frame,
  timer,
  replace = true;
let job = 0,
  active,
  detailsTimer;
const compute = createCompute(models, (data) => {
  if (data.ticket !== undefined) {
    if (mode === "stress" && data.ticket === revision) {
      showSweep(data);
      describeStress(active?.outputs);
    }
    return;
  }
  if (data.id !== job) return;
  if (data.outputs) {
    active = data;
    display(data.input, data.outputs);
  } else if (mode === "why")
    showHeat(
      active.input,
      data.exact || data.estimates,
      active.outputs,
      !!data.exact,
    );
});
function schedule() {
  job++;
  if (!frame) frame = requestAnimationFrame(render);
}
const alpha = new Float32Array(280 * 280);
function readPad() {
  let input = original;
  if (!input) {
    const rgba = ctx.getImageData(0, 0, 280, 280).data;
    for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[4 * i + 3] / 255;
    input = prepare(alpha, 280);
  }
  return input;
}
function render() {
  frame = null;
  if (mode === "teach" || mode === "morph") {
    const raw = readPad();
    const blank = !raw.some(Boolean);
    byId("hint").hidden = !blank;
    if (mode === "teach") {
      trainingView(raw, blank);
      return;
    }
    compute({ id: job, input: morph(raw, blank) });
    return;
  }
  compute({
    id: job,
    input: original,
    rgba: original ? null : ctx.getImageData(0, 0, 280, 280).data,
    mapping: mode === "map",
    explain: mode === "why",
    series: mode === "stress" ? sweep() : null,
  });
}
function display(input, outputs) {
  const blank = !outputs.length;
  byId("hint").hidden = !blank;
  if (mode === "map") digitMap.draw(outputs[2]?.embedding, outputs);
  if (blank && mode === "why") showHeat(input);
  if (mode === "stress") {
    stress(input, blank);
    describeStress(outputs);
  }
  const summary = cards.map((card, j) => {
    const result = outputs[j];
    const p = result?.probabilities || new Float32Array(10);
    const best = blank ? -1 : p.indexOf(Math.max(...p));
    const confidence = blank ? "—" : (100 * p[best]).toFixed(1) + "%";
    card.querySelector("strong").textContent = blank ? "–" : best;
    card.querySelector(".conf").textContent = confidence;
    return names[j] + " guesses " + best + " at " + confidence;
  });
  byId("models").setAttribute("aria-busy", "false");
  clearTimeout(detailsTimer);
  const ticket = job;
  function details() {
    if (job !== ticket) return;
    paint(maps[0], input);
    cards.forEach((card, j) => {
      const result = outputs[j],
        p = result?.probabilities || new Float32Array(10);
      const best = blank ? -1 : winner(p);
      card.querySelectorAll(".bar").forEach((row, i) => {
        row.classList.toggle("win", i === best);
        row.querySelector("i").style.width = p[i] * 100 + "%";
        row.lastChild.textContent = blank ? "—" : Math.round(p[i] * 100) + "%";
        row.title = "Digit " + i + " · " + (100 * p[i]).toFixed(3) + "%";
      });
      if (j === 2) {
        for (let k = 0; k < 32; k++) {
          if (maps[k + 1].parentElement.hidden) continue;
          const values = input.map((_, i) => result?.maps[i * 32 + k] || 0);
          const max = Math.max(...values) || 1;
          paint(
            maps[k + 1],
            values.map((v) => v / max),
            [105, 244, 200],
          );
        }
      }
    });
  }
  // Keep the main answers responsive during a stream of pointer moves.
  if (blank) details();
  else detailsTimer = setTimeout(details, 110);
  clearTimeout(timer);
  timer = setTimeout(
    () =>
      (byId("announce").textContent = blank
        ? "Pad cleared"
        : summary.join(". ")),
    250,
  );
}

ctx.strokeStyle = "white";
ctx.lineWidth = 27;
ctx.lineCap = ctx.lineJoin = "round";
let point = [140, 140],
  pointer,
  down = false;
const cursor = byId("cursor");
function reset() {
  editing();
  ctx.clearRect(0, 0, 280, 280);
  replace = down = false;
  original = pointer = null;
  cursor.classList.remove("down");
  schedule();
}
byId("clear").onclick = reset;
function stroke(next) {
  if (mode !== "teach") byId("models").setAttribute("aria-busy", "true");
  editing();
  ctx.beginPath();
  ctx.moveTo(...point);
  ctx.lineTo(...next);
  if (next === point) ctx.lineTo(point[0] + 0.01, point[1]);
  ctx.stroke();
  point = next;
  schedule();
}
function locationOnPad(event) {
  const box = canvas.getBoundingClientRect();
  return [
    ((event.clientX - box.left) * 280) / box.width,
    ((event.clientY - box.top) * 280) / box.height,
  ];
}
canvas.onpointerdown = (e) => {
  if (!e.isPrimary || e.button !== 0) return;
  if (replace) reset();
  cursor.hidden = true;
  canvas.setPointerCapture(e.pointerId);
  pointer = e.pointerId;
  point = locationOnPad(e);
  stroke(point);
};
canvas.onpointermove = (e) => {
  if (pointer === e.pointerId) stroke(locationOnPad(e));
};
canvas.onpointerup =
  canvas.onpointercancel =
  canvas.onlostpointercapture =
    (e) => {
      if (pointer === e.pointerId) {
        if (e.type === "pointerup") {
          // Touch release usually repeats the last move. Do not ink it twice.
          const end = locationOnPad(e);
          if (end[0] !== point[0] || end[1] !== point[1]) stroke(end);
        }
        pointer = null;
        if (frame) {
          cancelAnimationFrame(frame);
          render();
        }
      }
    };
function showCursor() {
  cursor.hidden = false;
  cursor.classList.toggle("down", down);
  cursor.style.left = point[0] / 2.8 + "%";
  cursor.style.top = point[1] / 2.8 + "%";
}
canvas.onfocus = () => {
  if (pointer != null) return;
  point = [140, 140];
  showCursor();
};
canvas.onblur = () => {
  cursor.hidden = true;
  down = false;
};
canvas.onkeydown = (e) => {
  const step = {
    ArrowUp: [0, -10],
    ArrowDown: [0, 10],
    ArrowLeft: [-10, 0],
    ArrowRight: [10, 0],
  }[e.key];
  if (step) {
    const next = point.map((v, i) => Math.max(0, Math.min(280, v + step[i])));
    if (down) stroke(next);
    else point = next;
  } else if (e.key === " ") {
    if (replace) reset();
    if (!e.repeat) down = !down;
    if (down) stroke(point);
  } else if (e.key === "Delete" || e.key === "Backspace") reset();
  else return;
  e.preventDefault();
  showCursor();
};

const paths = [
  "M161 43 C112 22 53 77 107 116 S230 202 154 231 S45 189 117 139 S221 60 161 43",
  "M66 62 Q133 39 211 51 L118 234",
  "M79 95 Q127 14 180 56 C250 122 43 195 74 226 Q131 201 213 219",
];
let example = 0;
function sample() {
  reset();
  ctx.stroke(new Path2D(paths[example++ % paths.length]));
  replace = true;
}
byId("sample").onclick = sample;
for (const item of globalThis.examples) {
  const button = document.createElement("button"),
    icon = tile();
  const pixels = Float32Array.from(
    atob(item.pixels),
    (c) => c.charCodeAt(0) / 255,
  );
  paint(icon, pixels);
  button.innerHTML = `<small>Test #${item.index}</small><span class="truth">Correct ${item.label}</span><span class="miss">All guessed ${item.guesses[0]}</span><small>${item.note}</small>`;
  button.prepend(icon);
  button.onclick = () => {
    switchMode("why");
    reset();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(icon, 0, 0, 280, 280);
    original = pixels;
    replace = true;
    canvas.focus({ preventScroll: true });
    cursor.hidden = true;
    document.querySelector(".bench").scrollIntoView({ block: "start" });
  };
  byId("examples").append(button);
}
byId("theme").onclick = (e) => {
  const light = document.documentElement.classList.toggle("light");
  e.currentTarget.textContent = light ? "☾" : "☼";
  e.currentTarget.setAttribute(
    "aria-label",
    light ? "Switch to dark mode" : "Switch to light mode",
  );
};
