"use strict";

const digitMap = (() => {
  const view = byId("mapView"),
    cloud = byId("cloud");
  const palette = [
    "#54ecc5",
    "#ab98ff",
    "#ffb464",
    "#71b8ff",
    "#fc8dbc",
    "#f4df71",
    "#60d7ed",
    "#ff816e",
    "#c4ee80",
    "#d597ff",
  ];
  const atlas = new Image();
  const pointers = new Map(),
    tags = [];
  let model,
    live,
    selected = -1,
    zoom = 1,
    left = 0,
    top = 0,
    frame,
    drag = false;
  let lastTap,
    matches = [];
  const point = (i) => [model.xy[2 * i] / 65535, model.xy[2 * i + 1] / 65535];

  // Rasterize once. Gestures only move one cached layer and a few markers.
  function rasterize() {
    const ctx = cloud.getContext("2d"),
      size = cloud.width;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "bold 11px system-ui";
    const centres = palette.map(() => [0, 0, 0]);
    model.labels.forEach((digit, i) => {
      const [u, v] = point(i),
        x = u * size,
        y = v * size;
      const sums = centres[digit];
      sums[0] += u;
      sums[1] += v;
      sums[2]++;
      ctx.fillStyle = palette[digit];
      ctx.beginPath();
      ctx.arc(x, y, 7.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = "#0b101b";
      ctx.fillText(digit, x, y);
    });
    centres.forEach(([x, y, count], digit) => {
      const el = document.createElement("b");
      el.textContent = digit;
      el.style.color = palette[digit];
      byId("labels").append(el);
      tags.push([el, [x / count, y / count]]);
    });
  }

  let size = 0;
  new ResizeObserver(([entry]) => {
    size = entry.contentRect.width;
    if (size && model) redraw();
  }).observe(view);
  function place(el, coords) {
    if (el.hidden === Boolean(coords)) el.hidden = !coords;
    if (!coords) return;
    const x = left + coords[0] * zoom,
      y = top + coords[1] * zoom;
    el.style.transform = `translate3d(${x * size}px,${y * size}px,0) translate(-50%,-50%)`;
  }
  function paintView() {
    frame = null;
    cloud.style.transform =
      "translate3d(" +
      left * 100 +
      "%," +
      top * 100 +
      "%,0) scale(" +
      zoom +
      ")";
    if (byId("labels").hidden !== zoom > 2) byId("labels").hidden = zoom > 2;
    if (zoom <= 2) for (const [el, coords] of tags) place(el, coords);
    place(byId("pin"), live);
    place(byId("selected"), selected >= 0 ? point(selected) : null);
    const label = zoom.toFixed(1) + "×";
    if (byId("zoom").textContent !== label) textAt("zoom", label);
  }
  function redraw() {
    if (!frame) frame = requestAnimationFrame(paintView);
  }
  function move(x, y, z) {
    zoom = Math.min(18, Math.max(1, z));
    lastTap = null;
    // A novel drawing can project beyond the landmarks. Extend the pan
    // bounds instead of clipping the prediction to the edge of the map.
    function bound(offset, v) {
      const low = v > 0.97 ? Math.min(1 - zoom, 0.5 - v * zoom) : 1 - zoom;
      const high = v < 0.03 ? Math.max(0, 0.5 - v * zoom) : 0;
      return Math.min(high, Math.max(low, offset));
    }
    left = bound(x, live?.[0]);
    top = bound(y, live?.[1]);
    redraw();
  }
  function focusPoint(coords, z) {
    move(0.5 - z * coords[0], 0.5 - z * coords[1], z);
  }
  function scale(factor, from = [0.5, 0.5], to = from) {
    const z = Math.min(18, Math.max(1, zoom * factor));
    move(
      to[0] - ((from[0] - left) * z) / zoom,
      to[1] - ((from[1] - top) * z) / zoom,
      z,
    );
  }
  let bounds;
  function local(e) {
    if (!pointers.size || !bounds) {
      const box = view.getBoundingClientRect();
      bounds = [
        box.left + view.clientLeft,
        box.top + view.clientTop,
        box.width - 2 * view.clientLeft,
      ];
    }
    return [
      (e.clientX - bounds[0]) / bounds[2],
      (e.clientY - bounds[1]) / bounds[2],
    ];
  }
  function preview(el, i) {
    if (!atlas.naturalWidth) return;
    el.getContext("2d").drawImage(
      atlas,
      (i % 60) * 28,
      Math.floor(i / 60) * 28,
      28,
      28,
      0,
      0,
      28,
      28,
    );
  }
  function inspect(i, centre = true) {
    selected = i;
    byId("picked").hidden = false;
    preview(byId("picked"), i);
    const answers = names.map((name, j) => {
      const packed = model.guesses[3 * i + j];
      return (
        "<span>" +
        name +
        " <b>" +
        Math.floor(packed / 1001) +
        "</b> " +
        ((packed % 1001) / 10).toFixed(1) +
        "%</span>"
      );
    });
    byId("answers").innerHTML =
      "<b>Test #" +
      model.ids[i] +
      " · Label " +
      model.labels[i] +
      "</b><div>" +
      answers.join("") +
      "</div>";
    if (centre) focusPoint(point(i), Math.max(3, zoom));
    redraw();
  }
  function pick([u, v], limit = 18) {
    const hits = [],
      size = view.clientWidth;
    limit = Math.max(limit, (7.5 * size * zoom) / cloud.width);
    for (let i = 0; i < model.ids.length; i++) {
      const dx = left + (zoom * model.xy[i * 2]) / 65535 - u,
        dy = top + (zoom * model.xy[i * 2 + 1]) / 65535 - v;
      const d = (dx * dx + dy * dy) * size * size;
      if (d <= limit * limit) hits.push([d, i]);
    }
    if (!hits.length) return;
    hits.sort((a, b) => a[0] - b[0]);
    const repeated =
      lastTap && Math.hypot(lastTap[0] - u, lastTap[1] - v) * size < 4;
    const rank = repeated
      ? (hits.findIndex((h) => h[1] === selected) + 1) % hits.length
      : 0;
    lastTap = [u, v];
    inspect(hits[rank][1], false);
  }

  function gesture() {
    const [a, b] = pointers.values();
    if (!b) return [a, 0];
    return [
      [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
      Math.hypot(a[0] - b[0], a[1] - b[1]),
    ];
  }
  view.onpointerdown = (e) => {
    if (e.button !== 0 || pointers.size >= 2) return;
    view.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, local(e));
    drag = pointers.size === 2;
  };
  view.onpointermove = (e) => {
    const old = pointers.get(e.pointerId);
    if (!old) return;
    const next = local(e);
    if (!drag && Math.hypot(next[0] - old[0], next[1] - old[1]) * bounds[2] < 4)
      return;
    drag = true;
    lastTap = null;
    const [from, r] = gesture();
    pointers.set(e.pointerId, next);
    const [to, s] = gesture();
    scale(r ? s / r : 1, from, to);
  };
  view.onpointerup =
    view.onpointercancel =
    view.onlostpointercapture =
      (e) => {
        if (!pointers.delete(e.pointerId)) return;
        if (!drag && e.type === "pointerup") pick(local(e));
      };
  view.onwheel = (e) => {
    e.preventDefault();
    scale(Math.exp(-e.deltaY * 0.002), local(e));
  };
  byId("plus").onclick = () => scale(1.6);
  byId("minus").onclick = () => scale(1 / 1.6);
  byId("fit").onclick = () => move(0, 0, 1);
  byId("locate").onclick = () => {
    if (live) focusPoint(live, Math.max(zoom, 2.5));
  };
  const browse = (step) =>
    inspect(
      (model.ids.length +
        (selected < 0 ? (step === 1 ? -1 : 0) : selected) +
        step) %
        model.ids.length,
    );
  byId("next").onclick = () => browse(1);
  byId("prev").onclick = () => browse(-1);
  view.onkeydown = (e) => {
    const actions = {
      ArrowLeft: () => move(left + 0.1, top, zoom),
      ArrowRight: () => move(left - 0.1, top, zoom),
      ArrowUp: () => move(left, top + 0.1, zoom),
      ArrowDown: () => move(left, top - 0.1, zoom),
      Home: () => move(0, 0, 1),
      Enter: () => pick([0.5, 0.5], Infinity),
      "+": () => scale(1.6),
      "=": () => scale(1.6),
      "-": () => scale(1 / 1.6),
      n: () => browse(1),
      p: () => browse(-1),
    };
    if (!Object.hasOwn(actions, e.key)) return;
    e.preventDefault();
    actions[e.key]();
  };

  function open() {
    if (!model) {
      model = mapModel(globalThis.digitPoints);
      atlas.onload = () => {
        matches.forEach(({ icon, index }) => {
          if (index >= 0) preview(icon, index);
        });
        if (selected >= 0) preview(byId("picked"), selected);
      };
      atlas.src = "data:image/png;base64," + globalThis.digitPoints.png;
      rasterize();
      for (let j = 0; j < 5; j++) {
        const button = document.createElement("button"),
          icon = tile(),
          label = document.createElement("span");
        button.append(icon, label);
        button.onclick = () => inspect(matches[j].index);
        byId("matches").append(button);
        matches.push({ button, icon, label, index: -1 });
      }
      const [within, holdout] = globalThis.digitPoints.hits;
      byId("overlap").innerHTML =
        "<b>" +
        pct(within / 15000) +
        "</b> of the five nearest neighbours are still in the top five on the map." +
        " For 500 unseen test digits, that falls to <b>" +
        pct(holdout / 2500) +
        "</b>. Trust the five examples over nearby dots.";
    }
    move(0, 0, 1);
  }

  function draw(hidden, outputs) {
    let indices = [];
    if (hidden) {
      const code = model.quantize(hidden);
      live = model.project(code).map((v) => v / 65535);
      indices = model.closest(code);
      // New ink should never disappear behind an old pan or zoom.
      if (
        !live.every(
          (v, j) =>
            v * zoom + (j ? top : left) > 0.03 &&
            v * zoom + (j ? top : left) < 0.97,
        )
      )
        focusPoint(live, zoom);
    } else live = null;
    byId("locate").disabled = !live;
    matches.forEach((entry, j) => {
      const i = indices[j];
      entry.button.hidden = i === undefined;
      if (i === undefined || entry.index === i) return;
      entry.index = i;
      entry.label.textContent = model.labels[i];
      entry.button.title = "Test #" + model.ids[i];
      entry.button.setAttribute(
        "aria-label",
        "Neighbour " +
          (j + 1) +
          ", label " +
          model.labels[i] +
          ", test " +
          model.ids[i],
      );
      preview(entry.icon, i);
    });
    textAt(
      "reading",
      live
        ? "CNN guesses " +
            winner(outputs[2].probabilities) +
            " · " +
            pct(Math.max(...outputs[2].probabilities))
        : "Draw to place your star.",
    );
    redraw();
  }
  return { open, draw };
})();
