// Every point comes from a measurement. Nothing is smoothed, extended or drawn in advance.
import { h, s, swap, table } from "./dom.js";
import { number, percent, points, t } from "./i18n.js";

function ticks(low, high, count) {
  const step = 10 ** Math.floor(Math.log10((high - low) / count || 1));
  const size = [1, 2, 5, 10].map((m) => m * step).find((x) => (high - low) / x <= count) || step;
  const out = [];
  for (let v = Math.ceil(low / size) * size; v <= high + size / 1e6; v += size) out.push(Number(v.toPrecision(12)));
  return out;
}

// --- loss: one line per measured series, with a table as an equal alternative ----------------------------

export function lossChart() {
  const W = 760, H = 270, L = 52, R = 14, T = 12, B = 34;
  const plot = h("div", { class: "chart" }), tip = h("div", { class: "tip", hidden: true });
  const values = h("div", {}), warning = h("p", { class: "note warn", hidden: true }, t("chart.memorised"));
  const node = h("figure", { class: "stack tight" },
    h("figcaption", { class: "row spread" }, h("h3", {}, t("chart.loss")), h("div", { class: "legend-row" },
      h("span", {}, h("i", { class: "key one" }), t("chart.training")), h("span", {}, h("i", { class: "key two" }), t("chart.validation")))),
    plot, warning, h("p", { class: "muted small prose" }, t("chart.lossNote")),
    h("details", {}, h("summary", {}, t("chart.values")), values));
  let train = [], held = [], total = 0, focus = null;

  function draw() {
    const all = [...train, ...held];
    if (!all.length) return swap(plot, h("p", { class: "muted" }, t("chart.waiting")));
    const first = Math.min(...all.map((p) => p.step)), last = Math.max(total, ...all.map((p) => p.step), first + 1);
    const top = Math.max(...all.map((p) => p.value)) * 1.05 || 1;
    const x = (v) => L + ((v - first) / (last - first)) * (W - L - R), y = (v) => H - B - (v / top) * (H - T - B);
    const path = (list) => list.map((p, i) => `${i ? "L" : "M"}${x(p.step).toFixed(1)} ${y(p.value).toFixed(1)}`).join("");
    const label = t("chart.lossLabel", { count: train.length, first: number(train[0]?.value, 3), last: number(train.at(-1)?.value, 3) });
    const cursor = s("g", {});
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label, tabindex: 0 },
      ticks(0, top, 4).map((v) => [s("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, number(v, top < 1 ? 2 : 1))]),
      ticks(first, last, 6).filter(Number.isInteger).map((v) => s("text", { x: x(v), y: H - 10, "text-anchor": "middle" }, number(v))),
      s("path", { class: "line one", d: path(train) }), s("path", { class: "line two", d: path(held) }),
      held.map((p) => s("circle", { class: "dot two", cx: x(p.step), cy: y(p.value), r: 4.5 })), cursor);
    const show = (step) => {
      if (step === null) { tip.hidden = true; cursor.replaceChildren(); return; }
      const near = (list) => list.reduce((best, p) => (best && Math.abs(best.step - step) <= Math.abs(p.step - step) ? best : p), null);
      const one = near(train.length ? train : held), two = held.find((p) => p.step === one.step);
      focus = one.step;
      cursor.replaceChildren(s("line", { class: "cross", x1: x(one.step), x2: x(one.step), y1: T, y2: H - B }), s("circle", { class: "dot one", cx: x(one.step), cy: y(one.value), r: 5 }));
      swap(tip, h("strong", {}, t("chart.step", { step: number(one.step) })), h("div", {}, `${t("chart.training")} ${number(one.value, 4)}`), two ? h("div", {}, `${t("chart.validation")} ${number(two.value, 4)}`) : null);
      tip.hidden = false;
      const left = (x(one.step) / W) * 100;
      tip.style.left = `${left}%`;
      tip.style.top = "0.5rem";
      tip.style.transform = left > 60 ? "translateX(calc(-100% - 12px))" : "translateX(12px)";
    };
    svg.addEventListener("pointermove", (e) => { const box = svg.getBoundingClientRect(); show(first + (((e.clientX - box.left) / box.width) * W - L) / (W - L - R) * (last - first)); });
    svg.addEventListener("pointerleave", () => show(null));
    svg.addEventListener("blur", () => show(null));
    svg.addEventListener("focus", () => show(focus ?? train.at(-1)?.step ?? first));
    svg.addEventListener("keydown", (e) => {
      const at = train.findIndex((p) => p.step === focus), next = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: train.length - 1 }[e.key];
      if (next !== undefined && train[next]) { e.preventDefault(); show(train[next].step); }
    });
    swap(plot, svg, tip);
    tip.hidden = true;
  }
  node.add = (events) => {
    let changed = false;
    for (const e of events) {
      if (e.type === "metric" && e.loss !== undefined) { train.push({ step: e.step, value: e.loss }); changed = true; }
      if (e.type === "eval") { held.push({ step: e.step, value: e.validation_loss }); changed = true; }
    }
    if (changed || !plot.childNodes.length) draw();
    // Said only when both facts are measured: training loss at least halved, validation loss not lower than at its first measure.
    const early = train.slice(0, 5).reduce((a, p) => a + p.value, 0) / 5, late = train.slice(-5).reduce((a, p) => a + p.value, 0) / 5;
    warning.hidden = !(held.length > 2 && train.length > 10 && late < early / 2 && held.at(-1).value >= held[0].value);
    if (changed) {
      const at = new Map(held.map((p) => [p.step, p.value]));
      swap(values, table([t("chart.stepHead"), { value: t("chart.training"), num: true }, { value: t("chart.validation"), num: true }],
        train.map((p) => [number(p.step), { value: number(p.value, 4), num: true }, { value: at.has(p.step) ? number(at.get(p.step), 4) : "–", num: true }]), t("chart.loss")));
    }
  };
  node.expect = (steps) => { if (steps && steps !== total) { total = steps; draw(); } };
  return node;
}

// --- a rate and its 95% interval for each contender ---------------------------------------------------------

export function whiskers(rows, title) {
  const W = 760, L = 230, R = 64, line = 34, T = 26, H = T + rows.length * line + 10;
  const x = (v) => L + v * (W - L - R);
  return h("figure", { class: "stack tight" }, h("figcaption", {}, h("h3", {}, title)), h("div", { class: "chart" },
    s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": rows.map((r) => `${r.name}: ${percent(r.rate)} (${percent(r.low)} – ${percent(r.high)})`).join("; ") },
      [0, 0.25, 0.5, 0.75, 1].map((v) => [s("line", { class: "grid", x1: x(v), x2: x(v), y1: T - 6, y2: H - 6 }), s("text", { x: x(v), y: 12, "text-anchor": "middle" }, percent(v, 0))]),
      rows.map((r, i) => {
        const y = T + i * line + line / 2, kind = r.main ? "one" : "plain";
        return [s("text", { class: r.main ? "strong" : "", x: L - 14, y: y + 4, "text-anchor": "end" }, r.name),
          s("line", { class: `whisker ${kind}`, x1: x(r.low), x2: x(r.high), y1: y, y2: y }),
          s("circle", { class: `dot ${kind}`, cx: x(r.rate), cy: y, r: 6 }, s("title", {}, `${r.count}/${r.of}, ${percent(r.low)} – ${percent(r.high)}`)),
          s("text", { class: r.main ? "strong" : "", x: W - R + 12, y: y + 4 }, percent(r.rate))];
      }))));
}

// --- the difference that decides: zero, the limit fixed in advance, and the interval ------------------------------

export function difference(main, minimum) {
  const W = 760, H = 96, L = 16, R = 16, edge = Math.max(0.2, Math.abs(main.low), Math.abs(main.high), minimum) * 1.15;
  const x = (v) => L + ((v + edge) / (2 * edge)) * (W - L - R), y = 46;
  return h("div", { class: "chart" }, s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": t("chart.differenceLabel", { value: points(main.difference), low: points(main.low), high: points(main.high), limit: points(minimum) }) },
    s("line", { class: "grid", x1: L, x2: W - R, y1: y, y2: y }),
    s("line", { class: "zero", x1: x(0), x2: x(0), y1: 20, y2: 70 }), s("text", { x: x(0), y: 88, "text-anchor": "middle" }, t("chart.same")),
    s("line", { class: "limit", x1: x(minimum), x2: x(minimum), y1: 20, y2: 70 }), s("text", { x: x(minimum), y: 12, "text-anchor": "middle" }, t("chart.limit", { value: points(minimum) })),
    s("line", { class: "whisker one", x1: x(main.low), x2: x(main.high), y1: y, y2: y }), s("circle", { class: "dot one", cx: x(main.difference), cy: y, r: 7 })));
}

// --- an estimated need next to what is really free -------------------------------------------------------------------

export function need(label, estimated, free, format) {
  const range = typeof estimated === "object" ? estimated : { low: estimated, expected: estimated, high: estimated };
  const top = Math.max(range.high, free) * 1.04;
  const at = (v) => `${Math.min(100, (100 * v) / top)}%`;
  const bar = h("i", { class: "range" }), tick = h("i", { class: "tick" }), room = h("i", { class: "free" });
  Object.assign(bar.style, { left: at(range.low), width: `calc(${at(range.high)} - ${at(range.low)})`, minWidth: "3px" });
  tick.style.left = at(range.expected);
  room.style.width = at(free);
  return h("div", { class: "need" }, h("strong", {}, label),
    h("div", { class: "stack tight" }, h("div", { class: "track", "aria-hidden": "true" }, room, bar, tick),
      h("div", { class: "row small" }, h("span", {}, `${t("budget.estimate")} ${format(range.expected)}`), h("span", { class: "muted" }, `(${format(range.low)} – ${format(range.high)})`),
        h("span", { class: range.expected > free ? "bad" : range.high > free ? "warn-text" : "good" }, `${t("budget.measured")} ${format(free)}`))));
}
