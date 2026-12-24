// Small helpers to build the page. Text always goes through textContent: nothing from a file or a model is ever read as HTML.
import { t } from "./i18n.js";

const SVG = "http://www.w3.org/2000/svg";

function fill(node, props, children) {
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.setAttribute("class", value);
    else if (key in node && !(node instanceof SVGElement) && !["list", "form"].includes(key)) node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export const h = (tag, props, ...children) => fill(document.createElement(tag), props, children);
export const s = (tag, props, ...children) => fill(document.createElementNS(SVG, tag), props, children);

export function swap(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

let counter = 0;
export const uid = (prefix = "x") => `${prefix}-${(counter += 1)}`;

const SIGNS = { ok: "M3 9.5l4 4L15 5", error: "M4 4l10 10M14 4L4 14", warning: "M9 2.5v8.5M9 14v1.5", none: "M4 9h10" };
export const sign = (kind) => s("svg", { class: `sign ${kind}`, viewBox: "0 0 18 18", "aria-hidden": "true" }, s("path", { d: SIGNS[kind] }));

// kind, text, help: the words carry the meaning, the sign and the colour only repeat it.
export function mark(kind, text, help) {
  return h("li", {}, sign(kind), h("div", {}, h("span", { class: "sr" }, `${t(`sign.${kind}`)} `), text, help ? h("div", { class: "muted small" }, help) : null));
}

export function facts(rows) {
  return h("dl", { class: "facts" }, rows.filter(Boolean).map(([term, value]) => [h("dt", {}, term), h("dd", {}, value ?? "–")]));
}

export function table(head, rows, caption) {
  // A button also has a `value`: only a plain object describes a cell.
  const cell = (c) => (c && typeof c === "object" && !(c instanceof Node) && "value" in c ? c : { value: c });
  return h("div", { class: "scroll", tabIndex: 0, role: "group", "aria-label": caption }, h("table", {},
    h("caption", { class: "sr" }, caption),
    h("thead", {}, h("tr", {}, head.map((c) => h("th", { scope: "col", class: cell(c).num ? "num" : null }, cell(c).value)))),
    h("tbody", {}, rows.map((row) => h("tr", { class: row.chosen ? "chosen" : null }, (row.cells || row).map((c, i) => (i === 0
      ? h("th", { scope: "row" }, cell(c).value)
      : h("td", { class: cell(c).num ? "num" : null }, cell(c).value))))))));
}

export function field({ label, help, value = "", type = "text", onchange, oninput, ...rest }) {
  const id = uid("field"), hint = help ? `${id}-help` : null, wrong = `${id}-error`;
  const area = type === "area";
  const input = h(area ? "textarea" : "input", { id, class: "input", value, onchange, oninput, "aria-describedby": hint, ...(area ? {} : { type }), ...rest });
  const error = h("div", { id: wrong, class: "error", role: "alert" });
  const node = h("div", { class: "field" }, h("label", { htmlFor: id }, label), input, help ? h("div", { id: hint, class: "help" }, help) : null, error);
  node.input = input;
  node.refuse = (text) => {
    error.textContent = text || "";
    if (text) { input.setAttribute("aria-invalid", "true"); input.setAttribute("aria-describedby", wrong); input.focus(); } else input.removeAttribute("aria-invalid");
  };
  return node;
}

export function select({ label, help, value, options, onchange, disabled }) {
  const id = uid("select");
  const input = h("select", { id, class: "input", onchange, disabled, "aria-describedby": help ? `${id}-help` : null },
    options.map(([key, text]) => h("option", { value: key ?? "", selected: (key ?? "") === (value ?? "") }, text)));
  const node = h("div", { class: "field" }, h("label", { htmlFor: id }, label), input, help ? h("div", { id: `${id}-help`, class: "help" }, help) : null);
  node.input = input;
  return node;
}

export function segments(legend, value, options, onchange) {
  const name = uid("seg");
  return h("fieldset", { class: "field" }, h("legend", { class: "legend" }, legend), h("div", { class: "segments" },
    options.map(([key, text]) => h("label", {}, h("input", { type: "radio", name, value: key, checked: key === value, onchange: () => onchange(key) }), text))));
}

export function check(label, onchange, checked = false) {
  return h("label", { class: "check" }, h("input", { type: "checkbox", checked, onchange: (e) => onchange(e.target.checked) }), h("span", {}, label));
}

// A button that cannot be pressed twice while its action runs, and that shows what went wrong.
export function button(label, action, { kind = "", ...rest } = {}) {
  const node = h("button", { type: "button", class: `button ${kind}`, ...rest }, label);
  node.addEventListener("click", async () => {
    if (node.getAttribute("aria-busy") === "true") return;
    node.setAttribute("aria-busy", "true");
    try { await action(node); } catch (error) { report(error); } finally { node.removeAttribute("aria-busy"); }
  });
  return node;
}

export const link = (label, href, kind = "button") => h("a", { href, class: kind }, label);

// --- messages -------------------------------------------------------------------------------------

let live;
export function toast(text, bad = false) {
  if (!live) { live = h("div", { role: "status", "aria-live": "polite" }); document.body.append(live); }
  const box = h("div", { class: `toast ${bad ? "bad" : ""}` }, text);
  swap(live, box);
  setTimeout(() => box.remove(), bad ? 12000 : 5000);
}

export function report(error) {
  if (!error.shown) toast(h("div", {}, h("strong", {}, error.message), error.hint ? h("div", { class: "small" }, error.hint) : null), true);
  if (!error.code) console.error(error);
}

export function dialog(title, body, actions) {
  const id = uid("dialog");
  return new Promise((resolve) => {
    const box = h("dialog", { "aria-labelledby": id });
    const done = (value) => { box.close(); box.remove(); resolve(value); };
    box.append(h("div", { class: "stack" }, h("h2", { id }, title), body, h("div", { class: "row" },
      actions.map(([label, value, kind]) => h("button", { type: "button", class: `button ${kind || ""}`, onclick: () => done(typeof value === "function" ? value() : value) }, label)))));
    box.addEventListener("cancel", (e) => { e.preventDefault(); done(null); });
    document.body.append(box);
    box.showModal();
  });
}
