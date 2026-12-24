// An assay office strikes a hallmark only after it has tested the metal. Here a stage is struck only after it was verified.
// The outline names the stage. The strokes inside come from its SHA-256, so another content gives another mark.
import { s } from "./dom.js";
import { t } from "./i18n.js";

const OUTLINE = {
  project: "M11 4h26l7 7v26l-7 7H11l-7-7V11z",
  dataset: "M17 4h14a13 13 0 0 1 13 13v14a13 13 0 0 1-13 13H17A13 13 0 0 1 4 31V17A13 13 0 0 1 17 4z",
  model: "M6 4h36v23c0 10-8 15.500-18 18.500C14 42.500 6 37 6 27z",
  preflight: "M24 3l19 10.500v21L24 45 5 34.500v-21z",
  training: "M24 3a21 21 0 1 0 0 42 21 21 0 1 0 0-42z",
  evaluation: "M15.500 4h17L44 15.500v17L32.500 44h-17L4 32.500v-17z",
  export: "M6 44V21C6 11 14 4 24 4s18 7 18 17v23z",
};

function strokes(seal) {
  let d = "";
  for (let row = 0; row < 4; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      const value = parseInt(seal[row * 3 + column] || "0", 16) % 4;
      const y = 14.5 + row * 6.4;
      for (const x of column === 2 ? [24] : [12.5 + column * 5.75, 35.5 - column * 5.75]) {
        if (value & 1) d += `M${x} ${y - 2.2}v4.400`;
        if (value & 2) d += `M${x - 1.9} ${y}h3.800`;
      }
    }
  }
  return d;
}

const INNER = {
  running: "M24 17a7 7 0 1 0 0 14 7 7 0 1 0 0-14z",
  ready: "M24 21a3 3 0 1 0 0 6 3 3 0 1 0 0-6z",
  failed: "M17.500 17.500l13 13M30.500 17.500l-13 13",
  attention: "M24 14v12M24 31v3",
};

export function punch(stage, state, seal, { label, struck } = {}) {
  const inner = state === "done" ? strokes(seal || "") : INNER[state];
  const text = label ? t("punch.label", { stage: t(`stage.${stage}`), state: t(`state.${state}`) }) : null;
  return s("svg", { class: `punch ${state} ${struck ? "struck" : ""}`, viewBox: "0 0 48 48", role: text ? "img" : null, "aria-label": text, "aria-hidden": text ? null : "true" },
    s("path", { d: OUTLINE[stage] }), inner ? s("path", { class: "mark", d: inner }) : null);
}

export const punches = (stages) => {
  const done = stages.filter((x) => x.state === "done").length;
  const row = document.createElement("span");
  row.className = "punches";
  row.setAttribute("role", "img");
  row.setAttribute("aria-label", t("punch.count", { done, of: stages.length }));
  row.append(...stages.map((x) => punch(x.key, x.state, x.seal)));
  return row;
};
