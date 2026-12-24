// One project: the rail of seven stages, and the panel of the chosen one.
import { get } from "../api.js";
import { h } from "../dom.js";
import { t } from "../i18n.js";
import { punch } from "../punch.js";
import { plate } from "./home.js";
import { datasetStage } from "./stage-dataset.js";
import { evaluationStage } from "./stage-evaluation.js";
import { exportStage } from "./stage-export.js";
import { modelStage } from "./stage-model.js";
import { preflightStage } from "./stage-preflight.js";
import { projectStage } from "./stage-project.js";
import { trainingStage } from "./stage-training.js";

const PANELS = { project: projectStage, dataset: datasetStage, model: modelStage, preflight: preflightStage, training: trainingStage, evaluation: evaluationStage, export: exportStage };
const seen = new Map(); // seals already shown in this tab: only a new one is struck

export async function project([id, wanted], shell) {
  const found = await get(`projects/${id}`);
  const chosen = PANELS[wanted] ? wanted : found.next || "export";
  // From here on the address names the stage: when a training ends, its curve and its proofs stay on screen.
  if (chosen !== wanted) history.replaceState(null, "", `#/project/${id}/${chosen}`);
  const before = seen.get(id);
  seen.set(id, new Map(found.stages.map((x) => [x.key, x.seal])));
  const rail = h("nav", { class: "rail", "aria-label": t("project.stages") }, h("ol", {}, found.stages.map((x, i) => h("li", { class: x.state === "done" && found.stages[i - 1]?.state === "done" ? "joined" : null },
    h("a", { href: `#/project/${id}/${x.key}`, "aria-current": x.key === chosen ? "step" : null },
      punch(x.key, x.state, x.seal, { struck: before && x.seal && before.get(x.key) !== x.seal }),
      h("span", { class: "name" }, t(`stage.${x.key}`)), h("span", { class: `state ${x.state}` }, t(`state.${x.state}`)))))));
  const panel = await PANELS[chosen](found, found.stages.find((x) => x.key === chosen), shell);
  const node = h("div", {},
    h("div", { class: "title" }, h("h1", {}, found.name), plate(found.evidence)),
    found.evidence && found.evidence !== "real" ? h("p", { class: "strip" }, h("strong", {}, `${t(`evidence.${found.evidence}`)}. `), t(`evidence.${found.evidence}Why`)) : null,
    rail, panel.node ?? panel);
  requestAnimationFrame(() => rail.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest", inline: "center" })); // narrow windows show three stages at a time
  return { title: found.name, node, leave: panel.leave };
}
