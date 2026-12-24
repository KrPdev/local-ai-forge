import { post } from "../api.js";
import { button, h } from "../dom.js";
import { t } from "../i18n.js";
import { modelFacts, modelShelf } from "../shelf.js";

export async function modelStage(project, _stage, { go, draw }) {
  const pick = async (id) => { await post(`projects/${project.id}/settings`, { changes: { model_id: id }, revision: project.revision }); await draw(); };
  const m = project.model;
  return h("div", { class: "stack" },
    m ? h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, m.name), h("p", { class: "lead" }, t(`model.why_${m.kind}`)), modelFacts(m), h("p", { class: "note" }, t("model.neverWritten")),
      h("div", { class: "row" }, button(t("model.toPreflight"), () => go(`project/${project.id}/preflight`), { kind: "main" }))) : h("p", { class: "lead", "data-focus": "" }, t("model.lead")),
    await modelShelf({ chosen: m?.id, pick }));
}
