import { get, post } from "../api.js";
import { button, facts, h, swap } from "../dom.js";
import { t } from "../i18n.js";
import { datasetShelf, short, splitBar, splitNames } from "../shelf.js";

export function turn(role, text) {
  return h("div", { class: "turn" }, h("div", { class: "muted small" }, t(`role.${role}`)), h("pre", { tabIndex: 0, "aria-label": t(`role.${role}`) }, text));
}

export function browser(id, splits) {
  const box = h("div", { class: "stack" });
  let at = 0, split = splitNames(splits)[0];
  async function show() {
    const found = await get(`datasets/${id}/records?offset=${at}&limit=1&split=${split}`);
    const r = found.records[0];
    swap(box, h("div", { class: "row spread" },
      h("div", { class: "row" }, splitNames(splits).map((name) => h("button", { type: "button", class: "button quiet", "aria-pressed": String(name === split), onclick: () => { split = name; at = 0; show(); } }, name === split ? h("strong", {}, t(`split.${name}`)) : t(`split.${name}`)))),
      h("div", { class: "row" }, h("span", { class: "muted" }, t("dataset.position", { at: at + 1, of: found.total })),
        h("button", { type: "button", class: "button", disabled: at === 0, onclick: () => { at -= 1; show(); } }, t("action.previous")),
        h("button", { type: "button", class: "button", disabled: at + 1 >= found.total, onclick: () => { at += 1; show(); } }, t("action.next")))),
      r ? h("div", { class: "stack tight" }, h("p", { class: "small" }, `${t("dataset.family")} `, h("span", { class: "hash" }, r.group), r.label ? [`, ${t("dataset.label")} `, h("span", { class: "hash" }, r.label)] : null),
        r.prompt.map((x) => turn(x.role, x.content)), turn("assistant", r.completion)) : h("p", { class: "muted" }, t("dataset.none")));
  }
  return h("details", { ontoggle: (e) => { if (e.target.open && !box.childNodes.length) show(); } }, h("summary", {}, t("dataset.browse")), box);
}

export async function datasetStage(project, _stage, { go, draw }) {
  const pick = async (id) => { await post(`projects/${project.id}/settings`, { changes: { dataset_id: id }, revision: project.revision }); await draw(); };
  const d = project.dataset;
  const chosen = d ? h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, d.name),
    d.status === "sealed" ? splitBar(d.splits) : h("p", { class: "note warn" }, t("dataset.mustSeal"), " ", h("a", { href: `#/data/${d.id}` }, t("dataset.finish"))),
    facts([[t("dataset.fingerprint"), d.fingerprint ? h("span", { class: "hash" }, d.fingerprint) : short(null)], [t("dataset.license"), d.details.license || t("dataset.noLicense")], [t("dataset.source"), d.details.source || "–"]]),
    d.status === "sealed" ? [h("p", { class: "note good" }, t("dataset.sealedWhy")), browser(d.id, d.splits)] : null,
    h("div", { class: "row" }, project.model || d.status !== "sealed" ? null : button(t("dataset.toModel"), () => go(`project/${project.id}/model`), { kind: "main" }))) : null;
  return h("div", { class: "stack" }, chosen, h("section", { class: "panel stack" }, h("h2", { "data-focus": d ? null : "" }, t(d ? "dataset.other" : "dataset.pick")), h("p", { class: "lead" }, t("dataset.lead")), await datasetShelf({ chosen: d?.id, pick })));
}
