import { get, upload } from "../api.js";
import { button, h, link } from "../dom.js";
import { t } from "../i18n.js";
import { jobPanel } from "../job.js";
import { plate } from "./home.js";
import { exportCard } from "./stage-export.js";

export async function exportsPage([id], shell) {
  const { exports } = await get("exports");
  if (id) {
    const detail = await get(`exports/${id}`);
    const panel = detail.status === "checking" ? jobPanel(detail.job_id, { onDone: () => shell.draw() }) : null;
    return { title: detail.name, leave: panel?.leave, node: h("div", { class: "stack" }, h("div", { class: "title" }, h("h1", {}, detail.name), plate(detail.evidence)), h("section", { class: "panel stack" }, panel ? panel.node : exportCard(detail, shell, detail)), h("div", { class: "row" }, link(t("export.all"), "#/exports", "button quiet"))) };
  }
  const input = h("input", { type: "file", id: "adapter-file", class: "input", accept: ".zip" });
  const importer = h("section", { class: "panel stack" }, h("h2", {}, t("export.importTitle")), h("p", { class: "lead" }, t("export.importLead")), h("div", { class: "field prose" }, h("label", { htmlFor: "adapter-file" }, t("export.importFile")), input),
    h("div", { class: "row" }, button(t("export.import"), async () => { if (input.files[0]) shell.go(`exports/${(await upload("exports/import", input.files[0])).id}`); }, { kind: exports.length ? "" : "main" })));
  const list = exports.length ? exports.map((e) => h("section", { class: "panel row spread" }, h("div", { class: "stack tight" }, h("h2", {}, h("a", { href: `#/exports/${e.id}` }, e.name)), h("p", { class: "muted" }, t(e.reason ? `export.${e.reason}` : e.status === "verified" ? "export.isVerified" : `export.${e.status}`))), plate(e.evidence))) : h("p", { class: "muted" }, t("export.none"));
  return { title: t("menu.exports"), node: h("div", { class: "stack" }, h("div", { class: "title" }, h("div", {}, h("h1", {}, t("menu.exports")), h("p", { class: "lead" }, t("export.pageLead")))), list, importer) };
}
