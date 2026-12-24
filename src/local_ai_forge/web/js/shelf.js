// Lists of datasets and models, used both by their own pages and by the stages of a project.
import { get, post } from "./api.js";
import { downloadModel, erase } from "./consent.js";
import { button, dialog, facts, field, h, mark, select, table, toast } from "./dom.js";
import { bytes, compact, number, t, told } from "./i18n.js";
import { need } from "./charts.js";

const open = (path) => { location.hash = `#/${path}`; };
export const short = (hash) => (hash ? h("span", { class: "hash", title: hash }, hash.slice(0, 12)) : h("span", { class: "muted" }, t("dataset.noSeal")));

export const splitNames = (splits) => ["train", "validation", "test", "ood"].filter((n) => splits[n]);

export function splitBar(splits) {
  const names = splitNames(splits);
  const bar = h("div", { class: "splits", "aria-hidden": "true" }, names.map((n) => { const part = h("span", { class: n }); part.style.flexGrow = splits[n].records; return part; }));
  return h("div", { class: "stack tight" }, bar, h("p", { class: "small" }, names.map((n) => t("split.count", { name: t(`split.${n}`), count: splits[n].records, families: splits[n].groups })).join(", ")));
}

// --- datasets --------------------------------------------------------------------------------------------

export async function datasetShelf({ chosen, pick } = {}) {
  const { datasets } = await get("datasets");
  const missing = !datasets.some((d) => d.diagnostic);
  const rows = datasets.map((d) => ({ chosen: d.id === chosen, cells: [
    h("div", {}, h("a", { href: `#/data/${d.id}` }, d.name), h("div", { class: "muted small" }, short(d.fingerprint))),
    { value: d.records === null ? "–" : number(d.records), num: true }, d.details.license || h("span", { class: "warn-text" }, t("dataset.noLicense")),
    t(d.status === "sealed" ? "dataset.sealed" : "dataset.draft"),
    ...(pick ? [d.id === chosen ? h("strong", {}, t("action.chosen")) : d.status === "sealed" ? button(t("action.choose"), () => pick(d.id)) : h("a", { class: "button", href: `#/data/${d.id}` }, t("dataset.finish"))] : [])] }));
  return h("div", { class: "stack" },
    datasets.length ? table([t("dataset.name"), { value: t("dataset.examples"), num: true }, t("dataset.license"), t("dataset.state"), ...(pick ? [t("action.choose")] : [])], rows, t("menu.data")) : h("p", { class: "muted" }, t("dataset.none")),
    h("div", { class: "row" }, missing ? button(t("dataset.addDiagnostic"), async () => { const made = await post("datasets/diagnostic"); if (pick) await pick(made.id); else open(`data/${made.id}`); }, { kind: datasets.length ? "" : "main" }) : null,
      pick ? h("a", { class: "button", href: "#/data" }, t("dataset.import")) : null));
}

// --- models -------------------------------------------------------------------------------------------------

export function modelFacts(m) {
  return facts([
    [t("model.source"), m.repo ? h("span", {}, m.repo, h("div", { class: "hash" }, m.revision)) : m.path],
    [t("model.license"), m.license || h("span", { class: "warn-text" }, t("model.noLicense"))],
    [t("model.parameters"), m.parameters ? number(m.parameters) : "–"],
    [t("model.weights"), t("model.weightsValue", { size: bytes(m.weight_bytes), types: Object.keys(m.by_type || {}).join(", ") || "–" })],
    [t("model.template"), m.chat_template_sha256 ? short(m.chat_template_sha256) : "–"],
    [t("model.fingerprint"), h("span", { class: "hash" }, m.fingerprint)],
    [t("model.folder"), h("span", { class: "hash" }, m.path)]]);
}

export async function modelShelf({ chosen, pick } = {}) {
  const [{ models }, catalog, { environments }, machine] = await Promise.all([get("models"), get("catalog"), get("environments"), get("machine")]);
  const choose = (id) => (id === chosen ? h("strong", {}, t("action.chosen")) : button(t("action.choose"), () => pick(id)));
  const card = Math.max(0, ...machine.gpus.map((g) => g.free)), ready = environments.some((e) => e.ready);
  const mine = models.length ? table([t("model.name"), t("model.kind"), { value: t("model.parameters"), num: true }, t("model.license"), pick ? t("action.choose") : t("model.state"), ...(pick ? [] : [t("erase.start")])], models.map((m) => ({ chosen: m.id === chosen, cells: [
    h("div", {}, m.name, h("div", { class: "muted small" }, short(m.fingerprint))), t(`model.kind_${m.kind}`), { value: m.parameters ? compact(m.parameters) : "–", num: true }, m.license || "–",
    !m.present ? h("span", { class: "bad" }, t("model.gone")) : pick ? choose(m.id) : t("model.present"),
    ...(pick ? [] : [button(t("erase.start"), async () => { if (await erase("model", m.id)) dispatchEvent(new HashChangeEvent("hashchange")); }, { "aria-label": t("erase.named", { name: m.name }) })])] })), t("model.mine")) : h("p", { class: "muted" }, t("model.none"));

  const offers = catalog.models.map((m) => h("div", { class: "stack tight" },
    h("div", { class: "row spread" }, h("h3", {}, m.repo), m.model_id ? (pick ? choose(m.model_id) : h("span", { class: "good" }, t("model.present"))) : button(t("model.download", { size: bytes(m.download_bytes) }), () => downloadModel(m))),
    h("p", { class: "muted small" }, t("model.offer", { parameters: compact(m.parameters), license: m.license, support: t(`model.support_${m.support}`) }), " ", h("span", { class: "hash" }, m.revision.slice(0, 12))),
    need(t("budget.lora"), m.needs.lora, card, bytes), need(t("budget.qlora"), m.needs.qlora, card, bytes)));

  const add = button(t("model.addLocal"), async () => {
    const path = field({ label: t("model.path"), help: t("model.pathHelp"), autocomplete: "off", spellcheck: false });
    const text = await dialog(t("model.addLocal"), path, [[t("model.look"), () => path.input.value, "main"], [t("action.cancel"), null]]);
    if (!text) return;
    const seen = await post("models/look", { path: text });
    const bad = seen.info.problems.filter((p) => p.severity === "error");
    const body = h("div", { class: "stack" }, facts([[t("model.folder"), seen.path], [t("model.family"), seen.info.family], [t("model.parameters"), number(seen.info.parameters)], [t("model.license"), seen.info.license || t("model.noLicense")]]),
      h("ul", { class: "marks" }, seen.info.problems.length ? seen.info.problems.map((p) => mark(p.severity === "error" ? "error" : "warning", told(p, "problems").message)) : mark("ok", t("model.noProblem"))));
    if (await dialog(seen.name, body, bad.length ? [[t("action.close"), null]] : [[t("model.register"), true, "main"], [t("action.cancel"), null]])) {
      const made = await post("models/add", { path: text });
      toast(t("model.added", { name: made.name }));
      if (pick) await pick(made.id); else dispatchEvent(new HashChangeEvent("hashchange"));
    }
  });
  const micro = button(t("model.makeMicro"), async () => {
    const dataset = select({ label: t("model.microData"), value: null, options: (await get("datasets")).datasets.filter((d) => d.status === "sealed").map((d) => [d.id, d.name]) });
    const body = h("div", { class: "stack" }, h("p", {}, t("model.microWhy")), dataset);
    const id = await dialog(t("model.makeMicro"), body, [[t("model.microStart"), () => dataset.input.value, "main"], [t("action.cancel"), null]]);
    if (id) open(`activity/${(await post("models/micro", { dataset_id: id })).id}`);
  });
  const toy = models.some((m) => m.kind === "simulation") ? null : button(t("model.addSimulation"), async () => { const made = await post("models/simulation"); if (pick) await pick(made.id); else dispatchEvent(new HashChangeEvent("hashchange")); });
  return h("div", { class: "stack" },
    h("section", { class: "panel stack" }, h("h2", {}, t("model.mine")), mine, h("div", { class: "row" }, add, ready ? micro : null, toy), ready ? null : h("p", { class: "muted small prose" }, t("model.microNeeds"))),
    h("section", { class: "panel stack" }, h("h2", {}, t("model.catalog")), h("p", { class: "lead" }, t("model.catalogLead", { date: catalog.checked_on })),
      h("p", { class: "legend-row" }, h("span", {}, h("i", { class: "key free" }), t("budget.keyFree")), h("span", {}, h("i", { class: "key range" }), t("budget.keyRange")), h("span", {}, h("i", { class: "key tick" }), t("budget.keyTick"))), offers));
}
