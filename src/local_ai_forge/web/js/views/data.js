// Dataset Studio: import, choose the columns, settle every problem, then seal.
import { get, post, upload } from "../api.js";
import { erase } from "../consent.js";
import { button, check, dialog, facts, field, h, link, mark, segments, select, table, toast } from "../dom.js";
import { bytes, number, percent, t, told, when } from "../i18n.js";
import { datasetShelf, splitBar } from "../shelf.js";
import { browser } from "./stage-dataset.js";

function importer({ go }) {
  const input = h("input", { type: "file", id: "data-file", class: "input", accept: ".jsonl,.ndjson,.json,.csv,.tsv" });
  const box = h("div", { class: "drop" }, h("label", { htmlFor: "data-file" }, h("strong", {}, t("import.file"))), input, h("p", { class: "muted small" }, t("import.formats")));
  const send = async (file) => {
    if (!file) return;
    const made = await upload(`datasets/import?name=${encodeURIComponent(file.name.replace(/\.[^.]+$/, ""))}&filename=${encodeURIComponent(file.name)}`, file);
    go(`data/${made.id}`);
  };
  box.append(button(t("import.start"), () => send(input.files[0]), { kind: "main" }));
  for (const name of ["dragenter", "dragover"]) box.addEventListener(name, (e) => { e.preventDefault(); box.classList.add("over"); });
  box.addEventListener("dragleave", () => box.classList.remove("over"));
  box.addEventListener("drop", (e) => { e.preventDefault(); box.classList.remove("over"); input.files = e.dataTransfer.files; });
  return h("section", { class: "panel stack" }, h("h2", {}, t("import.title")), h("p", { class: "lead" }, t("import.lead")), box);
}

const ROLES = ["prompt", "context", "completion", "system", "group", "label", "id"];

function mappingForm(d, decide) {
  const info = d.info, map = { ...info.decisions.mapping };
  const options = [[null, t("mapping.none")], ...info.fields.map((f) => [f, f])];
  const chat = map.kind === "messages";
  const roles = chat ? ["messages", "group", "label", "id"] : ROLES;
  return h("section", { class: "panel stack" }, h("h2", {}, t("mapping.title")), h("p", { class: "lead" }, t("mapping.lead")),
    h("div", { class: "fields" }, roles.map((r) => select({ label: t(`mapping.${r}`), help: t(`mapping.${r}Help`), value: map[r], options, onchange: (e) => { map[r] = e.target.value || null; } }))),
    chat ? null : field({ label: t("mapping.systemText"), help: t("mapping.systemTextHelp"), value: map.system_text, type: "area", oninput: (e) => { map.system_text = e.target.value; } }),
    h("div", { class: "row" }, button(t("mapping.apply"), () => decide({ mapping: map }), { kind: info.report ? "" : "main" })));
}

const typed = new Map(); // text not saved yet, by dataset: another decision redraws the page and must not lose it

function provenance(d, decide) {
  const details = { ...d.info.decisions.details, ...typed.get(d.id) };
  const keep = (key) => (e) => typed.set(d.id, { ...typed.get(d.id), [key]: e.target.value });
  const source = field({ label: t("dataset.source"), help: t("dataset.sourceHelp"), value: details.source, maxLength: 2000, oninput: keep("source") });
  const license = field({ label: t("dataset.license"), help: t("dataset.licenseHelp"), value: details.license, maxLength: 200, oninput: keep("license") });
  return h("section", { class: "panel stack" }, h("h2", {}, t("provenance.title")), h("p", { class: "lead" }, t("provenance.lead")), h("div", { class: "two" }, source, license),
    h("div", { class: "row" }, button(t("action.save"), () => decide({ details: { source: source.input.value, license: license.input.value } }))));
}

function cleaning(d, decide) {
  const r = d.info.report, now = d.info.decisions, drop = new Set(now.drop);
  const blocking = new Set(r.blocking), rows = [];
  const toggle = (name) => { if (drop.has(name)) drop.delete(name); else drop.add(name); return decide({ drop: [...drop] }); };
  const point = (code, count, name, extra) => {
    const open = blocking.has(code), dropped = drop.has(name);
    if (!open && !dropped && !count) return rows.push(mark("ok", t(`clean.${code}_none`)));
    return rows.push(h("li", {}, mark(open ? "error" : "ok", t(`clean.${code}`, { count: number(count) })).firstChild, h("div", { class: "stack tight" }, h("span", {}, dropped ? t("clean.dropped", { name: t(`clean.name_${name}`) }) : t(`clean.${code}`, { count })), extra || null,
      h("div", { class: "row" }, button(t(dropped ? "clean.keep" : `clean.drop_${name}`), () => toggle(name)), code === "sensitive_data" && !dropped ? [button(t(now.redact ? "clean.unmask" : "clean.mask"), () => decide({ redact: !now.redact })), now.redact ? null : button(t(now.acknowledged.includes("sensitive_data") ? "clean.unaccept" : "clean.accept"), () => decide({ acknowledged: now.acknowledged.includes("sensitive_data") ? [] : ["sensitive_data"] }))] : null))));
  };
  const show = (list) => (list.length ? h("details", {}, h("summary", {}, t("clean.examples")), h("ul", { class: "small stack tight" }, list.slice(0, 20).map((x) => h("li", {}, x)))) : null);
  const unusable = r.issues.filter((i) => i.severity === "error");
  point("unusable_rows", unusable.length, "invalid", show(unusable.map((i) => told({ ...i, params: { row: i.row } }, "issues").message)));
  point("exact_duplicates", r.duplicates.exact, "duplicates", show(r.duplicates.exact_examples.map((x) => x.join(", "))));
  point("conflicting_answers", r.duplicates.conflicting, "conflicts", show(r.duplicates.conflicting_examples.map((x) => x.join(", "))));
  if (!now.redact) point("sensitive_data", r.sensitive.findings, "sensitive", show(r.sensitive.examples.map((f) => `${f.record}: ${t(`sensitive.${f.code}`)}, ${f.excerpt}`)));
  if (now.redact) rows.push(h("li", {}, mark("ok", "").firstChild, h("div", { class: "row" }, t("clean.masked", { count: r.sensitive.findings }), button(t("clean.unmask"), () => decide({ redact: false })))));
  return h("section", { class: "panel stack" }, h("h2", {}, t("clean.title")), h("p", { class: "lead" }, t("clean.lead")), h("ul", { class: "marks loose" }, rows), h("p", { class: "muted small prose" }, t("clean.limits")));
}

function splitting(d, decide) {
  const r = d.info.report, now = d.info.decisions, split = { ...now.split };
  const shares = split.field ? null : ["train", "validation", "test"].map((k) => field({ label: t(`split.${k}`), value: String(Math.round(100 * split[k])), inputMode: "numeric", oninput: (e) => { split[k] = Number(e.target.value) / 100; } }));
  const seed = split.field ? null : field({ label: t("recipe.seed"), value: String(split.seed), inputMode: "numeric", oninput: (e) => { split.seed = Number(e.target.value); } });
  const options = [[null, t("split.computed")], ...d.info.fields.map((f) => [f, t("split.fromColumn", { column: f })])];
  return h("section", { class: "panel stack" }, h("h2", {}, t("split.title")), h("p", { class: "lead" }, t("split.lead")),
    segments(t("split.grouping"), now.grouping, [["near_duplicates", t("split.near")], ["field", t("split.field")], ["none", t("split.none")]], (v) => decide({ grouping: v })),
    select({ label: t("split.origin"), value: split.field || null, options, onchange: (e) => decide({ split: e.target.value ? { field: e.target.value } : { train: 0.7, validation: 0.1, test: 0.2, seed: 20261224 } }) }),
    shares ? h("div", { class: "fields" }, shares, seed) : null, shares ? h("div", { class: "row" }, button(t("split.apply"), () => decide({ split }))) : null,
    r.split_error ? h("p", { class: "note bad" }, told(r.split_error).message) : splitBar(r.splits),
    h("ul", { class: "marks" }, r.leak_count ? mark("error", t("split.leaks", { count: r.leak_count }), t("split.leaksHelp")) : mark(r.split_error ? "none" : "ok", t(r.split_error ? "split.noCheck" : "split.noLeak"))),
    r.leaks.length ? h("details", {}, h("summary", {}, t("clean.examples")), table([t("split.train"), t("split.other"), t("split.why")], r.leaks.slice(0, 20).map((l) => [l.train, l.other, l.kind === "same_group" ? t("split.sameGroup") : t("split.nearDuplicate", { share: percent(l.similarity, 0) })]), t("split.title"))) : null);
}

async function draft(d, shell) {
  const decide = async (changes) => { await post(`datasets/${d.id}/decide`, changes); await shell.draw(); };
  const report = d.info.report;
  const seal = button(t("seal.start"), async () => {
    if (await dialog(t("seal.title"), h("p", {}, t("seal.why")), [[t("seal.start"), true, "main"], [t("action.cancel"), null]])) { await post(`datasets/${d.id}/seal`); toast(t("seal.done")); await shell.draw(); }
  }, { kind: "main", disabled: !report || report.blocking.length > 0 });
  const raw = report ? null : await get(`datasets/${d.id}/records?limit=3`);
  return h("div", { class: "stack" }, facts([[t("import.origin"), d.info.origin.filename], [t("import.size"), bytes(d.info.origin.bytes)], [t("import.date"), when(d.info.origin.imported_at)], report ? [t("dataset.examples"), `${number(report.records)} / ${number(report.rows)}`] : null]),
    mappingForm(d, decide), raw ? h("section", { class: "panel stack" }, h("h2", {}, t("import.preview")), raw.records.map((r) => h("pre", { class: "journal", tabIndex: 0 }, JSON.stringify(r, null, 2)))) : null,
    report ? [cleaning(d, decide), splitting(d, decide), provenance(d, decide), h("section", { class: "panel stack" }, h("h2", {}, t("import.preview")), report.split_error ? null : browser(d.id, report.splits))] : null,
    h("section", { class: "panel stack" }, h("h2", {}, t("seal.title")), report?.blocking.length ? h("div", { class: "stack tight" }, h("p", {}, t("seal.blocked")), h("ul", { class: "marks" }, report.blocking.map((b) => mark("error", t(`blocking.${b}`))))) : h("p", { class: "lead" }, t(report ? "seal.why" : "seal.columns")), h("div", { class: "row" }, seal)));
}

function sealed(d) {
  const r = d.info.report, state = h("div", {});
  const verify = button(t("seal.verify"), async () => { const { problems } = await post(`datasets/${d.id}/verify`); toast(problems.length ? t("seal.broken", { count: problems.length }) : t("seal.intact"), problems.length > 0); });
  return h("div", { class: "stack" }, h("section", { class: "panel stack" }, h("p", { class: "note good" }, t("dataset.sealedWhy")), splitBar(r.splits),
    facts([[t("dataset.fingerprint"), h("span", { class: "hash" }, d.fingerprint)], [t("dataset.license"), d.info.decisions.details.license], [t("dataset.source"), d.info.decisions.details.source],
      [t("import.origin"), d.info.origin.filename || `${d.info.origin.builtin} ${d.info.origin.version}`], [t("dataset.length"), t("dataset.lengthValue", { median: number(r.lengths.median), max: number(r.lengths.max) })], [t("dataset.removed"), number(r.duplicates.removed)]]),
    browser(d.id, r.splits), h("div", { class: "row" }, verify, state)));
}

export async function data([id], shell) {
  if (!id) return { title: t("menu.data"), node: h("div", { class: "stack" }, h("div", { class: "title" }, h("div", {}, h("h1", {}, t("menu.data")), h("p", { class: "lead" }, t("dataset.pageLead")))), h("section", { class: "panel stack" }, await datasetShelf()), importer(shell)) };
  const d = await get(`datasets/${id}`);
  const node = h("div", { class: "stack" }, h("div", { class: "title" }, h("h1", {}, d.name), h("span", { class: `state ${d.status === "sealed" ? "done" : "attention"}` }, t(d.status === "sealed" ? "dataset.sealed" : "dataset.draft"))), d.status === "sealed" ? sealed(d) : await draft(d, shell), h("div", { class: "row spread" }, link(t("dataset.all"), "#/data", "button quiet"), button(t("erase.start"), async () => { if (await erase("dataset", id)) shell.go("data"); }, { kind: "stop" })));
  return { title: d.name, node };
}

export { check };
