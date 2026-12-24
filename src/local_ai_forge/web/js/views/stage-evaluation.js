// The verdict, what it rests on, and every single answer. A criterion that was not measured never counts as a success.
import { get, post } from "../api.js";
import { difference, whiskers } from "../charts.js";
import { button, facts, h, mark, select, swap, table } from "../dom.js";
import { bytes, number, percent, points, seconds, t } from "../i18n.js";
import { errorNote, jobPanel } from "../job.js";
import { punch } from "../punch.js";
import { turn } from "./stage-dataset.js";

const ORDER = ["adapter", "base", "prompt", "nearest", "rules"];
const SPLITS = ["test", "ood", "general"];

function criteria(report) {
  return h("ul", { class: "marks" }, report.criteria.map((c) => {
    const kind = c.passed === null ? "none" : c.passed ? "ok" : c.kind === "goal" ? "error" : "warning";
    const signed = ["gain", "certain", "beats_prompt", "ood", "retention"].includes(c.code);
    const say = signed ? points : (v) => percent(v);
    return mark(kind, t(`criterion.${c.code}`), c.passed === null ? t("criterion.unmeasured") : t("criterion.value", { value: say(c.value), limit: say(c.threshold) }));
  }));
}

// What "correct" means depends on the scorer: the name of the measure is always shown.
const measured = (report) => (report.scorer === "text.v1" ? "exact" : "right_verdict");

function details(report) {
  const parts = ORDER.filter((n) => report.summary.contenders[n]?.test).map((n) => [n, report.summary.contenders[n].test]);
  const rate = (key) => (part) => (part.metrics[key] ? percent(part.metrics[key].rate) : null);
  const shared = (part) => (part.overlap === null || part.overlap === undefined ? null : percent(part.overlap));
  const columns = [[measured(report), rate("correct")], ["overlap", shared], ["schema_valid", rate("schema_valid")], ["evidence", rate("evidence_ok")], ["checks", rate("checks_ok")], ["abstention", rate("abstention_recall")],
    ["unjustified", rate("unjustified")], ["false_proof", rate("false_proof")], ["invented", rate("invented")], ["cut", rate("cut")],
    ["time", (part) => (part.speed ? seconds(part.speed.median_seconds) : null)], ["speed", (part) => (part.speed?.tokens_per_second ? number(part.speed.tokens_per_second, 1) : null)]]
    .filter(([, read]) => parts.some(([, part]) => read(part) !== null)); // a line that nothing filled says nothing
  return h("section", { class: "stack tight" }, h("h3", {}, t("report.details")), table([t("report.measure"), ...parts.map(([n]) => ({ value: t(`contender.${n}`), num: true }))],
    columns.map(([key, read]) => [t(`metric.${key}`), ...parts.map(([, part]) => ({ value: read(part) ?? "–", num: true }))]), t("report.details")));
}

function byClass(report) {
  const base = report.summary.contenders.base?.test?.by_label || {}, after = report.summary.contenders.adapter?.test?.by_label || {};
  if (!Object.keys(base).length) return null;
  return h("details", {}, h("summary", {}, t("report.byClass")), table([t("report.class"), { value: t("contender.base"), num: true }, { value: t("contender.adapter"), num: true }],
    Object.keys(base).map((k) => [h("span", { class: "hash" }, k), { value: `${base[k].correct}/${base[k].n}`, num: true }, { value: `${after[k].correct}/${after[k].n}`, num: true }]), t("report.byClass")));
}

function examples(report) {
  const box = h("div", { class: "stack" });
  const kinds = { regression: (e) => e.answers.base?.correct && !e.answers.adapter?.correct, fixed: (e) => !e.answers.base?.correct && e.answers.adapter?.correct, wrong: (e) => !e.answers.adapter?.correct, all: () => true };
  let kind = kinds.regression && report.summary.regressions.length ? "regression" : "all", at = 0;
  const pick = select({ label: t("example.show"), value: kind, options: Object.keys(kinds).map((k) => [k, t(`example.${k}`, { count: report.examples.filter(kinds[k]).length })]), onchange: (e) => { kind = e.target.value; at = 0; draw(); } });
  const view = h("div", { class: "stack" });
  function draw() {
    const list = report.examples.filter(kinds[kind]), e = list[at];
    if (!e) return swap(view, h("p", { class: "muted" }, t("example.none")));
    const move = (step) => h("button", { type: "button", class: "button", disabled: !list[at + step], onclick: () => { at += step; draw(); } }, t(step > 0 ? "action.next" : "action.previous"));
    return swap(view, h("div", { class: "row spread" }, h("p", {}, t("dataset.position", { at: at + 1, of: list.length }), ", ", t(`split.${e.split}`), ", ", h("span", { class: "hash" }, e.id)), h("div", { class: "row" }, move(-1), move(1))),
      e.prompt.filter((x) => x.role !== "system").map((x) => turn(x.role, x.content)), h("div", { class: "turn" }, h("div", { class: "muted small" }, t("example.expected")), h("pre", {}, e.expected)),
      h("div", { class: "answers" }, ORDER.filter((n) => e.answers[n]).map((n) => h("div", { class: "turn" }, h("div", { class: "row spread small" }, h("strong", {}, t(`contender.${n}`)), h("span", { class: e.answers[n].correct ? "good" : "bad" }, t(e.answers[n].correct ? "example.right" : "example.false"))), h("pre", {}, e.answers[n].text || t("example.empty"))))));
  }
  draw();
  box.append(pick, view);
  return box;
}

export function reportView(report) {
  const shown = SPLITS.map((split) => [split, ORDER.map((n) => [n, report.summary.contenders[n]?.[split]?.metrics.correct]).filter(([, m]) => m)]).filter(([, list]) => list.length);
  const main = report.main, memory = report.memory?.adapter || {};
  return h("div", { class: "stack" },
    h("div", { class: "verdict" }, punch("evaluation", ["improved", "closer_wording"].includes(report.verdict) ? "done" : report.verdict === "worse" ? "failed" : "attention", report.contract_sha256), h("div", {}, h("p", { class: "say" }, t(`verdict.${report.verdict}`)), h("p", { class: "lead" }, t(`verdict.${report.verdict}Why`)))),
    main ? h("div", { class: "stack tight" }, h("p", {}, h("strong", {}, t("report.main", { value: points(main.difference) })), " ", t("report.measured", { metric: t(`metric.${report.contract.primary === "overlap" ? "overlap" : measured(report)}`) }), " ", t("report.interval", { confidence: percent(report.contract.confidence, 0), low: points(main.low), high: points(main.high), examples: number(main.examples), families: number(main.families) })), difference(main, report.contract.minimum_gain),
      main.families < report.contract.min_families ? h("p", { class: "note warn" }, t("report.tooFew", { families: number(main.families), needed: number(report.contract.min_families) })) : null,
      ORDER.some((n) => (report.summary.contenders[n]?.test?.metrics.cut?.rate || 0) > 0.05) ? h("p", { class: "note warn" }, t("report.cut", { limit: number(report.decoding?.max_new_tokens) })) : null) : null,
    h("div", { class: "two" }, h("div", { class: "stack tight" }, h("h3", {}, t("criteria.title")), h("p", { class: "muted small" }, t("report.fixed")), criteria(report)),
      h("div", { class: "stack tight" }, h("h3", {}, t("report.changes")), facts([[t("report.regressions"), number(report.summary.regressions.length)], [t("report.corrected"), number(report.summary.fixed)], [t("report.reload"), t("report.reloadValue", { identical: report.reload.identical, of: report.reload.of })],
        [t("report.uses"), t("report.usesValue", { count: report.test_set_uses })], memory.accelerator_reserved ? [t("rehearsal.card"), bytes(memory.accelerator_reserved)] : null, memory.peak_rss ? [t("rehearsal.memory"), bytes(memory.peak_rss)] : null,
        report.sizes ? [t("report.sizes"), t("report.sizesValue", { adapter: bytes(report.sizes.adapter), base: bytes(report.sizes.base) })] : null]),
      report.test_set_uses > 3 ? h("p", { class: "note warn" }, t("report.usesWarn")) : null)),
    shown.map(([split, list]) => whiskers(list.map(([n, m]) => ({ name: t(`contender.${n}`), main: n === "adapter", ...m })), t(`report.split_${split}`, { metric: t(`metric.${measured(report)}`) }))),
    h("p", { class: "muted small prose" }, t("report.intervalNote")),
    details(report), byClass(report),
    h("section", { class: "stack tight" }, h("h3", {}, t("report.unmeasured")), h("ul", { class: "marks" }, report.not_measured.map((k) => mark("none", t(`unmeasured.${k}`))))),
    h("section", { class: "stack" }, h("h3", {}, t("example.title")), examples(report)));
}

export async function evaluationStage(project, stage, shell) {
  const training = project.stages.find((x) => x.key === "training");
  const start = button(t(stage.job_id ? "evaluation.again" : "evaluation.start"), async () => { await post(`jobs/${training.job_id}/evaluate`); await shell.draw(); }, { kind: stage.state === "done" ? "" : "main", disabled: training.state !== "done" });
  const intro = h("section", { class: "panel stack" }, h("h2", { "data-focus": stage.state === "done" ? null : "" }, t("evaluation.title")), h("p", { class: "lead" }, t("evaluation.lead")),
    training.state === "done" ? null : h("p", { class: "note warn" }, t(training.state === "stale" ? "evaluation.stale" : "evaluation.trainingFirst")),
    stage.state === "running" ? null : h("div", { class: "row" }, start));
  if (stage.state === "running" || stage.state === "failed") {
    const panel = jobPanel(stage.job_id, { onDone: (job, box) => (stage.state === "running" ? shell.draw() : swap(box, job.error ? errorNote(job.error) : null)) });
    return { node: h("div", { class: "stack" }, h("section", { class: "panel stack" }, h("h2", {}, t("evaluation.live")), panel.node), intro), leave: panel.leave };
  }
  if (!stage.job_id) return intro;
  const report = await get(`jobs/${stage.job_id}/report`);
  return h("div", { class: "stack" }, stage.state === "stale" ? h("p", { class: "note warn" }, t("evaluation.old")) : null,
    h("section", { class: "panel" }, h("h2", { class: "sr", "data-focus": "" }, t("evaluation.title")), reportView(report)),
    stage.state === "done" ? h("div", { class: "row" }, button(t("evaluation.toExport"), () => shell.go(`project/${project.id}/export`), { kind: "main" }), start) : intro);
}
