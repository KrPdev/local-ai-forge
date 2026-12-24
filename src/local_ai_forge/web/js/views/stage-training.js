// An explicit start, real measures while it runs, and the proofs at the end. No proof, no success.
import { get, post } from "../api.js";
import { withBudget } from "../consent.js";
import { button, facts, h, mark, swap, table } from "../dom.js";
import { bytes, number, seconds, t, when } from "../i18n.js";
import { errorNote, jobPanel } from "../job.js";

export function proofs(result) {
  const p = result.proofs, g = p.gradients;
  const line = (ok, key, params) => mark(ok ? "ok" : "error", t(`proof.${key}`, params), t(`proof.${key}Why`));
  return h("ul", { class: "marks" },
    p.learns_answers_only === undefined ? null : line(p.learns_answers_only, "answers"), line(p.finite_loss, "loss"), line(g.finite && g.largest > 0, "gradients", { largest: number(g.largest, 4) }), line(p.adapter_changed, "adapter"), line(p.base_unchanged, "base"),
    p.saved_equals_trained === undefined ? null : line(p.saved_equals_trained, "saved"), p.reloaded_and_generated === undefined ? null : line(p.reloaded_and_generated, "reloaded"));
}

export function trainingFacts(r) {
  const peak = r.memory?.peak || {};
  return facts([
    [t("training.steps"), r.resumed_from_step ? t("training.stepsResumed", { steps: number(r.steps), from: number(r.resumed_from_step) }) : number(r.steps)],
    [t("training.loss"), r.loss ? t("training.lossValue", { first: number(r.loss.first, 4), last: number(r.loss.last, 4) }) : "–"],
    r.best_validation ? [t("training.best"), t("training.bestValue", { loss: number(r.best_validation.validation_loss, 4), step: number(r.best_validation.step) })] : null,
    [t("training.speed"), seconds(r.seconds_per_step)], [t("training.duration"), seconds(r.seconds)],
    peak.accelerator_reserved ? [t("rehearsal.card"), bytes(peak.accelerator_reserved)] : null, peak.peak_rss ? [t("rehearsal.memory"), bytes(peak.peak_rss)] : null,
    [t("training.trainable"), number(r.trainable_parameters)], r.examples_left_out ? [t("training.leftOut"), number(r.examples_left_out)] : null,
    r.proofs.answers_changed_by_adapter === undefined ? null : [t("training.effect"), t("training.effectValue", { changed: number(r.proofs.answers_changed_by_adapter), of: number(r.proofs.samples) })],
    r.proofs.gradients.without_signal === undefined ? null : [t("training.signal"), t("training.effectValue", { changed: number(r.proofs.gradients.without_signal), of: number(r.proofs.gradients.tensors) })],
    r.versions ? [t("training.versions"), Object.entries(r.versions).map(([k, v]) => `${k} ${v}`).join(", ")] : null,
    r.stop_reason === "time_budget" ? [t("training.stopped"), t("training.timeBudget")] : null]);
}

export async function checkpointList(id) {
  const { checkpoints } = await get(`jobs/${id}/checkpoints`);
  if (!checkpoints.length) return h("p", { class: "muted" }, t("checkpoint.none"));
  return table([t("checkpoint.step"), t("checkpoint.state"), t("checkpoint.date")], checkpoints.map((c) => [number(c.step), h("span", { class: c.valid ? "good" : "bad" }, t(c.valid ? "checkpoint.valid" : "checkpoint.invalid")), when(c.created_at)]), t("checkpoint.title"));
}

export async function trainingEnd(job, { go, draw }, inProject) {
  const resume = button(t("training.resume"), async () => { const made = await withBudget(`jobs/${job.id}/resume`); if (made) { if (inProject) await draw(); else go(`activity/${made.id}`); } }, { kind: "main" });
  const parts = [];
  if (job.state === "succeeded") {
    parts.push(h("h3", {}, t("proof.title")), proofs(job.result), trainingFacts(job.result), h("p", { class: "note" }, t("training.lossIsNotQuality")));
    parts.push(h("div", { class: "row" }, inProject ? button(t("training.toEvaluation"), () => go(`project/${job.project_id}/evaluation`), { kind: "main" }) : null, job.result.stop_reason === "time_budget" ? resume : null));
  } else {
    parts.push(h("p", { class: `note ${job.state === "cancelled" ? "warn" : "bad"}` }, t(`training.end_${job.state}`)));
    parts.push(h("div", { class: "row" }, job.resumable ? resume : null));
  }
  parts.push(h("details", {}, h("summary", {}, t("checkpoint.title")), await checkpointList(job.id)));
  return parts;
}

export async function trainingStage(project, stage, shell) {
  const ready = project.preflight?.current && project.preflight.verdict !== "blocked";
  const start = button(t(stage.job_id ? "training.again" : "training.start"), async () => { if (await withBudget(`projects/${project.id}/train`)) await shell.draw(); }, { kind: stage.state === "done" || stage.state === "attention" ? "" : "main", disabled: !ready });
  const r = project.config.recipe;
  const plan = h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, t("training.title")), h("p", { class: "lead" }, t("training.lead")),
    facts([[t("stage.dataset"), project.dataset?.name || t("training.missing")], [t("stage.model"), project.model?.name || t("training.missing")],
      [t("recipe.title"), t("training.plan", { rank: r.rank, rate: r.learning_rate, epochs: r.epochs })], [t("criteria.title"), project.config.contract ? t("training.criteria", { gain: number(100 * project.config.contract.minimum_gain) }) : "–"]]),
    ready ? null : h("p", { class: "note warn" }, t("training.preflightFirst"), " ", h("a", { href: `#/project/${project.id}/preflight` }, t("stage.preflight"))),
    stage.state === "stale" ? h("p", { class: "note warn" }, t("training.stale")) : null,
    stage.state === "running" ? null : h("div", { class: "row" }, start));
  if (!stage.job_id) return plan;
  const live = stage.state === "running";
  const panel = jobPanel(stage.job_id, { onDone: async (job, box) => {
    if (live) return shell.draw(); // the rail has to change too
    return swap(box, job.error && job.state !== "cancelled" ? errorNote(job.error) : null, await trainingEnd(job, shell, true));
  } });
  const run = h("section", { class: "panel stack" }, h("h2", { "data-focus": live ? "" : null }, t(live ? "training.live" : "training.last")), panel.node);
  return { node: h("div", { class: "stack" }, live ? [run, plan] : [run, plan]), leave: panel.leave };
}

export { post };
