import { get } from "../api.js";
import { facts, h, link, swap } from "../dom.js";
import { number, t } from "../i18n.js";
import { errorNote, jobPanel } from "../job.js";
import { plate } from "./home.js";
import { reportView } from "./stage-evaluation.js";
import { jobTable } from "./stage-project.js";
import { trainingEnd } from "./stage-training.js";

async function result(job, shell) {
  if (job.error && job.state !== "cancelled" && job.kind !== "train") return errorNote(job.error);
  if (job.kind === "train") return [job.error && job.state !== "cancelled" ? errorNote(job.error) : null, await trainingEnd(job, shell, false)];
  if (job.state !== "succeeded") return null;
  if (job.kind === "evaluate") return reportView(await get(`jobs/${job.id}/report`));
  if (job.kind === "make_micro") return [facts([[t("model.parameters"), number(job.result.parameters)]]), h("div", { class: "row" }, link(t("activity.toModels"), "#/models", "button main"))];
  if (job.kind === "fetch_model") return h("div", { class: "row" }, link(t("activity.toModels"), "#/models", "button main"));
  if (job.kind === "create_env") return [facts(Object.entries(job.result.probe.versions)), h("p", { class: "note good" }, t("environment.done")), h("div", { class: "row" }, link(t("menu.projects"), "#/", "button main"))];
  if (job.kind === "rehearse") return h("p", { class: "note good" }, t("rehearsal.done"));
  return h("p", { class: "note good" }, t("export.isVerified"));
}

export async function activity([id], shell) {
  if (!id) {
    const { jobs } = await get("jobs");
    return { title: t("menu.activity"), node: h("div", {}, h("div", { class: "title" }, h("div", {}, h("h1", {}, t("menu.activity")), h("p", { class: "lead" }, t("activity.lead")))), h("section", { class: "panel" }, jobs.length ? jobTable(jobs, t("menu.activity")) : h("p", { class: "muted" }, t("history.none")))) };
  }
  const { job } = await get(`jobs/${id}?after=999999999`);
  const panel = jobPanel(id, { onDone: async (done, box) => { const made = await result(done, shell); if (made) swap(box, made); } });
  const back = job.project_id ? link(t("activity.toProject"), `#/project/${job.project_id}`, "button quiet") : link(t("activity.all"), "#/activity", "button quiet");
  return { title: t(`job.${job.kind}`), leave: panel.leave, node: h("div", { class: "stack" }, h("div", { class: "title" }, h("h1", {}, t(`job.${job.kind}`)), job.spec.evidence ? plate(job.spec.evidence) : null), h("section", { class: "panel" }, panel.node), h("div", { class: "row" }, back)) };
}
