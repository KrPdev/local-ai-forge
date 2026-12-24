import { get, post } from "../api.js";
import { erase } from "../consent.js";
import { button, field, h, table, toast } from "../dom.js";
import { points, seconds, t, when } from "../i18n.js";

export function outcome(job) {
  if (job.state !== "succeeded") return h("span", { class: `state ${job.state === "failed" ? "failed" : "attention"}` }, t(`state.${job.state}`));
  if (job.verdict) return h("span", {}, t(`verdict.${job.verdict}`), job.difference === null ? null : ` (${points(job.difference)})`);
  if (job.loss) return t("history.loss", { first: job.loss.first.toFixed(3), last: job.loss.last.toFixed(3) });
  return t("state.succeeded");
}

export function jobTable(jobs, caption) {
  return table([t("history.job"), t("history.settings"), t("history.outcome"), { value: t("history.time"), num: true }], jobs.map((j) => [
    h("div", {}, h("a", { href: `#/activity/${j.id}` }, t(`job.${j.kind}`)), h("div", { class: "muted small" }, when(j.created_at))),
    j.recipe ? t("history.recipe", { rank: j.recipe.rank, rate: j.recipe.learning_rate, epochs: j.recipe.epochs }) : j.model || "–",
    outcome(j), { value: j.finished_at && j.started_at ? seconds((new Date(j.finished_at) - new Date(j.started_at)) / 1000) : "–", num: true }]), caption);
}

export async function projectStage(project, _stage, { go, draw }) {
  const { jobs } = await get(`projects/${project.id}/history`);
  const name = field({ label: t("project.name"), value: project.name, maxLength: 120 });
  const goal = field({ label: t("project.goal"), help: t("project.goalHelp"), value: project.goal, type: "area", maxLength: 2000 });
  return h("div", { class: "stack" },
    h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, t("project.title")), h("div", { class: "stack prose" }, name, goal),
      h("div", { class: "row" },
        button(t("action.save"), async () => { await post(`projects/${project.id}/rename`, { name: name.input.value, goal: goal.input.value, revision: project.revision }); toast(t("action.saved")); await draw(); }, { kind: "main" }),
        button(t("project.copy"), async () => go(`project/${(await post(`projects/${project.id}/duplicate`)).id}/project`)),
        button(t("erase.start"), async () => { if (await erase("project", project.id)) go(""); }, { kind: "stop" }))),
    h("section", { class: "panel stack" }, h("h2", {}, t("history.title")), h("p", { class: "lead" }, t("history.lead")),
      jobs.length ? jobTable(jobs, t("history.title")) : h("p", { class: "muted" }, t("history.none"))));
}
