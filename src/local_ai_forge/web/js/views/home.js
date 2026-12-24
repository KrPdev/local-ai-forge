import { get, post } from "../api.js";
import { button, h } from "../dom.js";
import { t } from "../i18n.js";
import { punches } from "../punch.js";
import { askNewProject } from "../main.js";

export const plate = (evidence) => (evidence ? h("span", { class: `plate ${evidence}` }, t(`evidence.${evidence}`)) : h("span", { class: "muted" }, t("evidence.none")));

export async function home(_rest, { go }) {
  const { projects } = await get("overview");
  const demo = () => button(t("home.demo"), async () => go(`project/${(await post("demo")).id}`), { kind: projects.length ? "" : "main" });
  const fresh = button(t("home.new"), askNewProject, { kind: projects.length ? "main" : "" });
  const node = projects.length
    ? h("div", {}, h("div", { class: "title" }, h("div", {}, h("h1", {}, t("menu.projects")), h("p", { class: "lead" }, t("home.lead")))),
      h("ul", { class: "projects" }, projects.map((p) => h("li", { class: "panel" },
        h("div", { class: "about" }, h("h2", {}, h("a", { href: `#/project/${p.id}` }, p.name)), p.goal ? h("p", { class: "muted small" }, p.goal) : null),
        h("div", { class: "stack tight" }, punches(p.stages), h("p", { class: "small" }, p.verdict ? t(`verdict.${p.verdict}`) : p.next ? t("home.next", { stage: t(`stage.${p.next}`) }) : null)),
        plate(p.evidence)))),
      h("div", { class: "row" }, fresh, demo()))
    : h("div", { class: "empty" }, h("h1", {}, t("home.emptyTitle")), h("p", { class: "lead" }, t("home.emptyWhy")),
      punches(["project", "dataset", "model", "preflight", "training", "evaluation", "export"].map((key) => ({ key, state: "todo" }))),
      h("p", { class: "prose" }, t("home.emptyDemo")), h("div", { class: "row" }, demo(), fresh));
  return { title: t("menu.projects"), node };
}
