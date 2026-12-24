// The frame of the application: address, menu, machine panel. Views are loaded once and drawn on demand.
import { get, onReachable, post, takeKey } from "./api.js";
import { button, dialog, h, link, report, swap } from "./dom.js";
import { LANGUAGES, initialLanguage, lang, setLanguage, t } from "./i18n.js";
import { machinePanel } from "./machine.js";
import { activity } from "./views/activity.js";
import { data } from "./views/data.js";
import { exportsPage } from "./views/exports.js";
import { home } from "./views/home.js";
import { models } from "./views/models.js";
import { project } from "./views/project.js";

const VIEWS = { "": home, project, data, models, exports: exportsPage, activity };
const MENU = [["", "menu.projects"], ["data", "menu.data"], ["models", "menu.models"], ["exports", "menu.exports"], ["activity", "menu.activity"]];
const app = document.getElementById("app");
let current = null, drawn = 0, busy = null;

export const go = (path) => { location.hash = `#/${path}`; };

// --- theme ---------------------------------------------------------------------------------------

function theme(value) {
  const chosen = value || localStorage.getItem("forge-theme") || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = chosen;
  if (value) localStorage.setItem("forge-theme", value);
  return chosen;
}

// --- frame ------------------------------------------------------------------------------------------

const main = h("main", { id: "main", tabIndex: -1 }), side = h("aside", { class: "side" }), top = h("header", { class: "top" }), foot = h("footer", { class: "foot" });
const lost = h("div", { class: "note bad", role: "alert", hidden: true });
let machine = null;

function menu(section) {
  const other = LANGUAGES.find(([key]) => key !== lang());
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  swap(top,
    h("a", { class: "brand", href: "#/" }, h("img", { src: "/icon.svg", alt: "" }), "Local AI Forge"),
    h("nav", { "aria-label": t("menu.label") }, h("ul", {}, MENU.map(([key, name]) => h("li", {}, h("a", { href: `#/${key}`, "aria-current": key === section || (key === "" && section === "project") ? "page" : null }, t(name)))))),
    h("div", { class: "tools" }, busy,
      h("button", { type: "button", class: "button quiet", lang: other[0], onclick: async () => { await setLanguage(other[0]); frame(); draw(); } }, other[1]),
      h("button", { type: "button", class: "button quiet", onclick: () => { theme(next); menu(section); } }, t(`theme.${next}`))));
}

function frame() {
  machine?.stop();
  machine = machinePanel((active) => {
    const job = active.find((j) => j.kind !== "queued");
    busy = job ? h("a", { class: "running", href: `#/activity/${job.id}` }, t(`job.${job.kind}`)) : null;
    menu(current?.section ?? "");
  });
  swap(side, machine.node);
  swap(foot, h("span", {}, t("foot.local")), h("span", {}, t("foot.telemetry")), machine.place);
  swap(lost, h("strong", {}, t("server.silent")), " ", t("server.silentHint"));
  swap(app, h("a", { class: "skip", href: "#main", onclick: (e) => { e.preventDefault(); main.focus(); } }, t("menu.skip")), top, h("div", { class: "frame" }, main, side), foot);
}

export async function draw() {
  const turn = (drawn += 1);
  const [section = "", ...rest] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  const view = VIEWS[section];
  current?.leave?.();
  const same = current?.section === section && current?.rest?.[0] === rest[0];
  current = { section, rest };
  menu(section);
  if (!view) {
    document.title = `${t("page.missing")}, Local AI Forge`;
    return swap(main, h("div", { class: "empty" }, h("h1", {}, t("page.missing")), link(t("page.back"), "#/")));
  }
  try {
    const made = await view(rest, { go, draw });
    if (turn !== drawn) { made.leave?.(); return undefined; }
    current.leave = made.leave;
    document.title = `${made.title}, Local AI Forge`;
    swap(main, lost, made.node);
    if (!same) window.scrollTo(0, 0);
    const focus = main.querySelector(same ? "[data-focus]" : "h1") || main.querySelector("h1");
    if (drawn > 1 && focus) { focus.tabIndex = -1; focus.focus({ preventScroll: same }); }
  } catch (error) {
    if (turn !== drawn) return undefined;
    swap(main, error.code === "server_silent" ? null : lost, h("div", { class: "empty" }, h("h1", {}, error.message), error.hint ? h("p", {}, error.hint) : null, button(t("page.retry"), draw), link(t("page.back"), "#/")));
    if (!error.code) report(error);
  }
  return undefined;
}

// --- start ------------------------------------------------------------------------------------------------

async function start() {
  const keyed = await takeKey();
  theme();
  await setLanguage(initialLanguage());
  if (!keyed) {
    swap(app, h("main", { class: "frame" }, h("div", { class: "empty" }, h("h1", {}, t("key.title")), h("p", {}, t("key.why")), h("p", {}, t("key.how")))));
    return;
  }
  onReachable((ok) => { lost.hidden = ok; });
  addEventListener("hashchange", draw);
  frame();
  await draw();
}

export async function askNewProject() {
  const name = h("input", { class: "input", id: "new-name", maxLength: 120, autofocus: true }), goal = h("textarea", { class: "input", id: "new-goal", maxLength: 2000 });
  const body = h("div", { class: "stack" }, h("div", { class: "field" }, h("label", { htmlFor: "new-name" }, t("project.name")), name),
    h("div", { class: "field" }, h("label", { htmlFor: "new-goal" }, t("project.goal")), goal, h("div", { class: "help" }, t("project.goalHelp"))));
  const answer = await dialog(t("home.new"), body, [[t("home.create"), () => ({ name: name.value, goal: goal.value }), "main"], [t("action.cancel"), null]]);
  if (answer) go(`project/${(await post("projects", answer)).id}`);
}

start().catch(async (error) => { await get("overview").catch(() => null); report(error); });
