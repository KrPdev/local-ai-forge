// Nothing heavy starts without the exact cost on screen and a clear yes.
import { post } from "./api.js";
import { check, dialog, facts, h, mark, toast } from "./dom.js";
import { bytes, number, t, told } from "./i18n.js";

const open = (job) => { location.hash = `#/activity/${job.id}`; };

export async function installEnvironment(environment) {
  const body = h("div", { class: "stack" }, h("p", {}, t(`environment.${environment.name}Why`)), facts([
    [t("consent.download"), bytes(environment.download_bytes)], [t("consent.disk"), t("consent.about", { size: bytes(environment.disk_bytes) })],
    [t("consent.from"), "pypi.org, download.pytorch.org"], [t("consent.packages"), t("consent.pinned", { count: environment.packages })]]), h("p", { class: "muted" }, t("environment.isolated")));
  if (await dialog(t(`environment.${environment.name}Title`), body, [[t("consent.start", { size: bytes(environment.download_bytes) }), true, "main"], [t("action.cancel"), null]])) {
    open(await post(`environments/${environment.name}/install`, { accept: environment.download_bytes }));
  }
}

export async function downloadModel(entry) {
  const body = h("div", { class: "stack" }, facts([
    [t("consent.download"), bytes(entry.download_bytes)], [t("consent.from"), "huggingface.co"], [t("model.revision"), h("span", { class: "hash" }, entry.revision)],
    [t("model.license"), entry.license], [t("model.parameters"), number(entry.parameters)]]), h("p", { class: "muted" }, t("model.verified")));
  if (await dialog(t("model.downloadTitle", { name: entry.repo }), body, [[t("consent.start", { size: bytes(entry.download_bytes) }), true, "main"], [t("action.cancel"), null]])) {
    open(await post("models/download", { slug: entry.slug, accept: entry.download_bytes }));
  }
}

// The server answers a first request with what would go, and erases only when that identifier is sent back.
export async function erase(kind, id) {
  try {
    await post(`${kind}s/${id}/delete`);
  } catch (error) {
    if (error.code !== "confirm_delete") throw error;
    const found = error.details;
    const body = h("div", { class: "stack" }, h("p", {}, t(`erase.${kind}`)), facts([[t("erase.name"), found.name], [t("erase.jobs"), number(found.jobs)], [t("erase.files"), bytes(found.bytes)]]), h("p", { class: "note warn" }, t("erase.final")));
    if (!await dialog(t("erase.title"), body, [[t("erase.go"), true, "stop"], [t("action.cancel"), null]])) return false;
    await post(`${kind}s/${id}/delete`, { accept: found.accept });
    toast(t("erase.done", { name: found.name }));
  }
  return true;
}

// The server refuses with the measured budget; the same action is sent again only with the value that was read here.
export async function withBudget(path, body = {}) {
  try {
    return await post(path, body);
  } catch (error) {
    if (error.code !== "confirm_budget") throw error;
    const found = error.details, points = found.checks.filter((c) => c.level !== "ok");
    let agreed = false;
    const text = h("div", { class: "stack" }, h("p", {}, t(points.length ? "consent.warnings" : "consent.real")),
      points.length ? h("ul", { class: "marks" }, points.map((c) => { const said = told(c, "checks"); return mark(c.level, said.message, said.hint); })) : null,
      check(t("consent.read"), (value) => { agreed = value; }));
    const answer = await dialog(t("consent.title"), text, [[t("consent.go"), () => agreed, "main"], [t("action.cancel"), null]]);
    if (answer === null) return null;
    if (!answer) { error.message = t("consent.notRead"); error.hint = t("consent.nothing"); throw error; }
    return post(path, { ...body, accept: found.accept });
  }
}
