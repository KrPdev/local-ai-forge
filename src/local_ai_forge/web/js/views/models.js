import { h } from "../dom.js";
import { t } from "../i18n.js";
import { modelShelf } from "../shelf.js";

export async function models() {
  return { title: t("menu.models"), node: h("div", {}, h("div", { class: "title" }, h("div", {}, h("h1", {}, t("menu.models")), h("p", { class: "lead" }, t("model.lead")))), await modelShelf()) };
}
