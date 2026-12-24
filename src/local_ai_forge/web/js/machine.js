// What this computer has free right now. Measured again every five seconds while the page is visible.
import { get } from "./api.js";
import { button, h, swap } from "./dom.js";
import { bytes, t } from "./i18n.js";
import { installEnvironment } from "./consent.js";

function gauge(label, free, total) {
  const bar = h("i", {});
  bar.style.width = `${total ? (100 * (total - free)) / total : 0}%`;
  return h("div", { class: `gauge ${free / total < 0.15 ? "low" : ""}` },
    h("div", { class: "row spread" }, h("span", {}, label), h("strong", {}, bytes(free))),
    h("div", { class: "bar", "aria-hidden": "true" }, bar), h("div", { class: "muted small" }, t("machine.of", { total: bytes(total) })));
}

export function machinePanel(onActive) {
  const measures = h("div", { class: "stack" }), rooms = h("div", { class: "stack tight" }), age = h("p", { class: "muted small" }), place = h("span", {});
  const node = [h("section", { class: "panel stack", "aria-label": t("machine.title") }, h("h2", {}, t("machine.title")), measures, age),
    h("section", { class: "panel stack tight", "aria-label": t("environment.title") }, h("h2", {}, t("environment.title")), rooms)];
  let stopped = false, last = "";

  async function measure() {
    try {
      const [machine, view] = await Promise.all([get("machine"), get("overview")]);
      if (stopped) return;
      const { memory, disk, gpus, system } = machine;
      swap(measures,
        gpus.length ? gpus.map((g) => gauge(t("machine.card", { name: g.name.replace("NVIDIA GeForce ", "") }), g.free, g.total)) : h("p", { class: "muted" }, t("machine.noCard")),
        gauge(t("machine.memory"), memory.available, memory.total),
        system.os === "Windows" ? gauge(t("machine.commit"), memory.commit_available, memory.commit_total) : null,
        gauge(t("machine.disk"), disk.free, disk.total));
      age.textContent = t("machine.at", { time: new Date(machine.measured_at).toLocaleTimeString() });
      const key = JSON.stringify(view.environments);
      if (key !== last) {
        last = key;
        swap(rooms, view.environments.map((e) => h("div", { class: "stack tight" },
          h("div", { class: "row spread" }, h("span", {}, t(`environment.${e.name}`)), h("span", { class: e.ready ? "good" : "muted" }, t(e.ready ? "environment.ready" : `environment.${e.problem}`))),
          e.ready || (e.name === "cuda" && !gpus.length) ? null : button(t("environment.install", { size: bytes(e.download_bytes) }), () => installEnvironment(e), { kind: "small" }))));
      }
      place.textContent = t("foot.version", { version: view.version, home: view.home });
      onActive(view.active);
    } catch { /* the frame already says that the server is silent */ }
  }

  let timer = null;
  const loop = async () => { if (!document.hidden) await measure(); if (!stopped) timer = setTimeout(loop, 5000); };
  loop();
  return { node, place, stop: () => { stopped = true; clearTimeout(timer); } };
}
