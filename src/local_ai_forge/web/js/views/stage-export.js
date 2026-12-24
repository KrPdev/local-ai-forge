import { get, post, save } from "../api.js";
import { erase } from "../consent.js";
import { button, facts, h, mark, toast } from "../dom.js";
import { bytes, number, t, when } from "../i18n.js";
import { errorNote, jobPanel } from "../job.js";

const FILES = ["adapter_model.safetensors", "adapter_config.json", "manifest.json", "evaluation.json", "samples.json", "README.md", "LICENSES.md"];

export function exportCard(e, { draw, go }, detail) {
  const proof = detail?.manifest?.verification;
  const good = e.status === "verified";
  return h("div", { class: "stack" },
    h("ul", { class: "marks" }, mark(good ? "ok" : e.status === "failed" ? "error" : "warning", good ? t("export.verified", { identical: proof?.identical, of: proof?.of }) : t(e.reason ? `export.${e.reason}` : `export.${e.status}`), good ? t("export.verifiedWhy") : null), e.origin === "imported" ? mark("warning", t("export.theirScores"), t("export.theirScoresWhy")) : null),
    e.error ? errorNote(e.error) : null,
    detail ? facts([[t("export.made"), when(e.created_at)], [t("export.origin"), t(`export.${e.origin}`)], [t("export.manifest"), h("span", { class: "hash" }, e.manifest_sha256 || "–")],
      detail.manifest ? [t("export.base"), h("span", {}, detail.manifest.base_model.repo || detail.manifest.base_model.name, h("div", { class: "hash" }, detail.manifest.base_model.revision || detail.manifest.base_model.fingerprint))] : null,
      detail.manifest ? [t("export.result"), detail.manifest.evaluation ? t(`verdict.${detail.manifest.evaluation.verdict}`) : t("export.notEvaluated")] : null,
      e.bytes ? [t("export.size"), bytes(e.bytes)] : null]) : null,
    h("div", { class: "row" }, good ? button(t("export.download"), async () => { await save(`exports/${e.id}/pack`, `${e.name.replace(/[^\w-]+/g, "-").toLowerCase()}.zip`); toast(t("export.downloaded")); }, { kind: "main" }) : null,
      e.status === "checking" ? null : button(t("export.check"), async () => { await post(`exports/${e.id}/verify`); await draw(); }),
      e.status === "checking" ? null : button(t("erase.start"), async () => { if (await erase("export", e.id)) go("exports"); }, { kind: "stop" })));
}

export async function exportStage(project, stage, shell) {
  const training = project.stages.find((x) => x.key === "training"), evaluation = project.stages.find((x) => x.key === "evaluation");
  const start = button(t(stage.export_id ? "export.again" : "export.start"), async () => { await post(`jobs/${training.job_id}/export`); await shell.draw(); }, { kind: stage.state === "done" ? "" : "main", disabled: training.state !== "done" });
  const intro = h("section", { class: "panel stack" }, h("h2", { "data-focus": stage.export_id ? null : "" }, t("export.title")), h("p", { class: "lead" }, t("export.lead")),
    training.state !== "done" ? h("p", { class: "note warn" }, t("export.trainingFirst")) : evaluation.state !== "done" ? h("p", { class: "note warn" }, t("export.evaluationFirst")) : null,
    h("details", {}, h("summary", {}, t("export.contents")), h("dl", { class: "facts" }, FILES.map((f) => [h("dt", { class: "hash" }, f), h("dd", {}, t(`export.file_${f.split(".")[0]}`))]))),
    h("p", { class: "note" }, t("export.private")), h("p", { class: "note" }, t("export.unsupported")), h("div", { class: "row" }, start));
  if (!stage.export_id) return intro;
  let panel = null, body;
  if (stage.state === "running") {
    panel = jobPanel(stage.job_id, { onDone: () => shell.draw() });
    body = panel.node;
  } else {
    const detail = await get(`exports/${stage.export_id}`);
    body = exportCard(detail, shell, detail);
  }
  return { node: h("div", { class: "stack" }, h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, t(stage.state === "running" ? "export.live" : "export.last")), stage.state === "stale" ? h("p", { class: "note warn" }, t("export.stale")) : null, body), intro), leave: panel?.leave };
}

export { number };
