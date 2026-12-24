// Follow one job: what it is doing, what it measured, how to stop it, why it failed.
import { get, post } from "./api.js";
import { button, dialog, facts, h, mark, report, swap } from "./dom.js";
import { bytes, number, seconds, t, told, when } from "./i18n.js";
import { lossChart } from "./charts.js";

export const FINAL = new Set(["succeeded", "failed", "cancelled", "interrupted"]);
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

export function follow(id, listener) {
  let after = 0, stopped = false;
  (async () => {
    while (!stopped) {
      try {
        const { job, events } = await get(`jobs/${id}?after=${after}`);
        if (stopped) return;
        if (events.length) after = events.at(-1).seq;
        listener(job, events);
        if (FINAL.has(job.state)) return;
      } catch (error) {
        if (error.status) { report(error); return; } // when the server is silent, keep trying: the job may well be running
      }
      await pause(document.hidden ? 4000 : 700);
    }
  })();
  return () => { stopped = true; };
}

export function errorNote(error) {
  const said = told(error);
  return h("div", { class: "note bad", role: "alert" }, h("strong", {}, said.message), said.hint ? h("p", {}, said.hint) : null);
}

export function journal(id) {
  const box = h("pre", { class: "journal", tabIndex: 0, "aria-label": t("job.journal") });
  return h("details", { ontoggle: async (e) => { if (e.target.open) { box.textContent = (await get(`jobs/${id}/log`)).log || t("job.journalEmpty"); box.scrollTop = box.scrollHeight; } } }, h("summary", {}, t("job.journal")), box);
}

const elapsed = (job) => (job.started_at ? (new Date(job.finished_at || Date.now()) - new Date(job.started_at)) / 1000 : null);

export function jobPanel(id, { onDone, onJob } = {}) {
  const state = h("p", { role: "status", "aria-live": "polite" }), bar = h("i", {}), track = h("div", { class: "gauge" }, h("div", { class: "bar", role: "progressbar", "aria-valuemin": 0 }, bar));
  const numbers = h("div", {}), notes = h("ul", { class: "marks" }), after = h("div", { class: "stack" }), actions = h("div", { class: "row" });
  const chart = lossChart();
  chart.hidden = true;
  const node = h("div", { class: "stack" }, state, track, numbers, chart, notes, actions, after, journal(id));
  const stop = button(t("job.stop"), async () => {
    const why = kind === "train" ? "job.stopTraining" : kind === "fetch_model" ? "job.stopDownload" : "job.stopOther"; // only a training can be resumed
    const answer = await dialog(t("job.stopTitle"), h("p", {}, t(why)), [[t("job.stop"), "soft", "stop"], [t("job.stopNow"), "force"], [t("action.back"), null]]);
    if (answer) await post(`jobs/${id}/cancel`, { force: answer === "force" });
  }, { kind: "stop" });
  let training = false, last = null, live = true, kind = null;

  const leave = follow(id, (job, events) => {
    kind = job.kind;
    training ||= job.kind === "train" && events.some((e) => e.loss !== undefined);
    chart.hidden = !training;
    const beat = job.heartbeat || {}, final = FINAL.has(job.state);
    if (training) { chart.expect(beat.total_steps || job.result?.steps); chart.add(events); }
    for (const e of events) {
      if (e.type === "metric") last = e;
      if (e.type === "warning") { const said = told({ ...e, params: e }, "warnings"); notes.append(mark("warning", said.message)); }
      if (e.type === "checkpoint") notes.querySelector("[data-saved]")?.remove(), notes.append(Object.assign(mark("ok", t("job.checkpoint", { step: number(e.step) })), { dataset: undefined })), notes.lastChild.setAttribute("data-saved", "");
    }
    const phase = final ? t(`state.${job.state}`) : job.state === "queued" ? t("job.queued") : job.state === "cancel_requested" ? t(kind === "train" ? "job.stoppingTraining" : "job.stopping") : t(`phase.${beat.phase || "starting"}`);
    state.textContent = phase;
    const total = beat.total_steps, step = beat.step || 0;
    track.hidden = final || !total;
    bar.style.width = `${total ? (100 * step) / total : 0}%`;
    track.firstChild.setAttribute("aria-valuenow", step);
    track.firstChild.setAttribute("aria-valuemax", total || 0);
    track.firstChild.setAttribute("aria-label", phase);
    const speed = job.kind === "train" && last?.step > 1 && beat.phase === "training" ? elapsed(job) : null;
    swap(numbers, facts([
      total && !final ? [t("job.progress"), job.kind === "fetch_model" ? `${bytes(step)} / ${bytes(total)}` : `${number(step)} / ${number(total)}`] : null,
      [t("job.elapsed"), seconds(elapsed(job))],
      last?.loss !== undefined && !final ? [t("chart.loss"), number(last.loss, 4)] : null,
      last?.accelerator_reserved ? [t("job.cardUsed"), bytes(last.accelerator_reserved)] : null,
      speed ? [t("job.started"), when(job.started_at)] : null]));
    swap(actions, final || job.state === "cancel_requested" ? null : stop);
    onJob?.(job);
    if (final && live) {
      live = false;
      swap(after, job.error ? errorNote(job.error) : null, job.result?.warning ? h("p", { class: "note warn" }, job.result.warning) : null);
      onDone?.(job, after);
    }
  });
  return { node, leave };
}
