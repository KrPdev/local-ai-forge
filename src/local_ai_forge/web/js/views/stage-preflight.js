// The recipe, the criteria, and an honest comparison between what is needed and what is free.
import { get, post } from "../api.js";
import { need } from "../charts.js";
import { installEnvironment, withBudget } from "../consent.js";
import { button, check, facts, field, h, mark, segments, select, table, toast } from "../dom.js";
import { bytes, number, percent, seconds, t, told, when } from "../i18n.js";

const GROUPS = [["learning", ["rank", "alpha", "learning_rate", "epochs", "max_steps", "targets", "dropout", "weight_decay", "warmup_steps", "max_grad_norm"]],
  ["memory", ["method", "precision", "context", "micro_batch", "accumulation", "gradient_checkpointing"]], ["safety", ["save_every", "keep_checkpoints", "eval_every", "max_minutes", "seed"]]];
const SHARES = ["minimum_gain", "prompt_margin", "schema_valid_min", "false_proof_max", "ood_drop_max", "retention_drop_max"];

function recipeForm(project, rules, save) {
  const toy = project.evidence === "simulation", recipe = { ...project.config.recipe }, inputs = {};
  const control = (key) => {
    const rule = rules.limits[key] || {}, label = t(`recipe.${key}`), help = t(`recipe.${key}Help`);
    if (rule.type === "choice") return (inputs[key] = select({ label, help, value: recipe[key], options: rule.choices.map((c) => [c, t(`recipe.${key}_${c.replace("+", "_")}`)]), onchange: (e) => { recipe[key] = e.target.value; } }));
    if (rule.type === "flag") return h("div", { class: "field" }, h("span", { class: "legend" }, label), check(help, (v) => { recipe[key] = v; }, recipe[key]));
    return (inputs[key] = field({ label, help, value: String(recipe[key]), inputMode: "decimal", oninput: (e) => { const v = Number(e.target.value.replace(",", ".")); recipe[key] = e.target.value.trim() && Number.isFinite(v) ? v : e.target.value; } }));
  };
  const groups = toy ? [["learning", ["rank", "alpha", "learning_rate", "epochs", "seed"]]] : GROUPS;
  const submit = async () => {
    try { await save({ recipe }); } catch (error) {
      const wrong = inputs[error.details?.field];
      if (!wrong?.refuse) throw error;
      wrong.closest("details").open = true;
      wrong.refuse(error.message);
    }
  };
  return h("div", { class: "stack" },
    toy ? h("p", { class: "lead" }, t("recipe.toy")) : segments(t("recipe.profile"), project.config.profile, [["conservative", t("recipe.conservative")], ["balanced", t("recipe.balanced")], ["custom", t("recipe.custom")]], (v) => (v === "custom" ? null : save({ profile: v }))),
    h("p", {}, t("training.plan", { rank: recipe.rank, rate: recipe.learning_rate, epochs: recipe.epochs })),
    h("details", { open: project.config.profile === "custom" }, h("summary", {}, t("recipe.change")), h("div", { class: "stack" },
      groups.map(([name, keys]) => h("div", { class: "stack tight" }, h("h3", {}, t(`recipe.group_${name}`)), h("div", { class: "fields" }, keys.map(control)))),
      h("div", { class: "row" }, button(t("recipe.save"), submit)))));
}

function criteriaForm(project, save) {
  const contract = { ...project.config.contract }, inputs = {};
  return h("details", {}, h("summary", {}, t("criteria.title")), h("div", { class: "stack" }, h("p", { class: "lead" }, t("criteria.why")),
    contract.scorer === "text.v1" ? select({ label: t("criteria.primary"), help: t("criteria.primaryHelp"), value: contract.primary, options: ["correct", "overlap"].map((k) => [k, t(`criteria.primary_${k}`)]), onchange: (e) => { contract.primary = e.target.value; } }) : null,
    h("div", { class: "fields" }, SHARES.filter((k) => contract[k] !== null).map((key) => (inputs[key] = field({ label: t(`criteria.${key}`), help: t(`criteria.${key}Help`), value: String(+(100 * contract[key]).toFixed(2)), inputMode: "decimal",
      oninput: (e) => { const v = Number(e.target.value.replace(",", ".")); contract[key] = Number.isFinite(v) && e.target.value.trim() ? v / 100 : e.target.value; } })))),
    h("div", { class: "row" }, button(t("criteria.save"), async () => { try { await save({ contract }); } catch (error) { const wrong = inputs[error.details?.field]; if (!wrong) throw error; wrong.refuse(error.message); } }))));
}

function measured(found, environments) {
  const parts = ["accelerator", "memory", "commit", "disk"].filter((k) => found.budget[k]);
  const missing = found.checks.some((c) => c.code === "environment" && c.level === "error") ? environments.find((e) => e.name === (found.machine.gpus.length ? "cuda" : "cpu")) : null;
  const items = (found.budget.accelerator || found.budget.memory)?.estimated.items;
  return h("div", { class: "stack" },
    h("p", { class: "verdict-line" }, h("strong", { class: { ready: "good", ready_with_warnings: "warn-text", blocked: "bad" }[found.verdict] }, t(`preflight.${found.verdict}`)), ` ${t("preflight.at", { time: when(found.at) })}`),
    h("ul", { class: "marks" }, found.checks.map((c) => { const said = told(c, "checks"); return mark(c.level, said.message, said.hint); })),
    missing ? h("div", { class: "row" }, button(t("environment.install", { size: bytes(missing.download_bytes) }), () => installEnvironment(missing), { kind: "main" }), missing.name === "cuda" ? button(t("environment.cpuInstead"), () => installEnvironment(environments.find((e) => e.name === "cpu"))) : null) : null,
    parts.length ? h("div", {}, h("p", { class: "legend-row" }, h("span", {}, h("i", { class: "key free" }), t("budget.keyFree")), h("span", {}, h("i", { class: "key range" }), t("budget.keyRange")), h("span", {}, h("i", { class: "key tick" }), t("budget.keyTick"))),
      parts.map((k) => need(t(`budget.${k}`), found.budget[k].estimated, found.budget[k].measured_free, bytes))) : null,
    items ? h("details", {}, h("summary", {}, t("budget.items")), table([t("budget.item"), { value: t("budget.estimate"), num: true }], items.map((i) => [t(`budget.item_${i.key}`), { value: bytes(i.bytes), num: true }]), t("budget.items")), h("p", { class: "muted small" }, t("budget.itemsNote"))) : null);
}

function rehearsal(project, found, go) {
  if (project.evidence === "simulation") return null;
  const r = found.rehearsal;
  const run = button(t(r ? "rehearsal.again" : "rehearsal.start"), async () => { const job = await withBudget(`projects/${project.id}/rehearse`); if (job) go(`activity/${job.id}`); });
  const peak = r?.memory?.peak || {};
  return h("section", { class: "panel stack" }, h("h2", {}, t("rehearsal.title")), h("p", { class: "lead" }, t("rehearsal.why")),
    r ? facts([[t("rehearsal.speed"), seconds(r.seconds_per_step)], [t("rehearsal.duration"), t("rehearsal.durationValue", { time: seconds(r.training_seconds), steps: number(r.planned_steps) })],
      peak.accelerator_reserved ? [t("rehearsal.card"), bytes(peak.accelerator_reserved)] : null, [t("rehearsal.memory"), bytes(peak.peak_rss)], [t("rehearsal.commit"), bytes(peak.peak_commit)], [t("rehearsal.device"), `${r.device}, ${r.precision}`], [t("rehearsal.at"), when(r.at)]]) : h("p", { class: "muted" }, t("rehearsal.none")),
    found.verdict === "blocked" ? null : h("div", { class: "row" }, run));
}

export async function preflightStage(project, _stage, { go, draw }) {
  const [rules, { environments }] = await Promise.all([get("recipes"), get("environments")]);
  const save = async (changes) => { await post(`projects/${project.id}/settings`, { changes, revision: project.revision }); toast(t("action.saved")); await draw(); };
  const found = project.preflight;
  const measure = button(t(found ? "preflight.again" : "preflight.start"), async () => { await post(`projects/${project.id}/preflight`); await draw(); }, { kind: found?.current && found.verdict !== "blocked" ? "" : "main" });
  return h("div", { class: "stack" },
    h("section", { class: "panel stack" }, h("h2", { "data-focus": "" }, t("preflight.title")), h("p", { class: "lead" }, t("preflight.lead")), found && !found.current ? h("p", { class: "note warn" }, t("preflight.old")) : null,
      found ? measured(found, environments) : null, h("div", { class: "row" }, measure, found?.current && found.verdict !== "blocked" ? button(t("preflight.toTraining"), () => go(`project/${project.id}/training`), { kind: "main" }) : null)),
    found?.current ? rehearsal(project, found, go) : null,
    h("section", { class: "panel stack" }, h("h2", {}, t("recipe.title")), h("p", { class: "lead" }, t("recipe.lead")), recipeForm(project, rules, save), project.config.contract ? criteriaForm(project, save) : null));
}

export { percent };
