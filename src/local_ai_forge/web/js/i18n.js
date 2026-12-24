// English and French. English messages of the server are shown as they are; French ones are looked up by their code.
import { bytesOf } from "./units.js";

const words = {};
let language = "en";

export const lang = () => language;
export const LANGUAGES = [["en", "English"], ["fr", "Français"]];

async function load(name) {
  if (words[name]) return;
  const reply = await fetch(`/locales/${name}.json`);
  words[name] = await reply.json();
}

export async function setLanguage(name) {
  language = words[name] || LANGUAGES.some(([k]) => k === name) ? name : "en";
  await Promise.all([load("en"), load(language)]);
  document.documentElement.lang = language;
  try { localStorage.setItem("forge-language", language); } catch { /* private window */ }
}

export function initialLanguage() {
  let saved = null;
  try { saved = localStorage.getItem("forge-language"); } catch { /* private window */ }
  return saved || (navigator.language || "en").slice(0, 2);
}

const find = (name, key) => key.split(".").reduce((node, part) => (node && typeof node === "object" ? node[part] : undefined), words[name]);
const put = (text, params) => text.replace(/\{(\w+)\}/g, (all, name) => (params && params[name] !== undefined && params[name] !== null ? params[name] : all));

export const has = (key) => typeof find(language, key) === "string";

export function t(key, params) {
  let text = find(language, key) ?? find("en", key);
  if (text && typeof text === "object") text = text[new Intl.PluralRules(language).select(params?.count ?? 0)] ?? text.other; // {one, other}
  if (typeof text !== "string") return key;
  return put(text, params);
}

// Messages written by the application itself: {code, message, hint, details or params}
export function told(item, group = "errors") {
  const exact = item.params?.problem && find(language, `problems.${item.params.problem}`); // the reason is more useful than "this model does not suit"
  const known = language === "en" ? null : exact || (find(language, `${group}.${item.code}`) ?? (item.level && find(language, `${group}.${item.code}_${item.level}`)));
  if (!known) return { message: item.message || item.code, hint: item.hint || "" };
  const raw = { ...(item.details && typeof item.details === "object" ? item.details : {}), ...item.params };
  const params = Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, typeof v === "number" ? (v > 1e6 ? bytesOf(v, language) : v.toLocaleString(language)) : v]));
  const [message, hint = ""] = Array.isArray(known) ? known : [known];
  return { message: put(message, params), hint: put(hint, params) };
}

// --- numbers, always with the habits of the language ---------------------------------------------------

export const number = (value, digits = 0) => (value === null || value === undefined ? "–" : value.toLocaleString(language, { minimumFractionDigits: digits, maximumFractionDigits: digits }));
export const compact = (value) => value.toLocaleString(language, { notation: "compact", maximumSignificantDigits: 3 });
export const bytes = (value) => (value === null || value === undefined ? "–" : bytesOf(value, language));
export const percent = (value, digits = 1) => (value === null || value === undefined ? "–" : value.toLocaleString(language, { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits }));
export const points = (value) => (value === null || value === undefined ? "–" : t("unit.points", { value: (100 * value).toLocaleString(language, { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: "exceptZero" }) }));

export function seconds(value) {
  if (value === null || value === undefined) return "–";
  if (value < 0.1) return `${number(value * 1000, 2)} ms`;
  if (value < 90) return `${number(value, value < 10 ? 2 : 0)} s`;
  const minutes = Math.round(value / 60);
  return minutes < 90 ? `${number(minutes)} min` : `${number(Math.floor(minutes / 60))} h ${String(minutes % 60).padStart(2, "0")}`;
}

export const when = (text) => (text ? new Date(text).toLocaleString(language, { dateStyle: "medium", timeStyle: "short" }) : "–");
