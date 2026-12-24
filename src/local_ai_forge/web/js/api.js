// Calls to the local server. The opening link holds a ticket that works once, or the key itself. The key stays in this tab.
import { t, told } from "./i18n.js";

let key = null;
const listeners = new Set();
let reachable = true;

export async function takeKey() {
  const [, kind, value] = /[#&](key|ticket)=([\w-]+)/.exec(location.hash) || [];
  if (kind) history.replaceState(null, "", `${location.pathname}#/`);
  if (kind === "key") sessionStorage.setItem("forge-key", value);
  if (kind === "ticket") {
    const reply = await fetch("/api/v1/session", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ticket: value }) });
    if (reply.ok) sessionStorage.setItem("forge-key", (await reply.json()).key);
  }
  key = sessionStorage.getItem("forge-key");
  return Boolean(key);
}

export const onReachable = (listener) => listeners.add(listener);
function reach(value) {
  if (value !== reachable) { reachable = value; listeners.forEach((l) => l(value)); }
}

export class ApiError extends Error {
  constructor(status, item) {
    const text = told(item);
    super(text.message);
    Object.assign(this, { status, code: item.code, hint: text.hint, details: item.details });
  }
}

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

async function call(method, path, body, { file, raw, patience = 20000 } = {}) {
  const headers = { "X-Forge-Key": key || "" };
  if (method === "POST") headers["Content-Type"] = file ? "application/octet-stream" : "application/json";
  // Reading is safe to repeat: some antivirus filters hold a local reply for ever. An action is never sent twice.
  const attempts = method === "GET" || file ? 3 : 1;
  for (let attempt = 1; ; attempt += 1) {
    try {
      const signal = AbortSignal.timeout(file || raw ? 15000 : method === "POST" ? 120000 : patience / (attempts - attempt + 1));
      const reply = await fetch(`/api/v1/${path}`, { method, headers, signal, cache: "no-store", body: method === "POST" ? file || JSON.stringify(body || {}) : undefined });
      if (raw && reply.ok) { reach(true); return await reply.blob(); }
      const value = await reply.json();
      reach(true);
      if (!reply.ok) throw new ApiError(reply.status, value.error);
      return value;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (attempt >= attempts) {
        reach(false);
        throw new ApiError(0, { code: "server_silent", message: t("server.silent"), hint: t("server.silentHint") });
      }
      await pause(200 * attempt);
    }
  }
}

export const get = (path, options) => call("GET", path, null, options);
export const post = (path, body, options) => call("POST", path, body, options);

// Small pieces: some antivirus filters hold a large local request for ever. A piece names its place, so it can be repeated.
const PIECE = 2 ** 17;
export async function upload(path, file) {
  const name = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
  for (let offset = 0; offset < Math.max(1, file.size); offset += PIECE) await call("POST", `uploads/${name}?offset=${offset}`, null, { file: file.slice(offset, offset + PIECE) });
  return call("POST", `${path}${path.includes("?") ? "&" : "?"}upload=${name}`);
}

export async function save(path, name) {
  const { download, size, piece } = await call("POST", path);
  const parts = [];
  for (let offset = 0; offset < size; offset += piece) {
    const part = await call("GET", `downloads/${download}?offset=${offset}`, null, { raw: true });
    if (part.size !== Math.min(piece, size - offset)) throw new ApiError(0, { code: "download_incomplete", message: t("server.incomplete"), hint: t("server.again") });
    parts.push(part);
  }
  const url = URL.createObjectURL(new Blob(parts, { type: "application/zip" }));
  const anchor = document.createElement("a");
  Object.assign(anchor, { href: url, download: name });
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}
