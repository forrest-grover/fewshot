import type { components } from "./api-schema";

// Response and body types come from the server's OpenAPI schema (src/api-schema.ts, regenerated
// with `npm run gen:api`), so they can't drift from it unnoticed.
type S = components["schemas"];
export type TaskSummary = S["TaskSummary"];
export type LastEvaluation = S["LastEvaluation"];
/** A class; ``reject_below`` is its own threshold, overriding the task's. */
export type ClassInfo = S["ClassOut"];
export type Example = S["ExampleOut"];
/** A task; ``undo_label`` and ``redo_label`` say what undo and redo would do, e.g. "delete 3 examples". */
export type TaskDetail = S["TaskDetail"];
/** ``scores`` are highest first; ``labels`` is every class the image matches (label first unless
 * rejected); ``evidence`` the most similar labelled examples, if asked for; ``error`` is set when
 * the image could not be read (``top_label``, ``confidence`` and ``similarity`` are then null, the
 * lists empty); ``revision`` the task version used. */
export type Prediction = S["PredictionOut"];
/** An example's prediction by a classifier fitted without it. */
export type HeldOut = S["HeldOutPrediction"];
export type EvalReport = S["EvalReport"];
/** One embedder's cross-validation on a task, or why it couldn't be used. */
export type CompareResult = S["CompareResult"];
export type CompareReport = S["CompareReport"];
/** An inbox image; ``prediction`` and ``margin`` are null while the task has no classes. */
export type InboxEntry = S["InboxEntry"];
export type InboxPage = S["InboxPage"];
export type InboxAdded = S["InboxAdded"];
export type InboxSort = "uncertain" | "confident" | "novel" | "added";
export type DuplicatePair = S["DuplicatePair"];
export type Health = S["Health"];
/** An upload that couldn't be used: its file name (or URL, when known) and why. */
export type FileError = S["FileError"];
/** Uploads are deduplicated by content: ``added`` lists the examples new to the task,
 * ``unchanged`` those already in this class, and ``moved`` those that were examples of another
 * class and were moved to this one. */
export type AddResult = S["AddResult"];
export type ModelInfo = S["ModelsOut"];
/** PATCH /api/tasks/{name}, a JSON Merge Patch: every field is optional, and null clears
 * reject_below, reject_below_zero_shot or temperature (the clear_* flags are deprecated). */
export type TaskSettings = Partial<Omit<S["TaskSettings"], "clear_reject" | "clear_reject_zero_shot" | "clear_temperature">>;
export type JobStatus = S["JobOut"]["status"];

/** Whether a job is still working (a cancelled one runs until its next progress step). */
export const jobActive = (j: { status: JobStatus }): boolean => j.status === "running" || j.status === "cancelling";
/** A background job whose ``result`` (once done) is a ``T``. */
export type Job<T> = Omit<S["JobOut"], "status" | "result"> & { status: JobStatus; result: T | null };

/** Fired on window when a request is refused for want of the server's token. */
export const AUTH_EVENT = "fewshot:auth-required";
/** Fired on window once signed in again, so what such a refusal left unloaded is fetched again. */
export const SIGNED_IN_EVENT = "fewshot:signed-in";

/** An error the server answers (application/problem+json; see docs/api.md#errors). */
export type Problem = S["Problem"];

/** A failed request: its status, the problem's ``detail`` as the message and its ``code`` (such as
 * TASK_NOT_FOUND or CLASS_NAME_NEAR_MISS), when the server gave one,
 * for an upload refused as a whole (400 NO_IMAGES_ADDED), why each file was (``fileErrors``), and
 * the closest existing names it gave (``similarTo``, e.g. the class a near-miss name is close to). */
export class HttpError extends Error {
  constructor(readonly status: number, message: string, readonly code?: string,
    readonly fileErrors: { file: string | null; error: string }[] = [], readonly similarTo: string[] = [],
    readonly label?: string) { super(message); }
}

/** Edits sent (or queued) and not answered yet, with the name of the task each changes: JSON
 * requests other than GET under ``/api/tasks/{name}`` (uploads, and reads such as predict, are
 * left out). ``editsSettled`` waits for them. */
const edits = new Map<Promise<unknown>, string>();
const NOT_EDITS = /\/(predict(\/urls)?|evaluate(\/jobs)?|compare\/jobs)(\?|$)/;
const taskIn = (url: string) => {
  const m = /^\/api\/tasks\/([^/?]+)/.exec(url);
  return m ? decodeURIComponent(m[1]) : null;
};

/** Counts ``p`` as an edit of task ``task`` until it settles (an edit queued before it is sent). */
export function trackEdit(task: string, p: Promise<unknown>): void {
  edits.set(p, task);
  const done = () => { edits.delete(p); };
  p.then(done, done);
}

/** Waits for the edits of task ``task`` made so far, not for later ones, nor for more than ``ms``:
 * "done", "failed" when one was refused (what is shown of the task may be out of date), or "slow".
 * A turn passes after them, so their answers can be shown. */
export async function editsSettled(task: string, ms = 10_000): Promise<"done" | "failed" | "slow"> {
  const pending = [...edits].filter(([, t]) => t === task).map(([p]) => p);
  if (!pending.length) return "done";
  let timer: ReturnType<typeof setTimeout> | undefined;
  const slow = new Promise<"slow">((r) => { timer = setTimeout(() => { r("slow"); }, ms); });
  const all = Promise.allSettled(pending).then((rs) => (rs.some((r) => r.status === "rejected") ? "failed" as const : "done" as const));
  const out = await Promise.race([all, slow]);
  clearTimeout(timer);
  await new Promise((r) => setTimeout(r));
  return out;
}

function req<T>(method: string, url: string, body?: unknown, signal?: AbortSignal, headers: Record<string, string> = {}): Promise<T> {
  const task = method !== "GET" && !(body instanceof FormData) && !NOT_EDITS.test(url) ? taskIn(url) : null;
  // An edit isn't held back for long: a stale one landing minutes later could undo a newer change.
  const p = send<T>(method, url, body, signal, headers, task === null ? LOADING_TRIES : EDIT_LOADING_TRIES);
  if (task !== null) trackEdit(task, p);
  return p;
}

/** How many times a request answered 503 MODEL_LOADING is sent again. */
export const LOADING_TRIES = 60; // some ten minutes, for a first download or a big first fit
/** ... and an edit of a task (a settings change waiting for its model): about as long as an undo
 * waits for it (``editsSettled``). */
export const EDIT_LOADING_TRIES = 1;

/** Waits ``ms``, or throws as soon as ``signal`` aborts (as ``fetch`` would). */
function pause(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(signal.reason as Error); return; }
    const stop = () => { clearTimeout(timer); reject(signal?.reason as Error); };
    const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, ms);
    signal?.addEventListener("abort", stop, { once: true });
  });
}

async function send<T>(method: string, url: string, body: unknown, signal: AbortSignal | undefined, headers: Record<string, string>,
  loadingTries: number): Promise<T> {
  const init: RequestInit = { method, signal };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    headers = { ...headers, "Content-Type": "application/json" };
  }
  if (Object.keys(headers).length) init.headers = headers;
  let r = await fetch(url, init);
  // 503 MODEL_LOADING: the model the request needs is still loading (a first download, say), and
  // nothing was done. Sent again when the server says, a few times, before it counts as failed.
  for (let tries = 0; r.status === 503 && tries < loadingTries; tries++) {
    const code = ((await r.clone().json().catch(() => null)) as { code?: unknown } | null)?.code;
    if (code !== "MODEL_LOADING") break;
    const wait = Number(r.headers.get("Retry-After") ?? "5");
    await pause(1000 * (Number.isFinite(wait) ? Math.min(Math.max(wait, 1), 30) : 5), signal);
    r = await fetch(url, init);
  }
  if (r.status === 401 && url !== "/api/login") {
    // The server wants its token: the App shows the sign-in form.
    window.dispatchEvent(new Event(AUTH_EVENT));
    throw new HttpError(401, "Not signed in");
  }
  if (!r.ok) {
    // HTTP/2 has no reason phrase: then the status alone.
    let msg = r.statusText ? `${String(r.status)} ${r.statusText}` : `HTTP ${String(r.status)}`;
    let code: string | undefined;
    let fileErrors: { file: string | null; error: string }[] = [];
    let similarTo: string[] = [];
    let label: string | undefined; // the class name concerned, if any
    try {
      // Error bodies are problems ({code, detail, ...}, detail one line); anything else (a
      // proxy's page) falls back to the status line.
      const body = (await r.json()) as (Partial<Problem> & { errors?: unknown }) | null;
      if (typeof body?.detail === "string") msg = body.detail;
      code = body?.code;
      if (Array.isArray(body?.similar_to)) similarTo = body.similar_to;
      if (typeof body?.label === "string") label = body.label;
      // An upload's per-file reasons ({file, error}); a 422's ``errors`` are of another shape.
      if (Array.isArray(body?.errors)) {
        fileErrors = (body.errors as { file?: unknown; error?: unknown }[])
          .filter((x) => typeof x.error === "string")
          .map((x) => ({ file: typeof x.file === "string" ? x.file : null, error: x.error as string }));
      }
    } catch { /* not JSON */ }
    throw new HttpError(r.status, msg, code, fileErrors, similarTo, label);
  }
  // The server's response schemas are mirrored by the interfaces above; this is the one untyped boundary.
  return r.status === 204 ? (undefined as T) : ((await r.json()) as T);
}

const t = (name: string) => `/api/tasks/${encodeURIComponent(name)}`;
/** An example of task ``n``, by id (encoded, like every name or id put in a path). */
const ex = (n: string, id: string) => `${t(n)}/examples/${encodeURIComponent(id)}`;
/** The multipart fields of upload ``B`` besides its files (``undo_group``: uploads with the same
 * one become one undo step). */
type UploadFields<B> = Omit<B, "files">;
const files = (fs: File[], extra: Partial<Record<string, string | null>> = {}) => {
  const fd = new FormData();
  fs.forEach((f) => { fd.append("files", f); });
  Object.entries(extra).forEach(([k, v]) => { if (v != null) fd.append(k, v); });
  return fd;
};

/** The If-Match header for a change made only if the task is still at revision ``rev``: its ETag. */
const ifMatch = (rev: number) => ({ "If-Match": `"${String(rev)}"` });

export const api = {
  models: () => req<ModelInfo>("GET", "/api/models"),
  tasks: () => req<TaskSummary[]>("GET", "/api/tasks"),
  task: (n: string) => req<TaskDetail>("GET", t(n)),
  // An undefined embedder is left out of the body, so the server uses its default.
  createTask: (name: string, embedder: string | undefined, classifier: string) =>
    req<TaskDetail>("POST", "/api/tasks", { name, embedder, classifier }),
  updateTask: (n: string, s: TaskSettings) => req<TaskDetail>("PATCH", t(n), s),
  deleteTask: (n: string) => req<undefined>("DELETE", t(n)),
  /** Add class ``name``; one close to an existing class's (422 CLASS_NAME_NEAR_MISS) only with
   * ``newClass``. Without ``description`` an existing class of that name is left as it is (with
   * one, its description is replaced). */
  addClass: (n: string, name: string, description?: string, newClass = false) =>
    req<TaskDetail>("POST", `${t(n)}/classes`, { name, ...(description === undefined ? {} : { description }), ...(newClass ? { new_class: true } : {}) }),
  patchClass: (n: string, c: string, p: { name?: string; description?: string }) =>
    req<TaskDetail>("PATCH", `${t(n)}/classes/${encodeURIComponent(c)}`, p),
  describe: (n: string, template: string, overwrite: boolean) =>
    req<TaskDetail>("POST", `${t(n)}/describe`, { template, overwrite }),
  deleteClass: (n: string, c: string) => req<TaskDetail>("DELETE", `${t(n)}/classes/${encodeURIComponent(c)}`),
  /** Add ``fs`` to class ``label``; uploads given the same ``undoGroup`` are undone as one step. */
  addExamples: (n: string, label: string, fs: File[], signal?: AbortSignal, undoGroup?: string) =>
    req<AddResult>("POST", `${t(n)}/examples`,
      files(fs, { label, undo_group: undoGroup } satisfies Partial<UploadFields<S["Body_add_examples"]>>), signal),
  addExampleUrls: (n: string, label: string, urls: string[]) => req<AddResult>("POST", `${t(n)}/examples/urls`, { label, urls }),
  relabel: (n: string, id: string, label: string) => req<TaskDetail>("PATCH", ex(n, id), { label }),
  annotate: (n: string, id: string, p: { tags?: string[]; note?: string }) => req<TaskDetail>("PATCH", ex(n, id), p),
  tagMany: (n: string, ids: string[], add_tags: string[], remove_tags: string[] = []) =>
    req<TaskDetail>("PATCH", `${t(n)}/examples`, { ids, add_tags, remove_tags }),
  deleteExample: (n: string, id: string) => req<TaskDetail>("DELETE", ex(n, id)),
  /** Learn example ``id`` from ``region`` ([left, top, right, bottom], shares of the image), or with null from all of it. */
  setRegion: (n: string, id: string, region: number[] | null) =>
    region ? req<TaskDetail>("PUT", `${ex(n, id)}/region`, { region }) : req<TaskDetail>("DELETE", `${ex(n, id)}/region`),
  relabelMany: (n: string, ids: string[], label: string) => req<TaskDetail>("PATCH", `${t(n)}/examples`, { ids, label }),
  deleteExamples: (n: string, ids: string[]) => req<TaskDetail>("POST", `${t(n)}/examples/delete`, { ids }),
  predict: (n: string, fs: File[], signal?: AbortSignal) =>
    req<Prediction[]>("POST", `${t(n)}/predict?evidence=3`, files(fs), signal),
  predictUrls: (n: string, urls: string[]) => req<Prediction[]>("POST", `${t(n)}/predict/urls?evidence=3`, { urls }),
  duplicates: (n: string, threshold: number) => req<DuplicatePair[]>("GET", `${t(n)}/duplicates?threshold=${String(threshold)}`),
  /** Undo task ``n``'s last change, only if the task is still at revision ``rev`` (else 412
   * PRECONDITION_FAILED: it changed elsewhere, and its last change is not the one seen). */
  undo: (n: string, rev: number) => req<TaskDetail>("POST", `${t(n)}/undo`, undefined, undefined, ifMatch(rev)),
  /** Redo task ``n``'s last undone change, only if the task is still at revision ``rev`` (as undo). */
  redo: (n: string, rev: number) => req<TaskDetail>("POST", `${t(n)}/redo`, undefined, undefined, ifMatch(rev)),
  rename: (n: string, name: string) => req<TaskDetail>("POST", `${t(n)}/rename`, { name }),
  duplicate: (n: string, name: string, examples: boolean) => req<TaskDetail>("POST", `${t(n)}/duplicate`, { name, examples }),
  exportUrl: (n: string) => `${t(n)}/export`,
  importTask: (file: File, name?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    return req<TaskDetail>("POST", "/api/tasks/import", fd);
  },
  health: () => req<Health>("GET", "/api/health"),
  inbox: (n: string, sort: InboxSort, offset = 0, limit = 1000, signal?: AbortSignal) =>
    req<InboxPage>("GET", `${t(n)}/inbox?sort=${encodeURIComponent(sort)}&offset=${String(offset)}&limit=${String(limit)}`, undefined, signal),
  addToInbox: (n: string, fs: File[], signal?: AbortSignal, undoGroup?: string) =>
    req<InboxAdded>("POST", `${t(n)}/inbox`, files(fs, { undo_group: undoGroup } satisfies UploadFields<S["Body_add_to_inbox"]>), signal),
  acceptInbox: (n: string, labels: Record<string, string>) => req<TaskDetail>("POST", `${t(n)}/inbox/accept`, { labels }),
  dismissInbox: (n: string, ids: string[]) => req<TaskDetail>("POST", `${t(n)}/inbox/dismiss`, { ids }),
  evaluate: (n: string) => req<EvalReport>("POST", `${t(n)}/evaluate`),
  startEvaluation: (n: string) => req<Job<EvalReport>>("POST", `${t(n)}/evaluate/jobs`),
  startComparison: (n: string, embedders: string[]) => req<Job<CompareReport>>("POST", `${t(n)}/compare/jobs`, { embedders }),
  setClassThresholds: (n: string, thresholds: Record<string, number | null>) =>
    req<TaskDetail>("PUT", `${t(n)}/class-thresholds`, { thresholds }),
  job: <T>(id: string) => req<Job<T>>("GET", `/api/jobs/${encodeURIComponent(id)}`),
  cancelJob: (id: string) => req<Job<unknown>>("DELETE", `/api/jobs/${encodeURIComponent(id)}`),
  login: (token: string) => req<undefined>("POST", "/api/login", { token }),
  /** End the session (its cookie stops working, here and in every other tab). */
  logout: () => req<undefined>("POST", "/api/logout"),
  /** An example's image; with ``size``, a JPEG scaled down to fit in that many pixels. */
  imageUrl: (n: string, id: string, size?: number) =>
    `${ex(n, id)}/image` + (size ? `?size=${String(size)}` : ""),
  /** A PNG spectrogram of audio example ``id``: time left to right over the whole clip; with
   * ``size``, a thumbnail at most that wide and half as tall. */
  spectrogramUrl: (n: string, id: string, size?: number) => `${ex(n, id)}/spectrogram${size ? `?size=${String(size)}` : ""}`,
};
