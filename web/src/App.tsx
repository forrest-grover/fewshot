import { useCallback, useEffect, useRef, useState } from "react";
import { api, AUTH_EVENT, editsSettled, HttpError, SIGNED_IN_EVENT, type CompareReport, type EvalReport, type ModelInfo, type TaskDetail, type TaskSummary } from "./api";
import Evaluate from "./Evaluate";
import { prepareFor } from "./files";
import { things } from "./format";
import Dashboard from "./Dashboard";
import Examples from "./Examples";
import Inbox from "./Inbox";
import NewTask from "./NewTask";
import { taskUndoKey, topModal, typingAt } from "./keys";
import { usePredictResults } from "./predictResults";
import { Gate, Latest, stepToast, useByTask, type SetFor } from "./state";
import { useUploads, type Stopped, type UploadStop } from "./useUploads";
import Predict from "./Predict";
import Settings from "./Settings";
import Shortcuts from "./Shortcuts";
import SignIn from "./SignIn";
import { compareAfter, evalAfter, jobLost, type CompareRun, type EvalRun } from "./runs";
import { ErrorBox, JobPoller } from "./ui";
import { BATCH, batchLimits, isAbort, uploadSteps } from "./upload";

const TABS = ["examples", "inbox", "predict", "evaluate", "settings"] as const;
type Tab = (typeof TABS)[number];

/** decodeURIComponent, but malformed input (e.g. a stray "%") is kept as typed instead of throwing. */
function safeDecode(s: string): string {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

function parseHash(): { task: string | null; tab: Tab } {
  // Split before decoding, so an encoded "/" stays inside its segment.
  const [, name = "", tab = ""] = location.hash.slice(1).split("/").map(safeDecode);
  return { task: name || null, tab: (TABS as readonly string[]).includes(tab) ? (tab as Tab) : "examples" };
}
/** Whether ``a`` and ``b`` are the same task: by name and uid, since a task deleted and made again
 * under its name (elsewhere) starts its revisions again. */
const sameTask = (a: { name: string; uid: string }, b: { name: string; uid: string }) => a.name === b.name && a.uid === b.uid;
/** 404s saying something of the task is gone (rather than, say, a job lost when the server restarted). */
const TASK_GONE = new Set(["TASK_NOT_FOUND", "CLASS_NOT_FOUND", "EXAMPLE_NOT_FOUND"]);

const go = (task: string | null, tab: Tab = "examples") => {
  location.hash = task ? `/${encodeURIComponent(task)}/${tab}` : "";
};

export default function App() {
  const [route, setRoute] = useState(parseHash);
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [task, setTask] = useState<TaskDetail | null>(null);
  const [models, setModels] = useState<ModelInfo | null>(null);
  // The error shown; ``stops`` if it says only of uploads that stopped, which add to it (several
  // stopping at once each say theirs).
  const [shownError, setShownError] = useState<{ text: string; stops?: true } | null>(null);
  const error = shownError?.text ?? null;
  const setError = useCallback((text: string | null) => { setShownError(text === null ? null : { text }); }, []);
  const [loadFailed, setLoadFailed] = useState(false);
  const [signIn, setSignIn] = useState(false); // the server wants its token: the sign-in dialog is open
  const [authRequired, setAuthRequired] = useState(false); // the server has a token (so one can log out)
  const signedIn = useRef(false); // a request has worked: a sign-in after that is "again"
  // Uploads that stopped for want of a session, said once signed in again (an error said while
  // the sign-in dialog covers the page would go unseen).
  const [missed, setMissed] = useState<string[]>([]);
  const [urlFetch, setUrlFetch] = useState(false); // the server downloads image URLs
  const [limits, setLimits] = useState(BATCH); // upload batch sizes the server takes
  // A message for a few seconds. ``then`` offers the reverse of an undo or redo, while the task is
  // still ``task`` at revision ``rev`` (after another change it would undo something else).
  const [toast, setToast] = useState<{ text: string; then?: "undo" | "redo" | null; task?: string; uid?: string; rev?: number; key: number } | null>(null);
  const [menuOpen, setMenuOpen] = useState(false); // the task list, on narrow screens
  const [help, setHelp] = useState(false); // the keyboard shortcuts
  const currentTask = useRef(route.task); // read by responses that arrive after the user moved on
  // Prediction results live here so they survive switching tabs (they reset per task, by name and uid).
  const predictState = usePredictResults(route.task, task?.name === route.task ? task.uid : undefined);
  // Each task's last evaluation and comparison, and their running jobs, which are polled here
  // until they end, whatever is open, so a run can still be followed or cancelled after leaving it.
  const evals = useByTask<EvalRun>();
  const compares = useByTask<CompareRun>();

  const taskLoads = useRef(new Latest()).current;
  /** Fetch the open task again, e.g. after it was changed elsewhere (the CLI, another tab); a
   * response older than the task shown is ignored, unless ``fresh`` (after a 404: what is shown is
   * gone, whatever the revisions say). If it is gone, say so. */
  const reloadTask = useCallback((fresh = false) => {
    const name = currentTask.current;
    if (!name) return;
    const latest = taskLoads.begin();
    api.task(name).then((t) => {
      if (!latest() || currentTask.current !== name) return;
      setTask((cur) => (cur && !fresh && sameTask(cur, t) && cur.revision >= t.revision ? cur : t));
    }, (e: unknown) => {
      if (!latest() || currentTask.current !== name || !(e instanceof HttpError && e.status === 404)) return;
      setTask(null);
      setLoadFailed(true);
      setError(e.message);
    });
  }, [taskLoads, setError]);

  const run = useCallback(async <T,>(p: Promise<T>): Promise<T | undefined> => {
    const from = currentTask.current;
    try {
      return await p;
    } catch (e) {
      // An error from a task the user has since left would only confuse the one now shown, a
      // cancelled request was meant to stop, and one refused for want of a session opens the
      // sign-in dialog instead.
      if (currentTask.current !== from || isAbort(e) || (e instanceof HttpError && e.status === 401)) return undefined;
      // Labelled as a class that is gone (deleted elsewhere) whose name is close to one left: the
      // server takes it for a typo, but here it was picked from the classes shown. (Add class,
      // where the name is typed, asks about it before this.)
      if (e instanceof HttpError && e.code === "CLASS_NAME_NEAR_MISS") {
        reloadTask();
        setError(`There is no class “${e.label ?? ""}” any more: the task changed elsewhere and has been reloaded.`);
        return undefined;
      }
      setError(e instanceof Error ? e.message : String(e));
      // Refused (say, an example or class that is gone): the task may have changed elsewhere.
      if (e instanceof HttpError && [400, 404, 409, 412].includes(e.status)) {
        reloadTask(e.status === 404);
        if (e.status === 404 && e.code && TASK_GONE.has(e.code)) {
          setError(`${e.message}. The task changed elsewhere and has been reloaded.`);
        }
      }
      return undefined;
    }
  }, [reloadTask, setError]);
  /** What the server says about itself, and its tasks: at startup, and again after signing in. */
  const loadServer = useCallback(() => {
    void refreshTasks();
    void run(api.models()).then((m) => { if (m) setModels(m); });
    void api.health().then((h) => {
      setUrlFetch(h.url_fetch);
      setAuthRequired(h.auth_required);
      setLimits(batchLimits(h.max_request_bytes));
    }, () => { /* an old server: no URL fetching, default batches */ });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- refreshTasks and run are stable
  const taskLists = useRef(new Latest()).current;
  const refreshTasks = useCallback(async () => {
    const latest = taskLists.begin();
    const t = await run(api.tasks());
    if (t) signedIn.current = true;
    if (t && latest()) setTasks(t); // not an older list that arrived after a newer one
  }, [run, taskLists]);

  useEffect(() => {
    const auth = () => { setSignIn(true); };
    window.addEventListener(AUTH_EVENT, auth);
    return () => { window.removeEventListener(AUTH_EVENT, auth); };
  }, []);

  useEffect(() => {
    const on = () => { setRoute(parseHash()); };
    window.addEventListener("hashchange", on);
    loadServer();
    // Tasks made or changed elsewhere (the CLI, another tab) show up when the window comes back.
    const back = () => { if (document.visibilityState === "visible") void refreshTasks(); };
    window.addEventListener("focus", back);
    document.addEventListener("visibilitychange", back);
    return () => {
      window.removeEventListener("hashchange", on);
      window.removeEventListener("focus", back);
      document.removeEventListener("visibilitychange", back);
    };
  }, [refreshTasks, loadServer]);
  useEffect(() => { // "?" shows the keyboard shortcuts
    const on = (e: KeyboardEvent) => {
      if (e.key !== "?" || e.ctrlKey || e.metaKey || e.altKey) return;
      if (typingAt(e.target) || topModal()) return; // not over the image viewer or another dialog
      e.preventDefault();
      setHelp(true);
    };
    window.addEventListener("keydown", on);
    return () => { window.removeEventListener("keydown", on); };
  }, []);

  const [attempt, setAttempt] = useState(0); // loading the task again after signing in
  useEffect(() => {
    currentTask.current = route.task;
    setMenuOpen(false);
    setToast(null);
    setError(null);
    setTask(null);
    setLoadFailed(false);
    if (!route.task) return;
    const latest = taskLoads.begin(); // false once the user opens another task: a late response must not show
    api.task(route.task).then(
      (t) => { if (latest()) setTask(t); },
      (e: unknown) => {
        if (!latest()) return;
        setError(e instanceof Error ? e.message : String(e));
        setLoadFailed(true);
      },
    );
  }, [route.task, taskLoads, attempt, setError]);

  // The task list (fetched again whenever the window comes back, and after each change) shows
  // the open task changed elsewhere, gone, or made again (another uid): fetch it again.
  const listed = tasks.find((s) => s.name === task?.name);
  const listedRevision = tasks.length && task ? listed?.revision ?? -1 : null; // -1: not listed
  const listedUid = listed?.uid;
  useEffect(() => {
    if (!task || listedRevision === null) return;
    if (listedRevision === -1 || listedRevision > task.revision) reloadTask();
    else if (listedUid !== undefined && listedUid !== task.uid) reloadTask(true);
  }, [listedRevision, listedUid, task?.revision, task?.uid, reloadTask]); // eslint-disable-line react-hooks/exhaustive-deps -- only on these changes

  /** A background job of task ``name`` failed: say so if that task is open. */
  const jobFailed = (name: string, message: string) => { if (currentTask.current === name) setError(message); };

  const shownTask = useRef(task); // as last rendered, for ``updateTask``
  shownTask.current = task;
  const listedTasks = useRef(tasks);
  listedTasks.current = tasks;
  /** A setter for task ``name``'s value in ``by`` (its evaluation, or comparison) that does nothing
   * unless the task of that name is still the one with ``uid``, as far as is known: a reply to a
   * request made before the task was deleted and made again elsewhere must not land on the new
   * one's. (The view that sent it is gone by then, keyed by uid, so it can't tell.) */
  const setForTask = <V,>(by: { setFor: (name: string) => SetFor<V> }, name: string, uid: string): SetFor<V> => (f) => {
    const shown = shownTask.current;
    const now = shown?.name === name ? shown.uid : listedTasks.current.find((t) => t.name === name)?.uid;
    if (now === undefined || now === uid) by.setFor(name)(f);
  };
  /** Show a task returned by a mutation, unless it is for another task or older than what is shown.
   * ``created`` names the classes the change created (its ``created_classes``): one that was shown
   * had been deleted elsewhere, and labelling as it made it again, which is said (offering Undo)
   * rather than done silently. */
  const updateTask = (t: TaskDetail, created: readonly string[] = (t as { created_classes?: string[] }).created_classes ?? []) => {
    const shown = shownTask.current;
    const back = shown && t.name === currentTask.current && sameTask(shown, t)
      ? created.filter((c) => shown.classes.some((s) => s.name === c)) : [];
    if (back.length) {
      const one = back.length === 1;
      setToast({ text: `${one ? "Class" : "Classes"} ${back.map((c) => `“${c}”`).join(", ")} had been deleted elsewhere: this made ${one ? "it" : "them"} again`,
        then: t.can_undo ? "undo" : null, task: t.name, uid: t.uid, rev: t.revision, key: Date.now() });
    }
    if (t.name === currentTask.current) {
      // At once, too, for ``step``, which may read it before the next render.
      if (!(shown && sameTask(shown, t) && shown.revision > t.revision)) shownTask.current = t;
      setTask((cur) => (cur && sameTask(cur, t) && cur.revision > t.revision ? cur : t));
    }
    void refreshTasks();
  };

  /** An upload stopped part-way: say how much of it got in (of a task the user has left, too). */
  const uploadStopped = ({ task: name, added, total, error }: UploadStop) => {
    const sayStop = (t: string) => { setShownError((e) => ({ text: e?.stops ? `${e.text}. ${t}` : t, stops: true })); };
    const text = `Upload${name === currentTask.current ? "" : ` to ${name}`} stopped: ${String(added)} of ${String(total)} added`;
    if (error instanceof HttpError && error.status === 401) setMissed((m) => [...m, `${text}; add the other ${String(total - added)} again`]);
    else if (error instanceof HttpError && error.code === "CLASS_NAME_NEAR_MISS") {
      // Dropped on a class that is gone (deleted elsewhere), named close to one left: as in ``run``.
      const open = name === currentTask.current;
      if (open) reloadTask();
      sayStop(`There is no class “${error.label ?? ""}” any more: the task changed elsewhere${open ? " and has been reloaded" : ""}. ${text}`);
    } else if (error) sayStop(`${error.message}. ${text}`);
    else setToast({ text, key: Date.now() });
  };
  // Uploads live here so they go on while tabs are switched; opening another task stops them.
  // Images are scaled down before upload; audio goes as it is.
  const prepare = prepareFor(task?.media ?? "image");
  const exampleUploads = useUploads(route.task, { onTask: updateTask, onStop: uploadStopped, limits, prepare });
  const inboxUploads = useUploads(route.task, { onTask: updateTask, onStop: uploadStopped, limits, prepare });

  /** Undo or redo the task's last change, and say what it was in a toast that offers the reverse.
   * One step at a time: presses while one is in flight are ignored, so a double press or a held
   * key doesn't walk back several versions. Undo while images are being uploaded to the task
   * stops the uploads first (after their batches in flight, so none lands after the undo) and
   * then undoes all of them: every undo step on top that their batches made (uploads running at
   * once share an undo group, so these are usually one, but an inbox upload alongside example
   * uploads, or a rename meanwhile, makes more). A change made meanwhile (a relabel, say) is not
   * undone with them: undoing stops there and says how much of the upload is under it. If none
   * of the uploads had landed, nothing is undone. */
  const stepGate = useRef(new Gate()).current;
  /** An undo or redo ``p``, sent at the revision shown, that is refused (412) when the task changed
   * elsewhere since: then the step on top is not the one shown, so it is said that ``what`` (say,
   * "nothing was undone"), and ``run`` reloads the task. */
  const unlessChanged = <T,>(p: Promise<T>, what: string) => p.catch((e: unknown) => {
    if (e instanceof HttpError && e.status === 412) throw new HttpError(412, `The task changed elsewhere, so ${what}. It has been reloaded`, e.code);
    throw e;
  });
  const step = (which: "undo" | "redo") => stepGate.run(async () => {
    // A change to this task still in flight (a relabel, an inbox save) comes first: sent before
    // its answer, the step would go at a stale revision (refused as a change made elsewhere) or
    // undo the change before it. Changes made after the key press aren't waited for, and the step
    // is dropped if the user has moved to another task meanwhile.
    const name = currentTask.current;
    if (!name) return;
    const settled = await editsSettled(name);
    if (currentTask.current !== name || !shownTask.current) return;
    if (settled === "slow") {
      setError(`A change to ${name} is still being saved, so nothing was ${which === "undo" ? "undone" : "redone"}. Try again once it is done.`);
      return;
    }
    let shown = shownTask.current;
    if (settled === "failed") { // what is shown may be out of date: the refusal's reload may not have landed
      const fresh = await run(api.task(name));
      if (!fresh || currentTask.current !== name) return;
      updateTask(fresh);
      shown = fresh;
    }
    if (which === "undo" && (exampleUploads.busy || inboxUploads.busy)) {
      const [a, b] = await Promise.all([exampleUploads.stop(), inboxUploads.stop()]);
      const batches = new Map([...a, ...b]);
      if (currentTask.current !== shown.name) return;
      if (!batches.size) { setToast({ text: "Upload stopped. Nothing was added.", key: Date.now() }); return; }
      const fresh = await run(api.task(shown.name)); // with every batch that landed
      if (!fresh) return;
      updateTask(fresh);
      shown = fresh;
      await undoUploads(shown, batches);
      return;
    }
    if (!(which === "undo" ? shown.can_undo : shown.can_redo)) return;
    const t = await run(unlessChanged(which === "undo" ? api.undo(shown.name, shown.revision) : api.redo(shown.name, shown.revision),
      `nothing was ${which === "undo" ? "undone" : "redone"}`));
    if (!t) return;
    updateTask(t);
    const said = stepToast(which, t, which === "undo" ? shown.undo_label : shown.redo_label);
    setToast({ ...said, task: t.name, uid: t.uid, rev: t.revision, key: Date.now() });
  });
  /** Undo the steps on top of ``shown`` that the stopped uploads' ``batches`` made (see ``step``). */
  const undoUploads = async (shown: TaskDetail, batches: Stopped) => {
    const steps = uploadSteps(batches);
    let t = shown, undone = 0;
    const firstLabel = shown.undo_label;
    while (t.can_undo && t.undo_group && batches.has(t.undo_group)) {
      const next = await run(unlessChanged(api.undo(t.name, t.revision), undone ? "the rest of the upload wasn't undone" : "nothing was undone"));
      if (!next) break; // the error shows
      updateTask(next);
      t = next;
      undone++;
      if (currentTask.current !== t.name) return;
    }
    const left = steps - undone;
    const under = left > 0 ? ` ${left === steps ? "It is" : "The rest of it is"} under a change made meanwhile${t.undo_label ? ` (${t.undo_label})` : ""}: undo that to reach it.` : "";
    if (undone === 1) {
      const said = stepToast("undo", t, firstLabel);
      setToast({ ...said, text: `Stopped the upload. ${said.text}${under ? `.${under}` : ""}`, task: t.name, uid: t.uid, rev: t.revision, key: Date.now() });
    } else {
      // Redo would make only the last of several steps again: not offered.
      setToast({ text: `Stopped the upload.${undone ? ` Undid it (${String(undone)} steps).` : ""}${under}`, key: Date.now() });
    }
  };
  const undo = () => step("undo");
  // The toast goes after a few seconds, but not while the pointer is over it or focus is in it
  // (its button is being reached for); then a few seconds after it leaves. Kept by the toast's
  // key: one that goes under the pointer or with focus in it gets no leave or blur event.
  const [toastHeld, setToastHeld] = useState({ key: 0, hover: false, focus: false });
  const held = toastHeld.key === toast?.key && (toastHeld.hover || toastHeld.focus);
  const holdToast = (k: number, p: Partial<typeof toastHeld>) => {
    setToastHeld((h) => (h.key === k ? { ...h, ...p } : { key: k, hover: false, focus: false, ...p }));
  };
  const toastBox = useRef<HTMLDivElement>(null);
  const focusHeld = toastHeld.key === toast?.key && toastHeld.focus;
  useEffect(() => {
    if (!toast) return;
    if (focusHeld) {
      // A focused button that goes (the toast's Undo, once the task changed) takes the focus with
      // it, but React says no blur: see that it is still in the toast.
      const check = setInterval(() => {
        if (!toastBox.current?.contains(document.activeElement)) setToastHeld((h) => (h.key === toast.key ? { ...h, focus: false } : h));
      }, 1000);
      return () => { clearInterval(check); };
    }
    if (held) return;
    const timer = setTimeout(() => { setToast(null); }, 6000);
    return () => { clearTimeout(timer); };
  }, [toast, held, focusHeld]);
  /** Close the toast from one of its buttons: the focus, there, goes to the page rather than nowhere. */
  const closeToast = () => {
    setToast(null);
    document.querySelector<HTMLElement>("main")?.focus();
  };
  // Ctrl/Cmd+Z undoes the task's last change and Ctrl/Cmd+Shift+Z (or Ctrl+Y) redoes it, unless
  // typing in a field (where they undo the typing); see taskUndoKey.
  const stepRef = useRef(step);
  stepRef.current = step;
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const which = taskUndoKey(e);
      if (!which) return;
      e.preventDefault();
      if (!e.repeat) void stepRef.current(which); // a held key steps once
    };
    window.addEventListener("keydown", on);
    return () => { window.removeEventListener("keydown", on); };
  }, []);

  /** Signed in (again): close the dialog and fetch what failed meanwhile; everything shown stays. */
  const afterSignIn = () => {
    setSignIn(false);
    loadServer();
    if (task) reloadTask();
    else setAttempt((n) => n + 1);
    window.dispatchEvent(new Event(SIGNED_IN_EVENT));
    if (missed.length) { setError(`While you were signed out: ${missed.join(". ")}.`); setMissed([]); }
  };
  const logOut = () => {
    if ((exampleUploads.busy || inboxUploads.busy) && !confirm("An upload is still running. Log out and stop it?")) return;
    // A fresh page after it: nothing of the session is left on screen.
    const fresh = () => { location.hash = ""; location.reload(); };
    void api.logout().then(fresh, (e: unknown) => {
      // 401: the session had already ended, so there is nothing left to log out of.
      if (e instanceof HttpError && e.status === 401) fresh();
      else setError(e instanceof Error ? e.message : String(e));
    });
  };

  return (
    <div className="app">
      <aside className={`sidebar ${menuOpen ? "open" : ""}`}>
        <div className="row brand-row">
          <a className="brand" href="#">fewshot</a>
          <button className="ghost small menu-toggle" aria-expanded={menuOpen} aria-controls="task-list"
            onClick={() => { setMenuOpen((o) => !o); }}>
            {route.task ?? "Tasks"} ({tasks.length}) {menuOpen ? "▴" : "▾"}
          </button>
        </div>
        <nav id="task-list">
          {tasks.map((t) => (
            <a key={t.name} href={`#/${encodeURIComponent(t.name)}/examples`} className={route.task === t.name ? "active" : ""}>
              <span>{t.name}</span>
              <small>{t.n_classes} classes · {things(t.media, t.n_examples)}</small>
            </a>
          ))}
        </nav>
        <button className="secondary" onClick={() => { go(null); }}>New task</button>
        <button className="ghost small" onClick={() => { setHelp(true); }}>Shortcuts</button>
        {authRequired && <button className="ghost small" onClick={logOut}>Log out</button>}
      </aside>

      <main tabIndex={-1}>
        <ErrorBox error={error} onClose={() => { setError(null); }} />
        {!route.task && <Dashboard tasks={tasks} />}
        {!route.task && <NewTask models={models} run={run} onCreated={(t) => { void refreshTasks(); go(t.name); }} />}
        {route.task && !task && (loadFailed
          ? <p className="muted">Couldn't load {route.task}. <a href="#">Back to tasks</a></p>
          : <p className="muted">Loading…</p>)}
        {task && (
          <>
            <header className="task-head">
              <h1>{task.name}</h1>
              <span className="muted">
                {models?.embedders.find((e) => e.spec === task.embedder)?.label ?? task.embedder} · {task.classifier}
              </span>
              <span className="spacer" />
              <button className="ghost small" disabled={!task.can_undo && !exampleUploads.busy && !inboxUploads.busy} onClick={() => { void undo(); }}
                title={exampleUploads.busy || inboxUploads.busy ? "Stop the upload and undo it (Ctrl+Z)" : `Undo ${task.undo_label || "the last change"} (Ctrl+Z)`}
                onMouseEnter={() => { reloadTask(); }} onFocus={() => { reloadTask(); }}>Undo</button>
              <button className="ghost small" disabled={!task.can_redo} onClick={() => { void step("redo"); }}
                title={`Redo ${task.redo_label || "the last undone change"} (Ctrl+Shift+Z)`} onMouseEnter={() => { reloadTask(); }} onFocus={() => { reloadTask(); }}>Redo</button>
            </header>
            <div className="tabs" role="tablist" aria-label="Task views" onKeyDown={(e) => {
              // Arrow keys, Home and End move between tabs (the WAI-ARIA tabs pattern). From the tab
              // focused, not the one open: keys pressed fast come before the hash change opens it.
              const at = TABS.findIndex((t) => (e.target as HTMLElement).id === `tab-${t}`);
              const i = at < 0 ? TABS.indexOf(route.tab) : at;
              const moves: Record<string, number> = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: TABS.length - 1 };
              if (!(e.key in moves)) return;
              const j = moves[e.key];
              e.preventDefault();
              const next = TABS[(j + TABS.length) % TABS.length];
              go(task.name, next);
              document.getElementById(`tab-${next}`)?.focus();
            }}>
              {TABS.map((t) => (
                <button
                  key={t}
                  id={`tab-${t}`}
                  role="tab"
                  aria-selected={route.tab === t}
                  aria-controls="tab-panel"
                  tabIndex={route.tab === t ? 0 : -1}
                  className={route.tab === t ? "tab active" : "tab"}
                  onClick={() => { go(task.name, t); }}
                >
                  {t[0].toUpperCase() + t.slice(1)}{t === "inbox" && task.inbox_count ? ` (${String(task.inbox_count)})` : ""}
                </button>
              ))}
            </div>
            <div id="tab-panel" role="tabpanel" aria-labelledby={`tab-${route.tab}`}>
              {route.tab === "examples" && <Examples task={task} setTask={updateTask} run={run} uploads={exampleUploads} />}
              {route.tab === "inbox" && <Inbox task={task} setTask={updateTask} run={run} uploads={inboxUploads} />}
              {route.tab === "predict" && <Predict task={task} setTask={updateTask} run={run} state={predictState} urlFetch={urlFetch} limits={limits} />}
              {route.tab === "evaluate" && <Evaluate key={`${task.name}\u0000${task.uid}`} task={task} setTask={updateTask} run={run}
                state={evals.map[task.name] ?? null} setState={setForTask(evals, task.name, task.uid)}
                models={models} compare={compares.map[task.name] ?? null} setCompare={setForTask(compares, task.name, task.uid)} />}
              {route.tab === "settings" && (
                <Settings task={task} models={models} setTask={updateTask} run={run} onDeleted={() => { evals.setFor(task.name)(null); compares.setFor(task.name)(null); void refreshTasks(); go(null); }}
                  onDuplicated={(t) => { void refreshTasks(); go(t.name); }}
                  onRenaming={(done) => { exampleUploads.renaming(done); inboxUploads.renaming(done); }}
                  onRenamed={(t) => {
                    // Results, and uploads in progress, move with the task to its new name.
                    predictState.rename(t.name);
                    exampleUploads.rename(t.name);
                    inboxUploads.rename(t.name);
                    evals.rename(task.name, t.name);
                    compares.rename(task.name, t.name);
                    void refreshTasks();
                    go(t.name, "settings");
                  }} />
              )}
            </div>
          </>
        )}
      </main>
      {Object.entries(evals.map).map(([name, r]) => r?.job && (
        <JobPoller<EvalReport> key={r.job.id} id={r.job.id}
          onJob={(j) => { evals.setFor(name)((s) => evalAfter(s, j)); if (j.status === "failed") jobFailed(name, `Evaluation failed: ${j.error ?? "unknown error"}`); }}
          onError={(e) => { const id = r.job?.id ?? ""; evals.setFor(name)((s) => jobLost(s, id)); jobFailed(name, e.message); }} />
      ))}
      {Object.entries(compares.map).map(([name, r]) => r?.job && (
        <JobPoller<CompareReport> key={r.job.id} id={r.job.id}
          onJob={(j) => { compares.setFor(name)((s) => compareAfter(s, j)); if (j.status === "failed") jobFailed(name, `Comparison failed: ${j.error ?? "unknown error"}`); }}
          onError={(e) => { const id = r.job?.id ?? ""; compares.setFor(name)((s) => jobLost(s, id)); jobFailed(name, e.message); }} />
      ))}
      {help && <Shortcuts onClose={() => { setHelp(false); }} />}
      {signIn && <SignIn again={signedIn.current} onSignedIn={afterSignIn} />}
      {/* Always there, so screen readers that only announce changes to a live region they already
          know of read each toast. */}
      <div className="toast-region" role="status">
        {toast && (
          <div className="toast" key={toast.key} ref={toastBox}
            onMouseEnter={() => { holdToast(toast.key, { hover: true }); }}
            onMouseLeave={() => { holdToast(toast.key, { hover: false }); }}
            onFocus={() => { holdToast(toast.key, { focus: true }); }}
            onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) holdToast(toast.key, { focus: false }); }}>
            <span>{toast.text}</span>
            {toast.then && task && task.name === toast.task && task.uid === toast.uid && task.revision === toast.rev && (
              <button className="small secondary" onClick={() => { const then = toast.then; closeToast(); if (then) void step(then); }}>
                {toast.then === "redo" ? "Redo" : "Undo"}
              </button>
            )}
            <button className="ghost small" aria-label="Dismiss" onClick={closeToast}>×</button>
          </div>
        )}
      </div>
    </div>
  );
}
