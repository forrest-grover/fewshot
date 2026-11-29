import { useMemo, useRef, useState } from "react";
import { api, type Prediction, type TaskDetail } from "./api";
import { downloadCsv } from "./csv";
import { prepareFor, skipLine, usePasteImages } from "./files";
import { REJECT_HELP, sim, SIM_HELP, things } from "./format";
import { useShortcuts } from "./keys";
import { usePredictResults, type Item, type Results } from "./predictResults";
import { useMissingClasses } from "./state";
import { AudioClip, Bar, ClassSelect, DropZone } from "./ui";
import { BATCH, progressText, sendInBatches, type BatchLimits } from "./upload";

type ResultsState = ReturnType<typeof usePredictResults>;

interface Props {
  task: TaskDetail; setTask: (t: TaskDetail, created?: readonly string[]) => void; run: <T>(p: Promise<T>) => Promise<T | undefined>;
  state: ResultsState; urlFetch: boolean; limits?: BatchLimits; // batch sizes the server takes
}

let nextKey = 0;

/** The http(s) URLs in text separated by whitespace. */
const urlsIn = (text: string) => text.split(/\s+/).filter((u) => /^https?:\/\/\S+/i.test(u));

/** A result's image (or for audio, a play button). One classified from a URL has no local copy,
 * and the page's content policy keeps it from loading files from other sites (which would also
 * tell them who looks), so it shows the URL's host instead. */
function Preview({ it, audio }: { it: Item; audio: boolean }) {
  if (it.file) return audio ? <div className="audio-preview"><AudioClip src={it.url} name={it.name} compact /></div> : <img src={it.url} alt={it.name} />;
  let host = it.url;
  try { host = new URL(it.url).host; } catch { /* shown as given */ }
  return (
    <div className="url-preview" title={it.url} role="img" aria-label={it.name}>
      <span>{audio ? "Linked audio" : "Linked image"}</span><span>{host}</span>
    </div>
  );
}

export default function Predict({ task, setTask, run, state, urlFetch, limits = BATCH }: Props) {
  const [urlText, setUrlText] = useState("");
  const { setResults, urls } = state;
  // Results for another task (e.g. a classify that finished after switching) are never shown.
  const results = state.results.task === task.name ? state.results : { items: [], batch: null, current: null };
  const { items } = results;
  const busy = results.batch !== null;
  const update = (f: (r: Results) => Results) => {
    setResults((r) => (r.task === task.name ? f(r) : r));
  };
  /** Start a classification; its results go to ``finish`` with the token returned. */
  const begin = () => {
    const batch = nextKey++;
    update((r) => ({ ...r, batch }));
    return batch;
  };
  /** Change the results a classification started on, unless another task was opened since (which
   * drops them). They may have moved to the task's new name: a rename keeps ``batch``. */
  const finish = (batch: number, f: (r: Results) => Results) => {
    setResults((r) => (r.batch === batch ? f(r) : r));
  };
  const cardRefs = useRef(new Map<number, HTMLElement>());
  // "Added" only while that example is still in the task, so an undone add can be made again.
  const exampleIds = useMemo(() => new Set(task.examples.map((e) => e.id)), [task.examples]);
  const classNames = useMemo(() => task.classes.map((c) => c.name), [task.classes]);
  const addedAs = (it: Item) => (it.added && exampleIds.has(it.added.id) ? it.added.label : null);
  const actionable = (it: Item) => !it.pred.error && !addedAs(it);
  const current = items.find((it) => it.key === results.current && actionable(it)) ?? items.find(actionable);
  // The results as last shown, for an add answered later (see the shortcuts).
  const shown = useRef({ items, current: results.current, actionable });
  shown.current = { items, current: results.current, actionable };

  /** Show the results ``added`` on top, below earlier ones of the same classification (keys in
   * ``mine``, if it came in batches). */
  const show = (batch: number, added: Item[], mine = new Set<number>()) => {
    const first = mine.size === 0;
    finish(batch, (r) => {
      const at = r.items.findIndex((it) => !mine.has(it.key));
      const split = at < 0 ? r.items.length : at;
      return { ...r, items: [...r.items.slice(0, split), ...added, ...r.items.slice(split)], current: first ? null : r.current };
    });
    added.forEach((it) => mine.add(it.key));
    // Focus the new top result, so Enter and the number keys act on it rather than on the drop zone.
    const top = added[0].key;
    if (first) requestAnimationFrame(() => { cardRefs.current.get(top)?.focus(); });
  };
  /** Classify images, in batches (see sendInBatches) whose results show as they arrive; Cancel
   * or opening another task stops it. */
  const classify = async (originals: File[]) => {
    const batch = begin();
    const req = state.abortable();
    const mine = new Set<number>();
    let sent = 0;
    try {
      // To the task's name at each batch: it may be renamed meanwhile (Settings), and the rest go on.
      await run(sendInBatches(originals, (fs, signal) => api.predict(state.taskName.current, fs, signal), {
        signal: req.signal, prepare: prepareFor(task.media), limits,
        onProgress: (done, total) => { finish(batch, (r) => ({ ...r, progress: { done, total } })); },
        onBatch: (preds, files) => {
          const added = files.map((f, i) => ({
            key: nextKey++, name: originals[sent + i].name, file: f, url: URL.createObjectURL(f), pred: preds[i],
          }));
          sent += files.length;
          added.forEach((it) => urls.current.add(it.url));
          show(batch, added, mine);
        },
      }));
    } finally {
      req.done();
      finish(batch, (r) => ({ ...r, batch: null, progress: undefined }));
    }
  };
  const classifyUrls = async () => {
    const list = urlsIn(urlText);
    if (!list.length) return;
    const batch = begin();
    try {
      const preds = await run(api.predictUrls(task.name, list));
      if (preds) {
        setUrlText("");
        show(batch, list.map((u, i) => ({ key: nextKey++, name: u, url: u, pred: preds[i] })));
      }
    } finally {
      finish(batch, (r) => ({ ...r, batch: null }));
    }
  };
  const exportCsv = () => {
    const round4 = (x: number | null) => (x === null ? "" : Number(x.toFixed(4))); // a number, so a spreadsheet reads it as one
    const row = (it: Item) => {
      const p: Prediction = it.pred;
      return [it.name, p.label, p.labels.join(";"), p.top_label, round4(p.confidence), round4(p.similarity), p.rejected, p.error];
    };
    downloadCsv(`${task.name}-predictions.csv`, [
      ["file", "label", "labels", "top_label", "confidence", "similarity", "rejected", "error"], ...items.map(row),
    ]);
  };

  // By key, which is unique across tasks: this reaches the item even if the task was renamed meanwhile.
  const patch = (key: number, p: Partial<Item>) => {
    setResults((r) => ({ ...r, items: r.items.map((it) => (it.key === key ? { ...it, ...p } : it)) }));
  };
  const fail = (message: string) => { void run(Promise.reject(new Error(message))); };
  /** The task as the server has it now (shown too), or undefined if that failed (the error shows). */
  const fetchTask = async () => {
    const t = await run(api.task(task.name));
    if (t) setTask(t);
    return t;
  };
  // Predictions name the server's classes: one not shown may have been added elsewhere since.
  useMissingClasses(task, items.filter(actionable).map((it) => it.pred.top_label), () => { void fetchTask(); });
  /** Add ``it`` as class ``label``; false if that was refused here (the class is gone). */
  const addAs = async (it: Item, label: string): Promise<boolean> => {
    if (it.adding || addedAs(it)) return false;
    patch(it.key, { adding: true });
    // Not a class shown: one added elsewhere is taken, but not one deleted or renamed since the
    // prediction (one deleted elsewhere while shown here is said by the server, and adding remakes
    // it with Undo offered): adding would quietly make it again.
    if (!classNames.includes(label)) {
      const fresh = await fetchTask();
      if (!fresh?.classes.some((c) => c.name === label)) {
        patch(it.key, { adding: false });
        if (fresh) fail(`There is no class “${label}” any more: it was deleted or renamed elsewhere. Pick a class to add it as.`);
        return false;
      }
    }
    const r = await run(it.file ? api.addExamples(task.name, label, [it.file]) : api.addExampleUrls(task.name, label, [it.url]));
    // Already an example (of this class, or moved from another) counts as added too.
    const added = r?.added[0] ?? r?.unchanged[0] ?? r?.moved[0];
    patch(it.key, added ? { adding: false, added: { label, id: added.id } } : { adding: false }); // a failure shows in the error box
    if (r) setTask(r.task, r.created_classes);
    // Answered, but nothing added (a URL that failed to download this time): say why.
    if (r && !added) void run(Promise.reject(new Error(`Not added: ${r.errors[0]?.error ?? "the server added nothing"}`)));
    return true;
  };
  const clear = () => { update((r) => ({ ...r, items: [], current: null })); }; // their preview URLs are released

  // The classifier needs a class with examples, or (if the model reads text) a description;
  // classes without either are left out of it.
  const fitted = task.classes.some((c) => c.count > 0 || (task.supports_text && c.description.trim() !== ""));
  const notReady = fitted ? null : !task.classes.length ? "Add a class on the Examples tab first."
    : task.supports_text ? `Add ${things(task.media)} or a description to a class on the Examples tab first.`
      : `Add ${things(task.media)} to a class on the Examples tab first.`;
  const ready = notReady === null;
  usePasteImages((fs) => {
    if (notReady) fail(notReady);
    else if (busy) fail("Still classifying. Paste again when it finishes.");
    else void classify(fs);
  }, task.media);

  // 1-9: add the highlighted result as that class. Enter: as its prediction. Up/Down (or k/j): move.
  useShortcuts((e) => {
    if (!current) return;
    const open = items.filter(actionable);
    const at = open.indexOf(current);
    const moveBy = (move: number) => {
      const next = open[Math.max(0, Math.min(open.length - 1, at + move))];
      update((r) => ({ ...r, current: next.key }));
      cardRefs.current.get(next.key)?.focus();
    };
    let label: string;
    if (/^[1-9]$/.test(e.key)) {
      const c = task.classes[Number(e.key) - 1] as TaskDetail["classes"][number] | undefined;
      if (!c) return;
      label = c.name;
    } else if (e.key === "Enter") {
      if (current.pred.rejected || !current.pred.top_label) return; // "unknown": a number key says which class it is
      label = current.pred.top_label;
    } else {
      const move = e.key === "ArrowDown" || e.key === "j" ? 1 : e.key === "ArrowUp" || e.key === "k" ? -1 : 0;
      if (!move) return;
      e.preventDefault();
      moveBy(move);
      return;
    }
    e.preventDefault();
    // A class shown: on to the next result at once. Another is checked with the server first, and
    // the highlight stays where it is if that is refused.
    if (classNames.includes(label)) { void addAs(current, label); moveBy(1); }
    else void addAs(current, label).then((ok) => { if (ok) moveOnFrom(current.key); });
  });
  /** On to the result after ``from``, just added, once its add was answered: in the results as
   * they are now, and only if ``from`` is still the one highlighted (not if the user moved since). */
  const moveOnFrom = (from: number) => {
    const { items: now, current: key, actionable: open } = shown.current;
    const usable = (it: Item) => it.key === from || open(it); // ``from`` may show as added by now
    if ((now.find((it) => it.key === key && usable(it)) ?? now.find(usable))?.key !== from) return;
    const next = now.slice(now.findIndex((it) => it.key === from) + 1).find(open);
    if (!next) return;
    update((r) => ({ ...r, current: next.key }));
    cardRefs.current.get(next.key)?.focus();
  };

  return (
    <div>
      {notReady && <p className="hint">{notReady}</p>}
      <DropZone disabled={!ready || busy} media={task.media} onFiles={(fs, unreadable) => {
        if (unreadable.length) fail(`Skipped: ${skipLine(unreadable)}`);
        if (fs.length) void classify(fs);
      }}>
        {busy
          ? `Classifying${results.progress && results.progress.total > 1 ? ` ${progressText(results.progress)}` : ""}…`
          : `Drop ${things(task.media)} to classify, click to choose, or paste`}
      </DropZone>
      {busy && <div className="row"><button className="ghost small" onClick={state.cancel}>Cancel</button></div>}
      {urlFetch && (
        <form className="row url-form" onSubmit={(e) => { e.preventDefault(); void classifyUrls(); }}>
          <input value={urlText} onChange={(e) => { setUrlText(e.target.value); }} className="url-input"
            placeholder={task.media === "audio" ? "Audio URLs" : "Image URLs"}
            aria-label={`${task.media === "audio" ? "Audio" : "Image"} URLs to classify`} disabled={!ready || busy} />
          <button type="submit" className="secondary" disabled={!ready || busy || urlsIn(urlText).length === 0}>Classify URLs</button>
        </form>
      )}
      {items.length > 0 && (
        <>
          <div className="row" style={{ justifyContent: "space-between", margin: "12px 0 4px" }}>
            <span className="muted">{items.length} result{items.length === 1 ? "" : "s"}</span>
            <span className="row">
              <button className="ghost small" onClick={exportCsv}>Export CSV</button>
              <button className="ghost small" onClick={clear}>Clear</button>
            </span>
          </div>
        </>
      )}
      <div className="results">
        {items.map((it) => {
          if (it.pred.error) {
            return (
              <article key={it.key} className="result">
                <Preview it={it} audio={task.media === "audio"} />
                <div className="result-body">
                  <strong className="unknown">Could not read {task.media === "audio" ? "audio file" : "image"}</strong>
                  <div className="muted file">{it.name}</div>
                  <div className="muted">{it.pred.error}</div>
                </div>
              </article>
            );
          }
          const top = Object.entries(it.pred.scores).sort((a, b) => b[1] - a[1]).slice(0, 3);
          const also = it.pred.rejected ? it.pred.labels : it.pred.labels.slice(1);
          return (
            <article
              key={it.key}
              ref={(el) => { if (el) cardRefs.current.set(it.key, el); else cardRefs.current.delete(it.key); }}
              className={`result ${it === current ? "current" : ""}`}
              tabIndex={it === current ? 0 : -1} // Tab reaches the highlighted result; arrows move between them
              onFocus={() => { if (actionable(it) && it !== current) update((r) => ({ ...r, current: it.key })); }}
              onClick={() => { if (actionable(it)) update((r) => ({ ...r, current: it.key })); }}
            >
              <Preview it={it} audio={task.media === "audio"} />
              <div className="result-body">
                <div className="result-head">
                  <strong className={it.pred.rejected ? "unknown" : ""} title={it.pred.rejected ? REJECT_HELP : undefined}>
                    {it.pred.rejected ? `Unknown, closest “${it.pred.top_label ?? "?"}”` : it.pred.label}
                  </strong>
                  <span className="muted" title={SIM_HELP}>
                    sim {sim(it.pred.similarity)}
                  </span>
                </div>
                <div className="muted file">{it.name}</div>
                {also.length > 0 && (
                  <div className="also">
                    {it.pred.rejected ? "Matches" : "Also matches"}: {also.join(", ")}
                  </div>
                )}
                {top.map(([c, v], i) => <Bar key={c} label={c} value={v} strong={i === 0} />)}
                {it.pred.evidence.length > 0 && (
                  <div className="evidence">
                    <span className="muted">Most like</span>
                    {it.pred.evidence.map((e) => (
                      <figure key={e.id} title={`${e.label}, similarity ${sim(e.similarity)}`}>
                        {task.media === "audio"
                          ? <span className="evidence-img evidence-audio"><AudioClip src={api.imageUrl(task.name, e.id)} name={`${e.label} example`} compact /></span>
                          : <img className="evidence-img" src={api.imageUrl(task.name, e.id, 96)} alt={`${e.label} example`} loading="lazy" />}
                        <figcaption className="evidence-caption"><span className="evidence-line">{e.label}</span><span className="evidence-line muted">{sim(e.similarity)}</span></figcaption>
                      </figure>
                    ))}
                  </div>
                )}
                <div className="row add-as">
                  {addedAs(it) ? (
                    <span className="ok">Added as {addedAs(it)}</span>
                  ) : (
                    <>
                      {!it.pred.rejected && it.pred.top_label && classNames.includes(it.pred.top_label) && (
                        <button className="small" disabled={it.adding} onClick={() => { if (it.pred.top_label) void addAs(it, it.pred.top_label); }}>Add as {it.pred.top_label}</button>
                      )}
                      <ClassSelect className="small" classes={classNames} numbered disabled={it.adding} aria-label="Add as another class"
                        placeholder={it.pred.rejected ? "Add as…" : "Add as other…"} exclude={it.pred.rejected ? undefined : it.pred.top_label ?? undefined}
                        onPick={(c) => { void addAs(it, c); }} />
                    </>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
