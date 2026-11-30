import { useEffect, useMemo, useRef, useState } from "react";
import { api, SIGNED_IN_EVENT, trackEdit, type InboxEntry, type InboxSort, type TaskDetail } from "./api";
import { skipLine } from "./files";
import { prob, SCORE_HELP, things } from "./format";
import { fetchInbox, stillGone, type Gone } from "./inboxPages";
import { useShortcuts } from "./keys";
import { useMissingClasses } from "./state";
import type { Skip, Uploads } from "./useUploads";
import { THUMB_SIZE } from "./images";
import Lightbox from "./Lightbox";
import { AudioClip, ClassSelect, DropZone } from "./ui";
import { progressText } from "./upload";

interface Props {
  task: TaskDetail; setTask: (t: TaskDetail) => void; run: <T>(p: Promise<T>) => Promise<T | undefined>;
  uploads: Uploads; // uploads to the inbox (slot INBOX), kept by the App so they go on in other tabs
}

const SORTS: Record<InboxSort, string> = {
  uncertain: "Least sure first",
  confident: "Most sure first",
  novel: "Most unusual first",
  added: "Oldest first",
};
const PAGE = 60; // cards rendered at first, and added by each "Show more"
const INBOX_PAGE = 1000; // images fetched per request (the server's most)
const SAVE_PATIENCE = 10_000; // ms the list waits for changes being saved before it is fetched anyway
/** The upload slot (see useUploads) of the inbox. */
const INBOX = "inbox";
/** The suggestion filter's value for images without a suggestion (not a class name: those can't hold NUL). */
const NO_SUGGESTION = "\u0000none";
/** The images loaded so far (a page at a time, in the chosen order), of ``total`` waiting, as
 * fetched at task revision ``rev``. */
interface Loaded { key: string; of: string; rev: number; list: InboxEntry[]; total: number }

/** Unlabelled images waiting in the task's inbox, with the model's suggestion for each. */
export default function Inbox({ task, setTask, run, uploads }: Props) {
  const [sort, setSort] = useState<InboxSort>("uncertain");
  const [items, setItemsState] = useState<Loaded | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [picked, setPickedState] = useState<ReadonlySet<string>>(new Set());
  const pickedNow = useRef(picked); // as the last key left it (see itemsNow below)
  const setPicked = (f: (p: ReadonlySet<string>) => ReadonlySet<string>) => { pickedNow.current = f(pickedNow.current); setPickedState(pickedNow.current); };
  const anchor = useRef<string | null>(null); // last ticked image, for Shift+click ranges
  const [onlyChosen, setOnlyChosen] = useState(""); // show only images suggested as this class (or NO_SUGGESTION); "" all
  const [current, setCurrent] = useState<string | null>(null);
  const [minConfText, setMinConfText] = useState("0.9");
  const minConf = minConfText.trim() === "" ? NaN : Number(minConfText); // NaN (empty or not a number): accept none
  const [shown, setShown] = useState(PAGE);
  const [saving, setSaving] = useState(0); // changes sent and not yet answered
  const [sent, setSent] = useState(0); // changes sent so far
  const [viewing, setViewing] = useState<number | null>(null); // index into the list, full size
  // Accepted or dismissed images leave the list at once (see Gone). The list, what left it and the
  // highlight are kept in refs as well as in state, so keys pressed faster than React renders each
  // act on the list as the last one left it.
  const itemsNow = useRef(items);
  const setItems = (f: (l: Loaded | null) => Loaded | null) => { itemsNow.current = f(itemsNow.current); setItemsState(itemsNow.current); };
  const [gone, setGoneState] = useState<Gone>(new Map());
  const goneNow = useRef<Gone>(gone);
  const setGone = (f: (g: Gone) => Gone) => { goneNow.current = f(goneNow.current); setGoneState(goneNow.current); };
  const currentNow = useRef(current);
  const setCurrentNow = (id: string | null) => { currentNow.current = id; setCurrent(id); };
  const queue = useRef<Promise<unknown>>(Promise.resolve()); // changes are sent one at a time, in order
  const cards = useRef(new Map<string, HTMLElement>());
  const classNames = useMemo(() => task.classes.map((c) => c.name), [task.classes]);
  const suggested = (i: InboxEntry) => (i.prediction && !i.prediction.rejected && i.prediction.label && classNames.includes(i.prediction.label) ? i.prediction.label : null);
  // A class deleted meanwhile filters nothing out.
  const only = onlyChosen === NO_SUGGESTION || classNames.includes(onlyChosen) ? onlyChosen : "";
  const shows = (i: InboxEntry, f: string) => f === "" || (suggested(i) ?? NO_SUGGESTION) === f;

  // Suggestions depend on the task's examples and settings: reload whenever it changes (a task
  // made again under the same name, elsewhere, has another uid and starts its revisions again).
  const key = `${task.name}\u0000${task.uid}\u0000${String(task.revision)}\u0000${sort}`;
  const listId = `${task.name}\u0000${task.uid}\u0000${sort}`; // the same list, at any revision
  // A reload after a change to the task fetches as many images as were loaded (with "Load more"),
  // so they stay, and so does the highlight; another task or order starts from one page.
  const loaded = useRef(items);
  loaded.current = items;
  // While labelling, each answer brings a new revision: the list is fetched again once every
  // change sent has been answered (what they took out is hidden meanwhile, see Gone), and a fetch
  // a newer revision makes stale is aborted. Changes unanswered SAVE_PATIENCE ms after the last
  // was sent (a request that hangs) stop holding the list back: it is fetched anyway, still
  // without what they took out.
  const [waitedOut, setWaitedOut] = useState(0); // ``sent`` when the wait last ran out
  const idle = saving === 0;
  useEffect(() => {
    if (idle) return;
    const timer = setTimeout(() => { setWaitedOut(sent); }, SAVE_PATIENCE);
    return () => { clearTimeout(timer); };
  }, [sent, idle]);
  const settled = idle || waitedOut === sent;
  const [signIns, setSignIns] = useState(0); // a list refused for want of a session is fetched again after signing in
  useEffect(() => {
    const on = () => { setSignIns((n) => n + 1); };
    window.addEventListener(SIGNED_IN_EVENT, on);
    return () => { window.removeEventListener(SIGNED_IN_EVENT, on); };
  }, []);
  useEffect(() => {
    if (!settled) return;
    const ctl = new AbortController();
    const rev = task.revision;
    const want = loaded.current?.of === listId ? loaded.current.list.length : 0;
    void fetchInbox((offset, limit) => run(api.inbox(task.name, sort, offset, limit, ctl.signal)), want, INBOX_PAGE).then((r) => {
      if (ctl.signal.aborted || !r) return;
      setItems(() => ({ key, of: listId, rev, list: r.items, total: r.total }));
      goneNow.current = stillGone(goneNow.current, rev);
      setGoneState(goneNow.current);
    });
    return () => { ctl.abort(); };
  }, [key, listId, task.name, task.revision, sort, run, settled, signIns]);
  /** The images to show (those the filter ``f`` lets through), without those acted on: as rendered,
   * or (``now``) as the last change left them. */
  const visible = (g: Gone, l = items, f = only) => (l?.list ?? []).filter((i) => !g.has(i.id) && shows(i, f));
  const list = visible(gone);
  const everyone = visible(gone, items, ""); // unfiltered, to count each suggestion
  const bySuggestion = new Map<string, number>();
  for (const i of everyone) { const s = suggested(i) ?? NO_SUGGESTION; bySuggestion.set(s, (bySuggestion.get(s) ?? 0) + 1); }
  /** The list as the last change left it, rendered or not. */
  const listNow = () => visible(goneNow.current, itemsNow.current);
  const reordering = items !== null && items.of !== listId; // another order (or task) is loading
  const stale = items?.key !== key;
  const unloaded = items ? Math.max(0, items.total - items.list.length) : 0; // waiting beyond the pages loaded
  /** Load the next page, unless the list has been reloaded (the task changed) meanwhile. */
  const loadMore = async () => {
    if (!items) return;
    setLoadingMore(true);
    const r = await run(api.inbox(task.name, sort, items.list.length, INBOX_PAGE));
    setLoadingMore(false);
    if (r) setItems((cur) => (cur?.key === key ? { ...cur, list: [...cur.list, ...r.items], total: r.total } : cur));
  };
  const uploading = uploads.slots[INBOX]?.progress ?? null;
  if (viewing !== null && list.length === 0) setViewing(null); // emptied: don't reopen when the list refills

  /** The highlighted image in ``l``: the one picked, else the first not ticked. */
  const highlighted = (l: InboxEntry[], id: string | null) => l.find((i) => i.id === id) ?? l.find((i) => !picked.has(i.id)) ?? null;
  const cur = highlighted(list, current);
  /** Save a change to inbox images ``ids`` (``send`` makes the request, once the changes before it
   * are answered): they leave the list at once (and come back if it fails), and the highlight moves
   * on to the image after the highlighted one if it was among them. Resolves to the image
   * highlighted next. Nothing waits for the list to reload, so keys pressed in a row each act on the
   * next image. */
  const save = (ids: string[], send: () => Promise<TaskDetail>): InboxEntry | null => {
    const before = listNow();
    const was = highlighted(before, currentNow.current);
    const rest = before.filter((i) => !ids.includes(i.id));
    let next = was && !ids.includes(was.id) ? was : null;
    if (was && ids.includes(was.id)) {
      next = rest[Math.min(before.indexOf(was), rest.length - 1)] as InboxEntry | undefined ?? null;
      setCurrentNow(next?.id ?? null);
    }
    setGone((g) => new Map([...g, ...ids.map((id) => [id, null] as const)]));
    setSaving((n) => n + 1);
    setSent((n) => n + 1);
    const sent = queue.current.then(() => run(send()));
    // Queued, it is an edit an undo pressed now waits for, and a refused one counts as failed.
    trackEdit(task.name, sent.then((t) => { if (!t) throw new Error("not saved"); }));
    const done = sent.then((t) => {
      setSaving((n) => n - 1);
      if (t) {
        setGone((g) => new Map([...g].map(([id, r]) => [id, ids.includes(id) ? t.revision : r])));
        setTask(t);
        setPicked((p) => new Set([...p].filter((id) => !ids.includes(id))));
      } else {
        setGone((g) => new Map([...g].filter(([id]) => !ids.includes(id))));
      }
    });
    queue.current = done;
    return next;
  };
  const label = (labels: Record<string, string>) => save(Object.keys(labels), () => api.acceptInbox(task.name, labels));
  const dismiss = (ids: string[]) => save(ids, () => api.dismissInbox(task.name, ids));
  // Not a class deleted since the list was fetched (it is fetched again, but accepting meanwhile
  // would make the class again). One the task shown hasn't may be new (added elsewhere): the task
  // is fetched again to see.
  useMissingClasses(task, list.map((i) => (i.prediction && !i.prediction.rejected ? i.prediction.label : null)), () => {
    void run(api.task(task.name)).then((t) => { if (t) setTask(t); });
  });
  const sure = list.filter((i) => suggested(i) && (i.prediction?.confidence ?? 0) >= minConf);
  const selection = list.filter((i) => picked.has(i.id));
  const allPicked = list.length > 0 && selection.length === list.length;
  /** Tick or untick ``item``; with ``shift``, everything shown between it and the last one ticked. */
  const toggle = (item: InboxEntry, shift: boolean) => {
    const now = listNow();
    const from = shift && anchor.current ? now.findIndex((i) => i.id === anchor.current) : -1;
    const to = now.findIndex((i) => i.id === item.id);
    const ids = from >= 0 && to >= 0 ? now.slice(Math.min(from, to), Math.max(from, to) + 1).map((i) => i.id) : [item.id];
    const on = !pickedNow.current.has(item.id);
    setPicked((p) => {
      const next = new Set(p);
      ids.forEach((id) => { if (on) next.add(id); else next.delete(id); });
      return next;
    });
    anchor.current = item.id;
  };
  /** Accept the suggestions of ``of`` (those that have one). */
  const acceptAll = (of: InboxEntry[]) => label(Object.fromEntries(of.flatMap((i) => { const s = suggested(i); return s ? [[i.id, s]] : []; })));

  /** Add images to the inbox in batches (see useUploads), as one undo step; Cancel (or opening
   * another task) stops the rest. Labelling goes on meanwhile. */
  const upload = async (files: File[], unreadable: Skip[] = []) => {
    const skips = await uploads.start(INBOX, files, (fs, signal, group, t) => api.addToInbox(t, fs, signal, group), unreadable);
    if (skips?.length) {
      void run(Promise.reject(new Error(`Skipped: ${skipLine(skips)}`)));
    }
  };

  /** What key ``k`` does to inbox image ``item``: Enter accepts its suggestion, 1-9 label it as
   * that class, Delete dismisses it. Returns false for other keys; true if handled (even when there
   * was nothing to do, e.g. Enter without a suggestion), with the image highlighted next if acted on. */
  const keyAction = (k: string, item: InboxEntry): { handled: boolean; next?: InboxEntry | null } => {
    if (k === "Enter") {
      const s = suggested(item);
      return { handled: true, next: s ? label({ [item.id]: s }) : undefined };
    }
    if (/^[1-9]$/.test(k)) {
      const c = task.classes[Number(k) - 1] as TaskDetail["classes"][number] | undefined;
      return { handled: true, next: c ? label({ [item.id]: c.name }) : undefined };
    }
    if (k === "Delete" || k === "Backspace") return { handled: true, next: dismiss([item.id]) };
    return { handled: false };
  };

  /** What key ``k`` does while images ``ticked`` are ticked: as keyAction, to all of them, and
   * Escape unticks them. Returns false for other keys. */
  const tickedAction = (k: string, ticked: InboxEntry[]): { handled: boolean; next?: InboxEntry | null } => {
    if (k === "Escape") { setPicked(() => new Set()); return { handled: true }; }
    if (k === "Enter") return { handled: true, next: ticked.some(suggested) ? acceptAll(ticked) : undefined };
    if (/^[1-9]$/.test(k)) {
      const c = task.classes[Number(k) - 1] as TaskDetail["classes"][number] | undefined;
      return { handled: true, next: c ? label(Object.fromEntries(ticked.map((i) => [i.id, c.name]))) : undefined };
    }
    if (k === "Delete" || k === "Backspace") return { handled: true, next: dismiss(ticked.map((i) => i.id)) };
    return { handled: false };
  };

  // Keys for the ticked images, if any, else for the highlighted one (see keyAction); x ticks the
  // highlighted one, Space views it, arrows, Home and End move.
  useShortcuts((e) => {
    const now = listNow(); // as the last key left it, even if not rendered yet
    const at = highlighted(now, currentNow.current);
    const ticked = now.filter((i) => pickedNow.current.has(i.id));
    const done = ticked.length ? tickedAction(e.key, ticked) : at ? keyAction(e.key, at) : { handled: false };
    if (done.handled) {
      e.preventDefault();
      // The image left the list and the highlight moved on (see ``save``): focus it once rendered
      // (where it is then, if more keys moved it on meanwhile).
      if (done.next) requestAnimationFrame(() => { if (currentNow.current) cards.current.get(currentNow.current)?.focus(); });
      return;
    }
    if (!at) return;
    const i = now.indexOf(at);
    let to: number;
    if (e.key === " ") {
      e.preventDefault();
      setViewing(i);
      return;
    } else if (e.key === "x") {
      e.preventDefault();
      setCurrentNow(at.id); // the highlight stays on it, ticked or not
      toggle(at, false);
      return;
    } else if (e.key === "ArrowDown" || e.key === "j" || e.key === "ArrowRight") to = i + 1;
    else if (e.key === "ArrowUp" || e.key === "k" || e.key === "ArrowLeft") to = i - 1;
    else if (e.key === "Home") to = 0;
    else if (e.key === "End") to = now.length - 1;
    else return;
    e.preventDefault();
    to = Math.max(0, Math.min(now.length - 1, to));
    const next = now[to] as InboxEntry | undefined;
    if (next && next !== at) {
      setCurrentNow(next.id);
      if (to >= shown) { // moving past the cards shown so far: show more, then focus it once rendered
        setShown((v) => Math.max(v, to + 1) + PAGE);
        requestAnimationFrame(() => { cards.current.get(next.id)?.focus(); });
      } else {
        cards.current.get(next.id)?.focus();
      }
    }
  });

  return (
    <div className="inbox">
      <DropZone disabled={uploading !== null} media={task.media} onFiles={(fs, unreadable) => { void upload(fs, unreadable); }}>
        {uploading ? `${uploading.stopping ? "Stopping" : "Uploading"} ${progressText(uploading)}…` : saving ? "Saving…"
          : `Drop unlabelled ${things(task.media)}, or click to choose`}
      </DropZone>
      <span className="sr-only" role="status">{uploading ? `${uploading.stopping ? "Stopping" : "Uploading"} to the inbox: ${progressText(uploading)}` : ""}</span>
      {uploading && <div className="row"><button className="ghost small" disabled={uploading.stopping} onClick={uploading.cancel}>Cancel upload</button></div>}
      {viewing !== null && list.length > 0 && (
        <Lightbox
          items={list.map((i) => ({
            url: api.imageUrl(task.name, i.id, task.media === "audio" ? undefined : 1024), audio: task.media === "audio",
            title: i.source || i.id.slice(0, 12),
            details: [i.prediction ? `Suggestion: ${suggested(i) ?? `unknown (closest ${i.prediction.top_label ?? "?"})`}, ${prob(i.prediction.confidence)}` : ""].filter(Boolean),
          }))}
          index={Math.min(viewing, list.length - 1)} onIndex={setViewing} onClose={() => { setViewing(null); }}
          onKey={(e, k) => {
            // A labelled or dismissed image leaves the list, so the viewer moves on to the next one;
            // a key pressed before that renders acts on the next one too.
            const item = listNow()[k] as InboxEntry | undefined;
            return item ? keyAction(e.key, item).handled : /^([1-9]|Enter|Delete|Backspace)$/.test(e.key);
          }} />
      )}
      {task.inbox_count === 0 ? (
        <p className="muted">Inbox is empty.</p>
      ) : (
        <>
          <div className="row inbox-bar">
            <label className="inline">
              <span>Order</span>
              <select className="inbox-order" value={sort} onChange={(e) => { setSort(e.target.value as InboxSort); setShown(PAGE); }}>
                {Object.entries(SORTS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </label>
            <label className="inline">
              <span>Suggested</span>
              <select className="inbox-order" value={only} onChange={(e) => {
                setOnlyChosen(e.target.value); setShown(PAGE); setPicked(() => new Set()); // ticks hidden by the filter would be acted on unseen
              }}>
                <option value="">Any class ({everyone.length})</option>
                {classNames.map((c) => <option key={c} value={c}>{c} ({bySuggestion.get(c) ?? 0})</option>)}
                <option value={NO_SUGGESTION}>No suggestion ({bySuggestion.get(NO_SUGGESTION) ?? 0})</option>
              </select>
            </label>
            <span className="spacer" />
            <label className="inline">
              <span>Confidence at least</span>
              <input type="number" min={0} max={1} step={0.05} value={minConfText} className="threshold-input"
                onChange={(e) => { setMinConfText(e.target.value); }} />
            </label>
            <button disabled={sure.length === 0} onClick={() => { acceptAll(sure); }}>
              Accept {sure.length} suggestion{sure.length === 1 ? "" : "s"}{unloaded ? " loaded" : ""}
            </button>
          </div>
          <div className="row">
            <p className="muted keys">
              {task.inbox_count} waiting{unloaded ? `, ${String(everyone.length)} loaded` : ""}{only ? `, ${String(list.length)} shown` : ""}
            </p>
            {list.length > 0 && (
              <button className="ghost small" onClick={() => {
                setPicked(() => new Set(allPicked ? [] : list.map((i) => i.id)));
              }}>{allPicked ? "Deselect all" : `Select all ${String(list.length)}`}</button>
            )}
          </div>
          {selection.length > 0 && (
            <div className="bulk-bar" role="toolbar" aria-label={`Selected inbox ${things(task.media)}`}>
              <strong>{selection.length} selected</strong>
              <button className="small" disabled={!selection.some(suggested)} onClick={() => { acceptAll(selection); }}>
                Accept suggestions
              </button>
              <select value="" aria-label="Label selected as" onChange={(e) => {
                if (e.target.value) label(Object.fromEntries(selection.map((i) => [i.id, e.target.value])));
              }}>
                <option value="">Label as…</option>
                {task.classes.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
              </select>
              <button className="small danger" onClick={() => { dismiss(selection.map((i) => i.id)); }}>Dismiss</button>
              <button className="ghost small" onClick={() => { setPicked(() => new Set()); }}>Clear selection</button>
              <span className="muted keys">Enter, 1–9 and Delete act on these; Esc clears</span>
            </div>
          )}
          <div className={`inbox-grid ${reordering ? "stale" : ""}`}>
            {list.slice(0, shown).map((i, n) => {
              const p = i.prediction;
              const s = suggested(i);
              return (
                <article key={i.id} className={`inbox-card ${cur?.id === i.id ? "current" : ""} ${picked.has(i.id) ? "picked" : ""}`}
                  aria-label={`${i.source || i.id}: ${p ? (s ? `suggested ${s}, ${prob(p.confidence)}` : `unknown, closest ${p.top_label ?? "?"}`) : "no suggestion"}`}
                  aria-current={cur?.id === i.id ? "true" : undefined}
                  tabIndex={cur?.id === i.id ? 0 : -1} ref={(el) => { if (el) cards.current.set(i.id, el); else cards.current.delete(i.id); }}
                  onClick={() => { setCurrentNow(i.id); }} onFocus={() => { if (currentNow.current !== i.id) setCurrentNow(i.id); }}>
                  <label className="inbox-pick" title="Shift+click selects a range; x ticks the highlighted one">
                    <input type="checkbox" checked={picked.has(i.id)} aria-label={`Select ${i.source || i.id}`}
                      onClick={(e) => { toggle(i, e.shiftKey); }}
                      onChange={() => { /* handled on click, which knows about Shift */ }} />
                  </label>
                  {task.media === "audio"
                    ? <div className="inbox-audio" onDoubleClick={() => { setViewing(n); }}>
                      <AudioClip src={api.imageUrl(task.name, i.id)} name={i.source || i.id} />
                    </div>
                    : <img className="inbox-img zoomable" src={api.imageUrl(task.name, i.id, THUMB_SIZE)} alt={i.source || i.id}
                      loading={n < 12 ? "eager" : "lazy"} onDoubleClick={() => { setViewing(n); }} />}
                  <div className="inbox-body">
                    {p ? (
                      <span className={s ? "" : "unknown"}>
                        {s ?? `Unknown, closest “${p.top_label ?? "?"}”`} <span className="muted" title={SCORE_HELP}>{prob(p.confidence)}</span>
                      </span>
                    ) : <span className="muted">No classes yet</span>}
                    <div className="row">
                      {s && <button className="small" onClick={(e) => { e.stopPropagation(); label({ [i.id]: s }); }} aria-label={`Accept ${s}`}>Accept</button>}
                      <ClassSelect className="small" classes={classNames} numbered placeholder="Label as…" aria-label="Label as"
                        onPick={(c) => { label({ [i.id]: c }); }} />
                      <button className="ghost small danger" aria-label="Dismiss" title="Dismiss (Delete)"
                        onClick={(e) => { e.stopPropagation(); dismiss([i.id]); }}>×</button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
          {(list.length > shown || unloaded > 0) && (
            // One button for Show more (cards loaded) and Load more (pages not yet loaded), so the
            // focus stays on it when a page loads and it turns from one into the other; not disabled
            // while loading, which would drop the focus to the page: it does nothing then.
            <button className="secondary more" aria-disabled={list.length <= shown && (loadingMore || stale)} onClick={() => {
              if (list.length > shown) setShown((v) => v + PAGE * 4);
              else if (!loadingMore && !stale) void loadMore();
            }}>
              {list.length > shown ? `Show ${String(list.length - shown)} more` : loadingMore ? "Loading…" : `Load ${String(unloaded)} more`}
            </button>
          )}
        </>
      )}
    </div>
  );
}
