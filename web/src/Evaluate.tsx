import { useMemo, useRef, useState } from "react";
import { api, type DuplicatePair, type ModelInfo, type TaskDetail } from "./api";
import Compare from "./Compare";
import { downloadCsv } from "./csv";
import { pct, prob, sim, thr, things } from "./format";
import { AudioClip } from "./ui";
import { Gate, type SetFor } from "./state";
import Lightbox from "./Lightbox";
import { NO_EVAL, ofTask, type CompareRun, type EvalRun } from "./runs";
import Threshold from "./Threshold";

interface Props {
  task: TaskDetail; setTask: (t: TaskDetail) => void; run: <T>(p: Promise<T>) => Promise<T | undefined>;
  // This task's evaluation and comparison, kept (and their jobs polled) by the App.
  state: EvalRun | null; setState: SetFor<EvalRun>;
  models: ModelInfo | null; compare: CompareRun | null; setCompare: SetFor<CompareRun>;
}

/** Mistakes (or a cell's examples) listed at first, and added by each "Show more": a big task can
 * have thousands. */
const LISTED = 60;

const STAGES: Record<string, string> = { starting: "Starting", embedding: "Embedding", evaluating: "Cross-validating" };

export default function Evaluate({ task, setTask, run, state: kept, setState, models, compare, setCompare }: Props) {
  // What is kept under the task's name may be of another task of that name, deleted and made again
  // elsewhere: its revisions start again, so they could match, but its report is not this one's.
  const state = ofTask(kept, task.uid);
  const report = state?.report ?? null;
  const job = state?.job ?? null;
  const rev = state?.rev ?? null;
  const [starting, setStarting] = useState(false);
  const busy = job !== null || starting;
  const [cell, setCell] = useState<{ task: string; t: string; p: string } | null>(null); // confusion cell filtering mistakes
  const [dupes, setDupes] = useState<{ task: string; pairs: DuplicatePair[] } | null>(null);
  const [finding, setFinding] = useState(false);
  const [viewing, setViewing] = useState<number | null>(null); // index into the listed examples, full size
  const [shown, setShown] = useState({ of: "", n: LISTED }); // how many of the list ``of`` (a cell, or all mistakes) are shown
  // ``setState`` belongs to this task, so a response that arrives after switching task still
  // lands on the task it is for.
  const update = (p: Partial<EvalRun>) => { setState((s) => ({ ...(ofTask(s, task.uid) ?? NO_EVAL), ...p, uid: task.uid })); };

  const starts = useRef(new Gate()).current;
  /** Start an evaluation; a second click while it is starting does nothing. */
  // A reply after the task was deleted and made again elsewhere (this view is then gone, keyed by
  // uid) is dropped by ``setState``, which the App ties to this task's uid.
  const go = () => starts.run(async () => {
    setStarting(true);
    const j = await run(api.startEvaluation(task.name));
    setStarting(false);
    if (j) update({ job: j });
  });

  const fix = async (p: Promise<TaskDetail>) => { const t = await run(p); if (t) setTask(t); };
  /** Like ``fix``, for a threshold change: evaluation doesn't depend on thresholds, so a report
   * that was current stays current. */
  const setThreshold = async (p: Promise<TaskDetail>) => {
    const current = rev === task.revision;
    const t = await run(p);
    if (!t) return;
    setTask(t);
    if (current) update({ rev: t.revision });
  };
  const filter = cell?.task === task.name ? cell : null;
  // A picked cell lists its examples (right or wrong), most confident first; otherwise all mistakes.
  const listed = useMemo(() => (!report ? [] : filter
    ? report.predictions.filter((m) => m.true === filter.t && m.pred === filter.p).sort((a, b) => b.confidence - a.confidence)
    : report.mistakes), [report, filter?.t, filter?.p]); // eslint-disable-line react-hooks/exhaustive-deps -- the cell, not its object
  const listId = filter ? `${filter.t}\u0000${filter.p}` : "";
  const nShown = shown.of === listId ? shown.n : LISTED;
  const pairs = dupes?.task === task.name ? dupes.pairs : null;
  const findDupes = async () => {
    setFinding(true);
    const found = await run(api.duplicates(task.name, 0.95));
    setFinding(false);
    if (found) setDupes({ task: task.name, pairs: found });
  };
  const exportCsv = () => {
    if (!report) return;
    downloadCsv(`${task.name}-evaluation.csv`, [
      ["id", "true", "pred", "correct", "confidence", "similarity"],
      ...report.predictions.map((p) => [p.id, p.true, p.pred, p.correct, p.confidence, p.similarity]),
    ]);
  };
  const stale = report && rev !== task.revision;
  // Looked up per listed example and per class: built once per task version.
  const examples = useMemo(() => new Map(task.examples.map((e) => [e.id, e])), [task.examples]);
  const classes = useMemo(() => new Map(task.classes.map((c) => [c.name, c])), [task.classes]);
  const classThreshold = (c: string) => classes.get(c)?.reject_below ?? null;
  const exists = (c: string) => classes.has(c);
  const applicable = report
    ? Object.entries(report.suggested_class_thresholds).filter(([c, v]) => exists(c) && classThreshold(c) !== v).map(([c]) => c)
    : [];
  const maxCell = report ? report.confusion.flat().reduce((a, b) => Math.max(a, b), 1) : 1; // not spread: a big matrix overflows the stack

  return (
    <div>
      <div className="row">
        {/* Not disabled while it runs, which would drop the focus to the page: it does nothing then. */}
        <button onClick={() => { if (!busy) void go(); }} aria-disabled={busy} disabled={task.examples.length < 2}>
          {busy ? "Evaluating…" : report ? "Re-run evaluation" : "Run evaluation"}
        </button>
      </div>
      {job && (
        <div className="row job">
          <span>{STAGES[job.stage] ?? job.stage}{job.total ? ` ${String(job.done)} / ${String(job.total)}` : "…"}</span>
          <progress max={job.total || 1} value={job.total ? job.done : undefined} />
          <button className="ghost small" onClick={() => { void run(api.cancelJob(job.id)); }}>Cancel</button>
        </div>
      )}
      {report && report.n_scored === 0 && (
        <p className="hint">Nothing to score. Each class needs at least two examples.</p>
      )}
      {stale && <p className="hint">The task has changed since this ran.</p>}
      {report?.warnings.map((w) => <p key={w} className="hint warn">{w}</p>)}
      {report && (
        <>
          <dl className="summary">
            <div><dt>Accuracy</dt><dd className="lead">{pct(report.accuracy)}</dd></div>
            <div><dt>Macro-F1</dt><dd>{pct(report.macro_f1)}</dd></div>
            {Object.entries(report.top_k_accuracy).map(([k, v]) => (
              <div key={k}><dt>Top-{k}</dt><dd>{pct(v)}</dd></div>
            ))}
            <div><dt>Scored</dt><dd>{report.n_scored}</dd></div>
            <div><dt>Mistakes</dt><dd>{report.mistakes.length}</dd></div>
            <div><dt>Method</dt><dd className="method">{report.method}</dd></div>
          </dl>
          <div className="row"><button className="ghost small" onClick={exportCsv}>Export CSV</button></div>
          {report.calibration && (
            <p className="row calibration">
              <span>
                Confidence calibration error {pct(report.calibration.ece)}
                {report.calibration.temperature_helps
                  ? `. Temperature ${String(report.calibration.temperature)} brings it to ${pct(report.calibration.ece_calibrated)}.`
                  : "."}
              </span>
              {report.calibration.temperature_helps && report.calibration.temperature !== (task.temperature ?? 1) && (
                <button className="small"
                  onClick={() => { void fix(api.updateTask(task.name, { temperature: report.calibration?.temperature })); }}>
                  Apply temperature
                </button>
              )}
            </p>
          )}

          <h2>Reject threshold</h2>
          <p className="muted">Similarity of each held-out example to its best match. The suggestion keeps 95% of correct predictions.</p>
          <Threshold key={`${task.name}\u0000${String(rev)}`} predictions={report.predictions} current={task.reject_below} suggested={report.suggested_reject_below}
            onSet={(v) => { void setThreshold(api.updateTask(task.name, { reject_below: v })); }} />

          <h2>Per class</h2>
          <div className="scroll-x">
          <table className="table">
            <thead><tr><th>Class</th><th>Examples</th><th>Recall</th><th>Precision</th><th>Threshold</th><th>Suggested</th></tr></thead>
            <tbody>
              {Object.entries(report.per_class).map(([c, m]) => {
                const own = classThreshold(c);
                const suggested = report.suggested_class_thresholds[c] as number | undefined;
                return (
                  <tr key={c}>
                    <td>{c}</td><td>{m.support}</td><td>{pct(m.recall)}</td><td>{pct(m.precision)}</td>
                    <td>
                      {own === null
                        ? <span className="muted" title="The task's reject threshold applies">{task.reject_below == null ? "none" : thr(task.reject_below)}</span>
                        : <span className="row">{thr(own)}
                            <button className="ghost small" title="Use the task's threshold for this class"
                              onClick={() => { void setThreshold(api.setClassThresholds(task.name, { [c]: null })); }}>Clear</button>
                          </span>}
                    </td>
                    <td>
                      {suggested === undefined ? <span className="muted">–</span> : (
                        <span className="row">{thr(suggested)}
                          {own !== suggested && exists(c) && (
                            <button className="ghost small" onClick={() => { void setThreshold(api.setClassThresholds(task.name, { [c]: suggested })); }}>Apply</button>
                          )}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          </div>
          {applicable.length > 0 && (
            <p className="row">
              <button className="small" onClick={() => {
                void setThreshold(api.setClassThresholds(task.name, Object.fromEntries(applicable.map((c) => [c, report.suggested_class_thresholds[c]]))));
              }}>Apply {applicable.length === 1 ? "the suggested class threshold" : `${String(applicable.length)} suggested class thresholds`}</button>
            </p>
          )}

          <h2>Confusion matrix</h2>
          <p className="muted">Rows are true classes, columns predictions. Click a cell to list its {things(task.media)}.</p>
          <div className="scroll-x">
            <table className="confusion">
              <thead><tr><th><span className="sr-only">True class, predicted class</span></th>{report.classes.map((c) => <th key={c} title={c}><span>{c}</span></th>)}<th className="total">Total</th></tr></thead>
              <tbody>
                {report.confusion.map((row, i) => (
                  <tr key={i}>
                    <th title={report.classes[i]}>{report.classes[i]}</th>
                    {row.map((v, j) => (
                      <ConfusionCell key={j} value={v} diagonal={i === j} max={maxCell}
                        truth={report.classes[i]} pred={report.classes[j]}
                        selected={filter?.t === report.classes[i] && filter.p === report.classes[j]}
                        onPick={(on) => { setCell(on ? { task: task.name, t: report.classes[i], p: report.classes[j] } : null); }} />
                    ))}
                    <td className="total">{row.reduce((a, b) => a + b, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {(report.mistakes.length > 0 || filter) && (
            <>
              {filter
                ? <h2>{filter.t} predicted as {filter.p} <span className="muted">{listed.length}</span></h2>
                : <h2>Mistakes <span className="muted">{report.mistakes.length}</span></h2>}
              {filter && (
                <p className="row">
                  <button className="ghost small" onClick={() => { setCell(null); }}>Show all mistakes</button>
                </p>
              )}
              <div className="thumbs">
                {listed.slice(0, nShown).map((m, i) => {
                  const ex = examples.get(m.id);
                  return (
                    <figure key={m.id} className="thumb wide">
                      {/* 400 px: 2x the 200 px tile */}
                      {task.media === "audio"
                        ? <div className="audio-tile"><AudioClip src={api.imageUrl(task.name, m.id)} name={ex?.source ? ex.source : m.id} /></div>
                        : <img src={api.imageUrl(task.name, m.id, 400)} alt={`${m.true} example${m.correct ? "" : `, predicted ${m.pred}`}`} loading="lazy" tabIndex={0} className="zoomable"
                          onClick={() => { setViewing(i); }}
                          role="button" onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setViewing(i); } }} />}
                      <figcaption className="col">
                        <span><b>{m.true}</b>{m.correct ? "" : `, predicted ${m.pred}`} {prob(m.confidence)}</span>
                        {ex && ex.label === m.true ? (
                          <span className="row">
                            {/* Not as a class deleted since, which would make it again. */}
                            {m.true !== m.pred && exists(m.pred) && <button className="small secondary" onClick={() => { void fix(api.relabel(task.name, m.id, m.pred)); }}>Relabel as {m.pred}</button>}
                            <button className="small ghost danger" onClick={() => { void fix(api.deleteExample(task.name, m.id)); }}>Delete</button>
                          </span>
                        ) : <span className="ok">{ex ? `Now ${ex.label}` : "Deleted"}</span>}
                      </figcaption>
                    </figure>
                  );
                })}
              </div>
              {listed.length > nShown && (
                <button className="secondary more" onClick={() => { setShown({ of: listId, n: nShown + LISTED * 4 }); }}>
                  Show {listed.length - nShown} more
                </button>
              )}
            </>
          )}
        </>
      )}

      {viewing !== null && listed.length > 0 && (
        <Lightbox
          items={listed.map((m) => ({
            url: api.imageUrl(task.name, m.id, task.media === "audio" ? undefined : 1024), audio: task.media === "audio",
            title: m.correct ? m.true : `${m.true}, predicted ${m.pred}`,
            details: [`Confidence ${prob(m.confidence)}, similarity ${sim(m.similarity)}`],
          }))}
          index={Math.min(viewing, listed.length - 1)} onIndex={setViewing} onClose={() => { setViewing(null); }} />
      )}

      <Compare key={`${task.name}\u0000${task.uid}`} task={task} models={models} setTask={setTask} run={run} state={compare} setState={setCompare} />

      <h2>Near-duplicates</h2>
      <div className="row">
        {/* Not disabled while it searches, which would drop the focus to the page: it does nothing then. */}
        <button className="secondary" aria-disabled={finding} disabled={task.examples.length < 2} onClick={() => { if (!finding) void findDupes(); }}>
          {finding ? "Searching…" : "Find near-duplicate examples"}
        </button>
        <span className="muted">Similarity 0.95 or more.</span>
      </div>
      {pairs && pairs.length === 0 && <p className="muted">No near-duplicates.</p>}
      {pairs && pairs.length > 0 && (
        <div className="dupes">
          {pairs.map((d) => {
            const now = (id: string) => examples.get(id); // labels as they are now
            const exists = (id: string) => now(id) !== undefined;
            const [la, lb] = [now(d.a)?.label ?? d.labels[0], now(d.b)?.label ?? d.labels[1]];
            const same = la === lb;
            const both = exists(d.a) && exists(d.b);
            return (
              <div key={`${d.a}-${d.b}`} className={`dupe ${same ? "" : "conflict"}`}>
                {[d.a, d.b].map((id, i) => (
                  <figure key={id} className="thumb">
                    {task.media === "audio"
                      ? <div className="audio-tile"><AudioClip src={api.imageUrl(task.name, id)} name={`${i === 0 ? la : lb} example`} /></div>
                      : <img src={api.imageUrl(task.name, id, 240)} alt={`${i === 0 ? la : lb} example`} loading="lazy" />}
                    <figcaption className="col">
                      <span>{i === 0 ? la : lb}</span>
                      {exists(id)
                        ? <button className="small ghost danger" onClick={() => { void fix(api.deleteExample(task.name, id)); }}>Delete</button>
                        : <span className="ok">Deleted</span>}
                    </figcaption>
                  </figure>
                ))}
                <span className="col">
                  <span className="muted">{d.similarity.toFixed(3)}{same ? "" : " · different labels"}</span>
                  {!same && both && [la, lb].map((label, i) => (
                    <button key={label} className="small secondary"
                      onClick={() => { void fix(api.relabel(task.name, i === 0 ? d.b : d.a, label)); }}>Make both {label}</button>
                  ))}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** One confusion-matrix cell; a cell with examples is a toggle button listing them. */
function ConfusionCell({ value, diagonal, max, truth, pred, selected, onPick }: {
  value: number; diagonal: boolean; max: number; truth: string; pred: string; selected: boolean;
  onPick: (on: boolean) => void;
}) {
  const kind = diagonal ? "diag" : value ? "off" : "";
  const style = { ["--a" as string]: value / max };
  if (!value) return <td className={kind} style={style} />;
  return (
    <td className={`${kind}${selected ? " selected" : ""}`} style={style}>
      <button className="cell" aria-pressed={selected} onClick={() => { onPick(!selected); }}
        title={`${String(value)} ${truth} predicted as ${pred}: list them`}
        aria-label={`${String(value)} ${truth} predicted as ${pred}`}>
        {value}
      </button>
    </td>
  );
}
