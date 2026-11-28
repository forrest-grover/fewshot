import type { TaskSummary } from "./api";
import { pct } from "./format";

/** Every task at a glance: size, inbox, last evaluation (and whether the task changed since), warnings. */
export default function Dashboard({ tasks }: { tasks: TaskSummary[] }) {
  if (!tasks.length) return null;
  return (
    <section className="dashboard">
      <h1>Tasks</h1>
      <div className="scroll-x">
        <table className="table task-table">
          <thead>
            <tr><th>Task</th><th className="num">Classes</th><th className="num">Examples</th><th className="num">Inbox</th><th className="num">Accuracy</th><th>Model</th></tr>
          </thead>
          <tbody>
            {tasks.map((t) => {
              const ev = t.last_evaluation;
              const stale = ev !== null && ev.revision !== t.revision;
              return (
                <tr key={t.name}>
                  <td>
                    <a className="task-link" href={`#/${encodeURIComponent(t.name)}/examples`}>{t.name}</a>
                    {t.warnings.map((w) => <div key={w} className="warn">{w}</div>)}
                  </td>
                  <td className="num">{t.n_classes}</td>
                  <td className="num">{t.n_examples}</td>
                  <td className="num">{t.n_inbox || ""}</td>
                  <td className="num">
                    {ev && ev.accuracy !== null
                      ? <span className={stale ? "muted" : ""} title={`${ev.method ?? ""} on ${ev.at.slice(0, 16).replace("T", " ")}${stale ? ", task changed since" : ""}`}>
                          {pct(ev.accuracy)}{stale ? "*" : ""}
                        </span>
                      : null}
                  </td>
                  <td className="muted small-text">{t.classifier}, {t.embedder}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
