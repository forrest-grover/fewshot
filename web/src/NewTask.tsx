import { useRef, useState } from "react";
import { api, type ModelInfo, type TaskDetail } from "./api";
import { EmbedderOptions } from "./ui";

/** The form for a new task, and importing one from a zip. */
export default function NewTask({ models, run, onCreated }: {
  models: ModelInfo | null; run: <T>(p: Promise<T>) => Promise<T | undefined>; onCreated: (t: TaskDetail) => void;
}) {
  const [name, setName] = useState("");
  const [embedder, setEmbedder] = useState("");
  const [busy, setBusy] = useState(false);
  const spec = embedder || (models?.embedders[0]?.spec ?? "");
  const importZip = useRef<HTMLInputElement>(null);
  return (
    <>
    <form
      className="new-task"
      onSubmit={(e) => {
        e.preventDefault();
        setBusy(true);
        void run(api.createTask(name.trim(), spec || undefined, "gda")).then((t) => {
          setBusy(false);
          if (t) onCreated(t);
        });
      }}
    >
      <h1>New task</h1>
      <label>
        <span>Name</span>
        <input value={name} onChange={(e) => { setName(e.target.value); }} placeholder="weld-defects" pattern="[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}" required autoFocus />
      </label>
      <label>
        <span>Embedder</span>
        <select value={spec} onChange={(e) => { setEmbedder(e.target.value); }}>
          <EmbedderOptions presets={models?.embedders ?? []} />
        </select>
        <small className="muted">{models?.embedders.find((m) => m.spec === spec)?.notes}</small>
      </label>
      <button type="submit" disabled={busy || !name.trim()}>{busy ? "Creating…" : "Create task"}</button>
    </form>
    <div className="new-task import">
      <h3>Import a task</h3>
      <p className="muted">A zip from Export or <code>fewshot export</code>.</p>
      <input ref={importZip} type="file" accept=".zip,application/zip" hidden onChange={(e) => {
        const f = e.target.files?.[0];
        e.target.value = "";
        if (!f) return;
        setBusy(true);
        void run(api.importTask(f, name.trim() || undefined)).then((t) => {
          setBusy(false);
          if (t) onCreated(t);
        });
      }} />
      <button className="secondary" disabled={busy} onClick={() => { importZip.current?.click(); }}>
        Import zip{name.trim() ? ` as ${name.trim()}` : ""}…
      </button>
    </div>
    </>
  );
}
