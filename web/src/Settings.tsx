import { useState } from "react";
import { api, type ModelInfo, type TaskDetail } from "./api";
import { afterSave, formOf, pickClassifier, settingsPatch, type Edits, type SettingsForm } from "./settingsForm";
import { things } from "./format";
import { EmbedderOptions } from "./ui";

interface Props {
  task: TaskDetail; models: ModelInfo | null; setTask: (t: TaskDetail) => void;
  run: <T>(p: Promise<T>) => Promise<T | undefined>; onDeleted: () => void; onRenamed: (t: TaskDetail) => void;
  /** Told of a rename as it starts, with a promise that settles once it is made and applied. */
  onRenaming?: (done: Promise<unknown>) => void;
  onDuplicated: (t: TaskDetail) => void;
}

const PARAMS: Record<string, { key: string; label: string; help: string; def: number }[]> = {
  prototype: [{ key: "scale", label: "Scale", help: "Sharpness of similarity scores (default 30)", def: 30 }],
  knn: [
    { key: "k", label: "k", help: "Neighbours that vote (default 5)", def: 5 },
    { key: "scale", label: "Scale", help: "Sharpness of neighbour weights (default 30)", def: 30 },
  ],
  logreg: [{ key: "C", label: "C", help: "Inverse regularisation strength (default 10)", def: 10 }],
};

export default function Settings({ task, models, setTask, run, onDeleted, onRenamed, onRenaming, onDuplicated }: Props) {
  // Only fields the user changed are held here; the rest show the saved task as it is now.
  const [edits, setEdits] = useState<Edits>({});
  const [newName, setNewName] = useState(task.name);
  const [copyName, setCopyName] = useState(`${task.name}-copy`);
  const [copyExamples, setCopyExamples] = useState(true);
  const [saving, setSaving] = useState(false);

  // Another task (or this one renamed, or made again under its name elsewhere): start over. Done
  // during render rather than in an effect:
  // https://react.dev/learn/you-might-not-need-an-effect#adjusting-some-state-when-a-prop-changes
  const formOfTask = `${task.name}\u0000${task.uid}`;
  const [formTask, setFormTask] = useState(formOfTask);
  if (formTask !== formOfTask) {
    setFormTask(formOfTask);
    setEdits({}); setNewName(task.name); setCopyName(`${task.name}-copy`);
  }
  const form: SettingsForm = { ...formOf(task), ...edits };
  const edit = (e: Edits) => { setEdits((old) => ({ ...old, ...e })); };
  const { embedder, classifier, params, textWeight, reject, rejectZero, flip, names, temperature, cropSearch } = form;

  // A task holding files keeps to embedders of their kind (the server refuses the other kind).
  const held = task.examples.length > 0 || task.inbox_count > 0;
  const presets = (models?.embedders ?? []).filter((p) => !held || p.media === task.media);
  const isPreset = presets.some((p) => p.spec === embedder);
  // The server knows about custom registered embedders; fall back to the spec prefix for a typed-in spec.
  const supportsText = embedder === task.embedder
    ? task.supports_text
    : presets.find((p) => p.spec === embedder)?.supports_text ?? /^(openclip|clap):/.test(embedder);
  // The server's audio backends (fewshot.embedders.AUDIO_BACKENDS).
  const audio = embedder === task.embedder ? task.media === "audio"
    : presets.find((p) => p.spec === embedder)?.media === "audio" || /^(clap|whisper):/.test(embedder);

  const { patch: asked, problems } = settingsPatch(task, form);
  // Mirror-image averaging is for images: an audio embedder turns it off (its box is hidden).
  const patch = audio && task.flip ? { ...asked, flip: false } : asked;
  const dirty = Object.keys(patch).length > 0;

  const canSave = !saving && dirty && !!embedder && problems.length === 0;
  const save = async () => {
    const sent = edits;
    setSaving(true);
    const t = await run(api.updateTask(task.name, patch));
    setSaving(false);
    if (t) {
      setEdits((cur) => afterSave(cur, sent)); // keep anything typed while it was saving
      setTask(t);
    }
  };

  return (
    <div className="settings">
      <label>
        <span>Embedder</span>
        <select value={isPreset ? embedder : "__custom"} onChange={(e) => { edit({ embedder: e.target.value === "__custom" ? "" : e.target.value }); }}>
          <EmbedderOptions presets={presets} />
          <option value="__custom">Custom spec…</option>
        </select>
        {!isPreset && <input value={embedder} onChange={(e) => { edit({ embedder: e.target.value }); }} placeholder="openclip:ViT-B-16@laion2b_s34b_b88k or timm:<model>" />}
        <small className="muted">{presets.find((p) => p.spec === embedder)?.notes ?? "Any open_clip (openclip:<arch>@<pretrained>) or timm (timm:<model>) model, or for audio a CLAP (clap:<repo>) or Whisper (whisper:<repo>) model."}</small>
      </label>

      <label>
        <span>Classifier</span>
        <select value={classifier} onChange={(e) => { const c = e.target.value; setEdits((old) => pickClassifier(old, task, c)); }}>
          <option value="gda">GDA</option>
          <option value="prototype">Nearest centroid</option>
          <option value="knn">k nearest neighbours</option>
          <option value="logreg">Logistic regression</option>
        </select>
        <small className="muted">GDA is the most accurate.</small>
      </label>

      {(PARAMS[classifier] ?? []).map((p) => (
        <label key={p.key}>
          <span>{p.label}</span>
          <input type="text" inputMode="decimal" value={params[p.key] ?? ""} placeholder={String(p.def)}
            onChange={(e) => { edit({ params: { ...params, [p.key]: e.target.value } }); }} />
          <small className="muted">{p.help}</small>
        </label>
      ))}

      <label className={supportsText ? "" : "disabled"}>
        <span>Text weight: {textWeight.toFixed(2)}</span>
        <input type="range" min={0} max={3} step={0.05} value={textWeight} disabled={!supportsText}
          onChange={(e) => { edit({ textWeight: Number(e.target.value) }); }} />
        <small className="muted">{supportsText
          ? "Weight of class descriptions against the examples. 0 ignores them."
          : "This embedder doesn't read text."}</small>
      </label>

      <label>
        <span>Reject below similarity</span>
        <input type="text" inputMode="decimal" value={reject} placeholder="off" onChange={(e) => { edit({ reject: e.target.value }); }} />
        <small className="muted">
          Anything below this is labelled unknown. Evaluate suggests a value.
          {task.classes.some((c) => c.reject_below !== null) && (
            <> Overridden for {task.classes
              .filter((c) => c.reject_below !== null).map((c) => `${c.name} ${String(c.reject_below)}`).join(", ")}.</>
          )}
        </small>
      </label>

      <label className={supportsText ? "" : "disabled"}>
        <span>Reject below similarity, zero-shot</span>
        <input type="text" inputMode="decimal" value={rejectZero} placeholder="off" disabled={!supportsText}
          onChange={(e) => { edit({ rejectZero: e.target.value }); }} />
        <small className="muted">For classes with a description and no examples. Usually around 0.2.</small>
      </label>

      <label>
        <span>Confidence temperature</span>
        <input type="text" inputMode="decimal" value={temperature} placeholder="none (1)" onChange={(e) => { edit({ temperature: e.target.value }); }} />
        <small className="muted">Rescales confidence without changing predictions. Evaluate suggests a value.</small>
      </label>

      <label>
        <span>{audio ? "Window search" : "Crop search"}</span>
        <select value={cropSearch} onChange={(e) => { edit({ cropSearch: e.target.value as typeof cropSearch }); }}>
          <option value="auto">Auto: combined when an example is highlighted, else off</option>
          <option value="combined">Combined: whole {audio ? "clip" : "image"} plus best {audio ? "window" : "crop"}</option>
          <option value="best">Best {audio ? "window" : "crop"} only</option>
          <option value="off">Off</option>
        </select>
        <small className="muted">{audio
          ? "Also hears each clip to predict as 3 half-length windows, so a short sound in a long clip matches its highlighted examples. Predicting takes about 4 times as long."
          : "Also looks at each image to predict as 9 half-size crops, so a small object in a busy scene matches its highlighted examples. Predicting takes about 9 times as long. Best crop only does better in cluttered scenes and worse where the object fills the image."}</small>
      </label>

      {!audio && (
        <label className="check">
          <input type="checkbox" checked={flip} onChange={(e) => { edit({ flip: e.target.checked }); }} />
          <span>Average each image with its mirror image</span>
          <small className="muted check-help">Slightly more accurate for most photos. Embedding takes twice as long.</small>
        </label>
      )}

      {supportsText && (
        <label className="check">
          <input type="checkbox" checked={names} onChange={(e) => { edit({ names: e.target.checked }); }} />
          <span>Use class names as descriptions</span>
          <small className="muted check-help">Helps when names are real words and there are few examples.</small>
        </label>
      )}

      {problems.length > 0 && <div className="error" role="alert"><span>{problems.join(". ")}.</span></div>}
      <div className="row">
        {/* Never disabled, which would drop the focus to the page once saved: it does nothing then. */}
        <button onClick={() => { if (canSave) void save(); }} aria-disabled={!canSave}>{saving ? "Saving…" : "Save settings"}</button>
        {dirty && !saving && (
          <>
            <span className="muted">Unsaved changes</span>
            <button className="ghost small" onClick={() => { setEdits({}); }}>Discard</button>
          </>
        )}
      </div>

      <hr />
      <form className="row" onSubmit={(e) => {
        e.preventDefault();
        const done = run(api.rename(task.name, newName.trim())).then((t) => { if (t) onRenamed(t); });
        onRenaming?.(done); // uploads to the task wait for it, rather than be sent to the old name
        void done;
      }}>
        <label className="grow">
          <span>Task name</span>
          <input value={newName} onChange={(e) => { setNewName(e.target.value); }} pattern="[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}" required />
        </label>
        <button type="submit" className="secondary" disabled={!newName.trim() || newName.trim() === task.name}>Rename</button>
      </form>
      <form className="row" onSubmit={(e) => {
        e.preventDefault();
        void run(api.duplicate(task.name, copyName.trim(), copyExamples)).then((t) => { if (t) onDuplicated(t); });
      }}>
        <label className="grow">
          <span>Copy as</span>
          <input value={copyName} onChange={(e) => { setCopyName(e.target.value); }} pattern="[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}" required />
        </label>
        <label className="check inline">
          <input type="checkbox" checked={copyExamples} onChange={(e) => { setCopyExamples(e.target.checked); }} />
          <span>with examples</span>
        </label>
        <button type="submit" className="secondary" disabled={!copyName.trim()}>Duplicate</button>
      </form>
      <div className="row">
        <a className="button secondary" href={api.exportUrl(task.name)} download={`${task.name}.zip`}>Export as zip</a>
      </div>
      <hr />
      <div className="row">
        <button className="danger" onClick={() => {
          if (confirm(`Delete task "${task.name}" and all ${things(task.media, task.examples.length)}? This cannot be undone.`)) {
            void run(api.deleteTask(task.name).then(() => true)).then((ok) => { if (ok) onDeleted(); });
          }
        }}>Delete task</button>
      </div>
    </div>
  );
}
