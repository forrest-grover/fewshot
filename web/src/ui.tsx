import { Component, memo, useRef, useState, type ReactNode } from "react";
import type { Job } from "./api";
import { ACCEPT, dropFailed, filesFromDrop, ofMedia, type Media, type Unreadable } from "./files";
import { prob, SCORE_HELP, things } from "./format";
import { usePollJob } from "./pollJob";

export function DropZone(props: {
  /** The files dropped or chosen, and those of a drop that couldn't be read (called if there are any). */
  onFiles: (files: File[], unreadable: Unreadable[]) => void;
  children?: ReactNode;
  compact?: boolean;
  disabled?: boolean;
  media?: Media; // what it takes (default images)
}) {
  const media = props.media ?? "image";
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const accept = (fs: File[], couldntRead: Unreadable[] = []) => {
    const { files, unreadable } = ofMedia({ files: fs, unreadable: couldntRead }, media);
    if (files.length || unreadable.length) props.onFiles(files, unreadable);
  };
  const hasFiles = (dt: DataTransfer) => dt.types.includes("Files"); // not a dragged thumbnail
  return (
    <div
      className={`drop ${over ? "over" : ""} ${props.compact ? "compact" : ""} ${props.disabled ? "disabled" : ""}`}
      onDragOver={(e) => { if (hasFiles(e.dataTransfer)) { e.preventDefault(); setOver(true); } }}
      onDragLeave={(e) => {
        // Moving onto a child (the text, a button) fires dragleave too: only leaving the zone counts.
        if (!(e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget))) setOver(false);
      }}
      onDrop={(e) => {
        setOver(false);
        if (!hasFiles(e.dataTransfer)) return;
        e.preventDefault();
        e.stopPropagation(); // handled here, not again by an enclosing drop target
        if (!props.disabled) {
          void filesFromDrop(e.dataTransfer).then((d) => { accept(d.files, d.unreadable); }, (err: unknown) => { accept([], dropFailed(err)); });
        }
      }}
      onClick={() => { if (!props.disabled) input.current?.click(); }}
      role="button"
      tabIndex={0}
      aria-disabled={props.disabled ?? false}
      onKeyDown={(e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault(); // Space would otherwise scroll the page
        if (!props.disabled) input.current?.click();
      }}
    >
      <input
        ref={input}
        type="file"
        accept={ACCEPT[media]}
        multiple
        hidden
        onChange={(e) => { accept(Array.from(e.target.files ?? [])); e.target.value = ""; }}
      />
      {props.children ?? `Drop ${things(media)} or folders here, or click to choose`}
    </div>
  );
}

export function Bar({ value, label, strong }: { value: number; label: string; strong?: boolean }) {
  return (
    <div className={`bar ${strong ? "strong" : ""}`}>
      <span className="bar-label" title={label}>{label}</span>
      <span className="bar-track"><span className="bar-fill" style={{ width: `${String(Math.max(0, Math.min(1, value)) * 100)}%` }} /></span>
      <span className="bar-value" title={SCORE_HELP}>{prob(value)}</span>
    </div>
  );
}

/** A menu of class names (numbered 1–9 if ``numbered``) whose ``onPick`` gets the class chosen.
 * Until it is pressed or focused it holds only the current option (and ``placeholder``), so a page
 * of hundreds of them doesn't build hundreds of full class lists. */
export const ClassSelect = memo(function ClassSelect({ value = "", classes, placeholder, numbered, exclude, onPick, ...rest }: {
  value?: string; classes: string[]; placeholder?: string; numbered?: boolean; exclude?: string;
  onPick: (name: string) => void; disabled?: boolean; className?: string; "aria-label": string;
}) {
  const [full, setFull] = useState(false);
  const open = () => { if (!full) setFull(true); };
  return (
    <select {...rest} value={value} onMouseDown={open} onFocus={open} onTouchStart={open}
      onChange={(e) => { if (e.target.value) onPick(e.target.value); }}>
      {placeholder !== undefined && <option value="">{placeholder}</option>}
      {classes.map((c, i) => (c === exclude || (!full && c !== value) ? null : (
        <option key={c} value={c}>{numbered && i < 9 ? `${String(i + 1)} · ` : ""}{c}</option>
      )))}
    </select>
  );
});

/** Polls job ``id`` while mounted (see usePollJob); renders nothing. */
export function JobPoller<T>({ id, onJob, onError }: { id: string; onJob: (j: Job<T>) => void; onError: (e: Error) => void }) {
  usePollJob<T>(id, onJob, onError);
  return null;
}

export function ErrorBox({ error, onClose }: { error: string | null; onClose: () => void }) {
  if (!error) return null;
  return (
    <div className="error" role="alert">
      <span>{error}</span>
      <button className="ghost" onClick={onClose} aria-label="Dismiss">×</button>
    </div>
  );
}

/** Shows what went wrong, with a way to reload, if rendering ``children`` throws: rather than a blank page. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };
  static getDerivedStateFromError(error: unknown) { return { error: error instanceof Error ? error : new Error(String(error)) }; }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="error" role="alert">
        <span>Something went wrong: {this.state.error.message}</span>
        <button onClick={() => { location.reload(); }}>Reload</button>
      </div>
    );
  }
}

/** A 12 px pencil, drawn in the current text colour. */
export function EditIcon() {
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" className="icon">
      <path d="M8.5 1.5l2 2L4 10H2V8z" fill="none" stroke="currentColor" strokeWidth="1.2" strokeLinejoin="round" />
    </svg>
  );
}

/** A play/pause button for the audio at ``src`` (an example's file, or a blob: URL), with its
 * ``name`` unless ``compact``. Starting one pauses any other clip playing on the page. The file is
 * fetched only when played. */
export const AudioClip = memo(function AudioClip({ src, name, compact }: { src: string; name: string; compact?: boolean }) {
  const ref = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const toggle = (e: React.SyntheticEvent) => {
    e.stopPropagation(); // not also a click on the tile around it
    const a = ref.current;
    if (!a) return;
    if (!a.paused) { a.pause(); return; }
    document.querySelectorAll("audio").forEach((x) => { if (x !== a) x.pause(); });
    void a.play().catch(() => { setPlaying(false); });
  };
  return (
    <span className={`audio-clip${compact ? " compact" : ""}`}>
      <button type="button" className="ghost small play" onClick={toggle} onKeyDown={(e) => { e.stopPropagation(); }}
        aria-label={`${playing ? "Pause" : "Play"} ${name}`} aria-pressed={playing}>
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
          {playing ? <path d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor" /> : <path d="M4 2.5v11l9-5.5z" fill="currentColor" />}
        </svg>
      </button>
      {!compact && <span className="audio-name" title={name}>{name}</span>}
      <audio ref={ref} src={src} preload="none" onPlay={() => { setPlaying(true); }}
        onPause={() => { setPlaying(false); }} onEnded={() => { setPlaying(false); }} />
    </span>
  );
});

/** ``<option>``s for embedder ``presets``, grouped into those for images and those for audio. */
export function EmbedderOptions({ presets }: { presets: readonly { spec: string; label: string; media: Media }[] }) {
  return (["image", "audio"] as const).map((m) => presets.some((p) => p.media === m) && (
    <optgroup key={m} label={m === "audio" ? "Audio" : "Images"}>
      {presets.filter((p) => p.media === m).map((p) => <option key={p.spec} value={p.spec}>{p.label}</option>)}
    </optgroup>
  ));
}
