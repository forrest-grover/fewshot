import { useEffect, useId, useRef, useState } from "react";
import { topModal, useFocusTrap } from "./keys";

export interface LightboxItem {
  url: string; // the image (large), or the audio file
  title: string;
  audio?: boolean; // played, not shown
  details?: string[]; // lines under the title: source, date, tags, note...
  region?: number[] | null; // the highlighted part, [left, top, right, bottom] as shares of the image
  picture?: string; // for audio, a spectrogram to show (and highlight a stretch on) above the player
}

/** Seconds of a clip its spectrogram spans at most (the server's ``audio.MAX_SECONDS``). */
export const SPECTROGRAM_SECONDS = 300;

/** Where ``player`` is, as a share of the spectrogram's width (which spans the clip's first
 * ``SPECTROGRAM_SECONDS``), kept up to date each frame while it plays; null until its length is known. */
function usePlayhead(player: React.RefObject<HTMLAudioElement | null>, url: string | undefined): number | null {
  const [at, setAt] = useState<number | null>(null);
  useEffect(() => {
    const el = player.current;
    setAt(null);
    if (!el) return;
    let frame = 0;
    const read = () => {
      const span = Math.min(el.duration, SPECTROGRAM_SECONDS);
      setAt(Number.isFinite(span) && span > 0 ? Math.min(1, el.currentTime / span) : null);
    };
    const tick = () => { read(); frame = requestAnimationFrame(tick); };
    const play = () => { cancelAnimationFrame(frame); tick(); };
    const stop = () => { cancelAnimationFrame(frame); read(); };
    const events = ["loadedmetadata", "durationchange", "timeupdate", "seeked"] as const;
    for (const e of events) el.addEventListener(e, read);
    el.addEventListener("play", play);
    el.addEventListener("pause", stop);
    el.addEventListener("ended", stop);
    read();
    return () => {
      cancelAnimationFrame(frame);
      for (const e of events) el.removeEventListener(e, read);
      el.removeEventListener("play", play);
      el.removeEventListener("pause", stop);
      el.removeEventListener("ended", stop);
    };
  }, [player, url]);
  return at;
}

interface Props {
  items: LightboxItem[];
  index: number;
  onIndex: (i: number) => void;
  onClose: () => void;
  /** Extra keys while open, e.g. 1-9 to relabel; return true if handled. */
  onKey?: (e: KeyboardEvent, index: number) => boolean;
  footer?: React.ReactNode;
  /** Given, a drag on the image highlights the part it covers (see ``RegionImage``). */
  onRegion?: (region: number[], index: number) => void;
}

/** Plays ``player`` from ``share`` of the way across its spectrogram. */
function seek(player: HTMLAudioElement | null, share: number) {
  if (!player || !Number.isFinite(player.duration)) return;
  player.currentTime = share * Math.min(player.duration, SPECTROGRAM_SECONDS);
  if (player.paused) void player.play().catch(() => { /* blocked or unreadable: the controls show it */ });
}

/** A full-size image viewer (or player, for audio): ←/→ step through ``items``, Space plays or
 * pauses audio, Esc closes. An audio clip's spectrogram shows where the player is, and a click on it
 * plays from there. */
export default function Lightbox({ items, index, onIndex, onClose, onKey, footer, onRegion }: Props) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLAudioElement>(null);
  useFocusTrap(box);
  const item = items[index] as LightboxItem | undefined;
  const playhead = usePlayhead(player, item?.audio ? item.url : undefined);
  const latest = useRef({ index, items, onIndex, onClose, onKey });
  latest.current = { index, items, onIndex, onClose, onKey };

  useEffect(() => {
    const prev = document.activeElement;
    box.current?.focus();
    // Captured before the page's own shortcuts, so they don't act on what is behind the viewer.
    const on = (e: KeyboardEvent) => {
      const { index: i, items: list } = latest.current;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const top = topModal();
      if (top && top !== box.current) return; // a dialog opened over the viewer has the keys
      const t = e.target instanceof Element ? e.target : null;
      if (e.key !== "Escape" && t?.closest("input, select, textarea")) return; // typing
      if ((e.key === "Enter" || e.key === " ") && t?.closest("button")) return; // pressing the button
      if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && t?.closest("audio")) return; // seeking in the player
      let handled = true;
      if (e.key === "Escape") latest.current.onClose();
      else if (e.key === "ArrowRight" || e.key === "j") latest.current.onIndex(Math.min(list.length - 1, i + 1));
      else if (e.key === "ArrowLeft" || e.key === "k") latest.current.onIndex(Math.max(0, i - 1));
      else if (e.key === " " && list[i]?.audio && player.current) {
        if (player.current.paused) void player.current.play().catch(() => { /* blocked or unreadable: the controls show it */ });
        else player.current.pause();
      }
      else handled = latest.current.onKey?.(e, i) ?? false;
      if (handled) { e.preventDefault(); e.stopPropagation(); }
    };
    window.addEventListener("keydown", on, true);
    return () => {
      window.removeEventListener("keydown", on, true);
      if (prev instanceof HTMLElement) prev.focus();
    };
  }, []);

  useEffect(() => { if (!item) onClose(); }, [item, onClose]);
  if (!item) return null;
  return (
    <div className="modal-backdrop lightbox" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={box} className="lightbox-box" role="dialog" aria-modal="true" data-allows-undo aria-labelledby={`${id}-title`} tabIndex={-1}>
        <div className="row lightbox-head">
          <strong id={`${id}-title`}>{item.title}</strong>
          <span className="muted">{index + 1} / {items.length}</span>
          <span className="spacer" />
          <button className="ghost small" aria-label="Previous" disabled={index === 0} onClick={() => { onIndex(index - 1); }}>←</button>
          <button className="ghost small" aria-label="Next" disabled={index === items.length - 1} onClick={() => { onIndex(index + 1); }}>→</button>
          <button className="ghost small" aria-label="Close" onClick={onClose}>×</button>
        </div>
        {item.audio && item.picture && (
          <RegionImage key={item.picture} src={item.picture} alt={`Spectrogram of ${item.title}`} region={item.region ?? null}
            onRegion={onRegion && ((r) => { onRegion(r, index); })} spectrogram playhead={playhead}
            onSeek={(share) => { seek(player.current, share); }} />
        )}
        {item.audio
          ? <audio ref={player} key={item.url} className="lightbox-audio" src={item.url} controls autoPlay aria-label={item.title} />
          : onRegion
            ? <RegionImage key={item.url} src={item.url} alt={item.title} region={item.region ?? null}
              onRegion={(r) => { onRegion(r, index); }} />
            : <img className="lightbox-img" src={item.url} alt={item.title} />}
        {item.details && item.details.length > 0 && (
          <div className="muted lightbox-details">{item.details.map((d, i) => <div key={i}>{d}</div>)}</div>
        )}
        {footer}
      </div>
    </div>
  );
}

/** Least width and height of a highlight, as a share of the image's (the server's MIN_REGION). */
const MIN_REGION = 0.02;
const clamp = (v: number) => Math.min(1, Math.max(0, v));

/** ``[left, top, right, bottom]`` of the box between two corners, each 0 to 1. */
function boxOf(a: [number, number], b: [number, number]): number[] {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
}

/** An image on which dragging draws a box, shown over it with ``region`` (the saved one) until
 * then; a box at least ``MIN_REGION`` across goes to ``onRegion`` when the drag ends. A
 * ``spectrogram`` (a stretch of time over a band of pitches) is stretched to the viewer's width;
 * ``playhead`` (a share of the width) is drawn as a line, and a click (a press that moves less than
 * ``MIN_REGION`` across) goes to ``onSeek`` with the share of the width it was at. */
function RegionImage({ src, alt, region, onRegion, spectrogram = false, playhead = null, onSeek }: {
  src: string; alt: string; region: number[] | null; onRegion?: (r: number[]) => void; spectrogram?: boolean;
  playhead?: number | null; onSeek?: (share: number) => void;
}) {
  const [drag, setDrag] = useState<{ from: [number, number]; to: [number, number] } | null>(null);
  const at = (e: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / (r.width || 1)), clamp((e.clientY - r.top) / (r.height || 1))];
  };
  const shown = drag ? boxOf(drag.from, drag.to) : region;
  return (
    <div className="region-stage">
      <div
        className={spectrogram ? "region-frame wide" : "region-frame"}
        data-testid="region-frame"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = at(e);
          setDrag({ from: p, to: p });
        }}
        onPointerMove={(e) => { if (drag && onRegion) setDrag({ ...drag, to: at(e) }); }}
        onPointerUp={(e) => {
          if (!drag) return;
          const to = at(e);
          const box = boxOf(drag.from, to);
          setDrag(null);
          if (onRegion && box[2] - box[0] >= MIN_REGION && box[3] - box[1] >= MIN_REGION) onRegion(box);
          else if (onSeek && Math.abs(to[0] - drag.from[0]) < MIN_REGION) onSeek(to[0]);
        }}
        onPointerCancel={() => { setDrag(null); }}
      >
        <img className={spectrogram ? "spectrogram" : "lightbox-img region-img"} src={src} alt={alt} draggable={false} />
        {playhead !== null && (
          <div className="playhead" data-testid="playhead" style={{ left: `${String(playhead * 100)}%` }} />
        )}
        {shown && (
          <div className="region-box" data-testid="region-box" style={{
            left: `${String(shown[0] * 100)}%`, top: `${String(shown[1] * 100)}%`,
            width: `${String((shown[2] - shown[0]) * 100)}%`, height: `${String((shown[3] - shown[1]) * 100)}%`,
          }} />
        )}
      </div>
    </div>
  );
}
