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

/** A full-size image viewer (or player, for audio): ←/→ step through ``items``, Space plays or
 * pauses audio, Esc closes. */
export default function Lightbox({ items, index, onIndex, onClose, onKey, footer, onRegion }: Props) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLAudioElement>(null);
  useFocusTrap(box);
  const item = items[index] as LightboxItem | undefined;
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
        {item.audio && item.picture && (onRegion
          ? <RegionImage key={item.picture} src={item.picture} alt={`Spectrogram of ${item.title}`} region={item.region ?? null}
            onRegion={(r) => { onRegion(r, index); }} timeOnly />
          : <img className="lightbox-img spectrogram" src={item.picture} alt={`Spectrogram of ${item.title}`} />)}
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
 * then; a box at least ``MIN_REGION`` across goes to ``onRegion`` when the drag ends. With
 * ``timeOnly`` (a spectrogram) the box always spans the full height: only a stretch of time is picked. */
function RegionImage({ src, alt, region, onRegion, timeOnly = false }: {
  src: string; alt: string; region: number[] | null; onRegion: (r: number[]) => void; timeOnly?: boolean;
}) {
  const [drag, setDrag] = useState<{ from: [number, number]; to: [number, number] } | null>(null);
  const at = (e: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / (r.width || 1)), clamp((e.clientY - r.top) / (r.height || 1))];
  };
  const boxOf2 = (a: [number, number], b: [number, number]) => {
    const box = boxOf(a, b);
    return timeOnly ? [box[0], 0, box[2], 1] : box;
  };
  const shown = drag ? boxOf2(drag.from, drag.to) : region;
  return (
    <div className="region-stage">
      <div
        className={timeOnly ? "region-frame wide" : "region-frame"}
        data-testid="region-frame"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = at(e);
          setDrag({ from: p, to: p });
        }}
        onPointerMove={(e) => { if (drag) setDrag({ ...drag, to: at(e) }); }}
        onPointerUp={(e) => {
          if (!drag) return;
          const box = boxOf2(drag.from, at(e));
          setDrag(null);
          if (box[2] - box[0] >= MIN_REGION && box[3] - box[1] >= MIN_REGION) onRegion(box);
        }}
        onPointerCancel={() => { setDrag(null); }}
      >
        <img className={timeOnly ? "spectrogram" : "lightbox-img region-img"} src={src} alt={alt} draggable={false} />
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
