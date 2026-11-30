import { useEffect, useId, useRef, useState } from "react";
import { clock } from "./format";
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

/** What the viewer's player is doing: where it is as a share of the spectrogram's width (which spans
 * the clip's first ``SPECTROGRAM_SECONDS``; null until its length is known), its time and length in
 * seconds, and whether it plays. */
interface PlayerState { at: number | null; time: number; duration: number; playing: boolean }
const IDLE: PlayerState = { at: null, time: 0, duration: 0, playing: false };

/** ``player``'s state, kept up to date each frame while it plays. */
function usePlayer(player: React.RefObject<HTMLAudioElement | null>, url: string | undefined): PlayerState {
  const [state, setState] = useState<PlayerState>(IDLE);
  useEffect(() => {
    const el = player.current;
    setState(IDLE);
    if (!el) return;
    let frame = 0;
    const read = () => {
      const span = Math.min(el.duration, SPECTROGRAM_SECONDS);
      const known = Number.isFinite(span) && span > 0;
      setState({ at: known ? Math.min(1, el.currentTime / span) : null, time: el.currentTime,
        duration: known ? el.duration : 0, playing: !el.paused });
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
  return state;
}

interface Props {
  items: LightboxItem[];
  index: number;
  onIndex: (i: number) => void;
  onClose: () => void;
  /** Extra keys while open, e.g. 1-9 to relabel; return true if handled. */
  onKey?: (e: KeyboardEvent, index: number) => boolean;
  footer?: React.ReactNode;
  /** Given, the viewer has a highlight mode (the Highlight button, or B) in which a drag on the
   * image highlights the part it covers (see ``RegionImage``), and a Clear button (null). */
  onRegion?: (region: number[] | null, index: number) => void;
}

/** Plays ``player`` from ``share`` of the way across its spectrogram. */
function seek(player: HTMLAudioElement | null, share: number) {
  if (!player || !Number.isFinite(player.duration)) return;
  player.currentTime = share * Math.min(player.duration, SPECTROGRAM_SECONDS);
  if (player.paused) play(player);
}

function play(player: HTMLAudioElement) {
  void player.play().catch(() => { /* blocked or unreadable: the time stays at 0 */ });
}

/** Plays ``player`` if it is paused, else pauses it. */
function toggle(player: HTMLAudioElement | null) {
  if (!player) return;
  if (player.paused) play(player);
  else player.pause();
}

/** How much Shift+←/→ moves the player, in seconds. */
const STEP_SECONDS = 5;

/** A full-size image viewer (or player, for audio): ←/→ step through ``items``, Space plays or
 * pauses audio, Shift+←/→ move it 5 s, Esc closes. An audio clip's spectrogram is its player's
 * seek bar: it shows where the player is, and a press on it plays from there. With ``onRegion``,
 * B (or the Highlight button) toggles highlight mode, in which a left drag highlights and a right
 * drag on a spectrogram moves the player; it stays on from item to item. */
export default function Lightbox({ items, index, onIndex, onClose, onKey, footer, onRegion }: Props) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLAudioElement>(null);
  useFocusTrap(box);
  const item = items[index] as LightboxItem | undefined;
  const playing = usePlayer(player, item?.audio ? item.url : undefined);
  const [drawing, setDrawing] = useState(false);
  const latest = useRef({ index, items, onIndex, onClose, onKey, onRegion });
  latest.current = { index, items, onIndex, onClose, onKey, onRegion };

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
      const audio = list[i]?.audio ? player.current : null;
      if (e.key === "Escape") latest.current.onClose();
      else if (e.shiftKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        if (audio) audio.currentTime = Math.max(0, audio.currentTime + (e.key === "ArrowLeft" ? -1 : 1) * STEP_SECONDS);
      }
      else if (e.key === "ArrowRight" || e.key === "j") latest.current.onIndex(Math.min(list.length - 1, i + 1));
      else if (e.key === "ArrowLeft" || e.key === "k") latest.current.onIndex(Math.max(0, i - 1));
      else if (e.key === " " && audio) toggle(audio);
      else if ((e.key === "b" || e.key === "B") && latest.current.onRegion) setDrawing((on) => !on);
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
            onRegion={drawing && onRegion ? (r) => { onRegion(r, index); } : undefined} spectrogram playhead={playing.at}
            onSeek={(share) => { seek(player.current, share); }} />
        )}
        {item.audio
          // With a spectrogram to seek on, the bar below is its controls.
          ? <audio ref={player} key={item.url} className={item.picture ? undefined : "lightbox-audio"} src={item.url}
            controls={!item.picture} autoPlay aria-label={item.title} />
          : onRegion
            ? <RegionImage key={item.url} src={item.url} alt={item.title} region={item.region ?? null}
              onRegion={drawing ? (r) => { onRegion(r, index); } : undefined} />
            : <img className="lightbox-img" src={item.url} alt={item.title} />}
        {(onRegion !== undefined || (item.audio === true && item.picture !== undefined)) && (
          <div className="row lightbox-tools">
            {item.audio && item.picture && <>
              <button className="small player-toggle" aria-label={playing.playing ? "Pause" : "Play"}
                onClick={() => { toggle(player.current); }}>{playing.playing ? "❚❚" : "▶"}</button>
              <span className="muted player-time">{clock(playing.time)} / {clock(playing.duration)}</span>
            </>}
            <span className="spacer" />
            {onRegion && (
              <div className="highlight-tools" role="group" aria-label="Highlight">
                <button className={drawing ? "small" : "small ghost"} aria-pressed={drawing}
                  title="Drag on the picture to box what shows the class (B)"
                  onClick={() => { setDrawing((on) => !on); }}>Highlight</button>
                <button className="small ghost" aria-label="Clear highlight" disabled={!item.region}
                  onClick={() => { onRegion(null, index); }}>Clear</button>
              </div>
            )}
          </div>
        )}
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

/** An image with ``region`` (the saved highlight) drawn over it. With ``onRegion``, a left drag
 * draws a box, and one at least ``MIN_REGION`` wide and tall goes to ``onRegion`` when the drag ends.
 * With ``onSeek``, a press and drag goes to ``onSeek`` all the way (the share of the width it is
 * at), to scrub: with the left button, or with the right one while boxes are drawn. A
 * ``spectrogram`` (a stretch of time over a band of pitches) is stretched to the viewer's width, and
 * ``playhead`` (a share of the width) is drawn on it as a line. */
function RegionImage({ src, alt, region, onRegion, spectrogram = false, playhead = null, onSeek }: {
  src: string; alt: string; region: number[] | null; onRegion?: (r: number[]) => void; spectrogram?: boolean;
  playhead?: number | null; onSeek?: (share: number) => void;
}) {
  // ``scrub``: this drag seeks rather than draws.
  const [drag, setDrag] = useState<{ from: [number, number]; to: [number, number]; scrub: boolean } | null>(null);
  const scrubButton = onSeek ? (onRegion ? 2 : 0) : -1;
  const at = (e: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / (r.width || 1)), clamp((e.clientY - r.top) / (r.height || 1))];
  };
  const shown = drag && !drag.scrub ? boxOf(drag.from, drag.to) : region;
  return (
    <div className="region-stage">
      <div
        className={["region-frame", spectrogram && "wide", onRegion ? "drawing" : onSeek && "scrub"].filter(Boolean).join(" ")}
        data-testid="region-frame"
        // The right button scrubs while boxes are drawn, so it opens no menu there.
        onContextMenu={(e) => { if (scrubButton === 2) e.preventDefault(); }}
        onPointerDown={(e) => {
          const scrub = e.button === scrubButton;
          if (!scrub && !(e.button === 0 && onRegion)) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          const p = at(e);
          setDrag({ from: p, to: p, scrub });
          if (scrub) onSeek?.(p[0]);
        }}
        onPointerMove={(e) => {
          if (!drag) return;
          const p = at(e);
          if (drag.scrub) onSeek?.(p[0]);
          else setDrag({ ...drag, to: p });
        }}
        onPointerUp={(e) => {
          if (!drag) return;
          setDrag(null);
          if (drag.scrub) return;
          const box = boxOf(drag.from, at(e));
          if (box[2] - box[0] >= MIN_REGION && box[3] - box[1] >= MIN_REGION) onRegion?.(box);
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
