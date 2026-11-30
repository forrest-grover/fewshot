import { useEffect, useId, useRef, useState } from "react";
import { clock } from "./format";
import { topModal, useFocusTrap } from "./keys";

export interface LightboxItem {
  url: string; // the image (large), or the audio file
  title: string;
  audio?: boolean; // played, not shown
  details?: string[]; // lines under the title: source, date, tags, note...
  picture?: string; // for audio, a spectrogram to show above the player, which seeks in it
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
 * seek bar: it shows where the player is, and a press or drag on it plays from there. */
export default function Lightbox({ items, index, onIndex, onClose, onKey, footer }: Props) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  const player = useRef<HTMLAudioElement>(null);
  useFocusTrap(box);
  const item = items[index] as LightboxItem | undefined;
  const playing = usePlayer(player, item?.audio ? item.url : undefined);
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
      const audio = list[i]?.audio ? player.current : null;
      if (e.key === "Escape") latest.current.onClose();
      else if (e.shiftKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
        if (audio) audio.currentTime = Math.max(0, audio.currentTime + (e.key === "ArrowLeft" ? -1 : 1) * STEP_SECONDS);
      }
      else if (e.key === "ArrowRight" || e.key === "j") latest.current.onIndex(Math.min(list.length - 1, i + 1));
      else if (e.key === "ArrowLeft" || e.key === "k") latest.current.onIndex(Math.max(0, i - 1));
      else if (e.key === " " && audio) toggle(audio);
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
          <Spectrogram key={item.picture} src={item.picture} alt={`Spectrogram of ${item.title}`} playhead={playing.at}
            onSeek={(share) => { seek(player.current, share); }} />
        )}
        {item.audio
          // With a spectrogram to seek on, the bar below is its controls.
          ? <audio ref={player} key={item.url} className={item.picture ? undefined : "lightbox-audio"} src={item.url}
            controls={!item.picture} autoPlay aria-label={item.title} />
          : <img className="lightbox-img" src={item.url} alt={item.title} />}
        {item.audio && item.picture && (
          <div className="row lightbox-tools">
            <button className="small player-toggle" aria-label={playing.playing ? "Pause" : "Play"}
              onClick={() => { toggle(player.current); }}>{playing.playing ? "❚❚" : "▶"}</button>
            <span className="muted player-time">{clock(playing.time)} / {clock(playing.duration)}</span>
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

const clamp = (v: number) => Math.min(1, Math.max(0, v));

/** An audio clip's spectrogram, stretched to the viewer's width (time, not its pixels, is what it
 * shows), as the player's seek bar: ``playhead`` (a share of the width) is drawn on it as a line,
 * and a left press and drag goes to ``onSeek`` all the way (the share of the width it is at). */
function Spectrogram({ src, alt, playhead, onSeek }: {
  src: string; alt: string; playhead: number | null; onSeek: (share: number) => void;
}) {
  const [scrubbing, setScrubbing] = useState(false);
  const at = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return clamp((e.clientX - r.left) / (r.width || 1));
  };
  return (
    <div className="spectrogram-stage">
      <div
        className="spectrogram-frame"
        data-testid="spectrogram-frame"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          setScrubbing(true);
          onSeek(at(e));
        }}
        onPointerMove={(e) => { if (scrubbing) onSeek(at(e)); }}
        onPointerUp={() => { setScrubbing(false); }}
        onPointerCancel={() => { setScrubbing(false); }}
      >
        <img className="spectrogram" src={src} alt={alt} draggable={false} />
        {playhead !== null && (
          <div className="playhead" data-testid="playhead" style={{ left: `${String(playhead * 100)}%` }} />
        )}
      </div>
    </div>
  );
}
