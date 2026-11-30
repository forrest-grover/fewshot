import { useEffect, useRef } from "react";
import { useFocusTrap } from "./keys";

const KEYS: [string, [string, string][]][] = [
  ["Everywhere", [
    ["Ctrl+Z", "Undo the task's last change"],
    ["Ctrl+Shift+Z / Ctrl+Y", "Redo"],
    ["←  →  (on the tabs)", "Switch tab"],
    ["?", "Show these keys"],
  ]],
  ["Examples", [
    ["1–9", "Move selected examples to that class"],
    ["Delete", "Delete selected examples"],
    ["Esc", "Clear selection"],
    ["Shift+click", "Select a range"],
    ["Drag", "Move to another class"],
    ["Ctrl+V", "Paste images or audio files into the class under the pointer"],
    ["Enter (on a thumbnail)", "Open it full size"],
  ]],
  ["Inbox", [
    ["Enter", "Accept the highlighted suggestion (or the ticked items')"],
    ["1–9", "Label the highlighted item (or the ticked ones) as that class"],
    ["Delete", "Dismiss it (or the ticked ones)"],
    ["x", "Tick or untick the highlighted item"],
    ["Shift+click", "Tick a range"],
    ["Esc", "Untick all"],
    ["←  →  /  j  k", "Move"],
    ["Home  /  End", "First / last item loaded"],
    ["Space", "View it full size"],
  ]],
  ["Predict", [
    ["Enter", "Add the highlighted item as its prediction"],
    ["1–9", "Add it as that class"],
    ["↑  ↓  /  j  k", "Move"],
    ["Ctrl+V", "Paste images or audio files to classify"],
  ]],
  ["Full-size viewer", [
    ["←  →", "Previous / next item"],
    ["Space", "Play or pause a sound"],
    ["Shift+←  →", "Move a sound 5 s back / on"],
    ["B", "Highlight mode: drag a box over what shows the class (right-drag a sound to move through it)"],
    ["1–9", "Move the example to that class"],
    ["Delete", "Delete it"],
    ["Esc", "Close"],
  ]],
];

/** The keyboard shortcuts, opened with "?". */
export default function Shortcuts({ onClose }: { onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useFocusTrap(box);
  const opener = useRef(document.activeElement); // read on the first render, before autoFocus moves it
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    const prev = opener.current;
    const on = (e: KeyboardEvent) => { if (e.key === "Escape" || e.key === "?") { e.preventDefault(); e.stopPropagation(); close.current(); } };
    window.addEventListener("keydown", on, true);
    return () => {
      window.removeEventListener("keydown", on, true);
      if (prev instanceof HTMLElement) prev.focus(); // back to the opener
    };
  }, []);
  return (
    <div className="modal-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={box} className="modal shortcuts" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts">
        <div className="row"><h2 className="modal-title">Keyboard shortcuts</h2><span className="spacer" />
          <button className="ghost small" aria-label="Close" onClick={onClose} autoFocus>×</button></div>
        {KEYS.map(([group, keys]) => (
          <section key={group}>
            <h3>{group}</h3>
            <dl>{keys.map(([k, what]) => <div key={k} className="row"><dt><kbd>{k}</kbd></dt><dd>{what}</dd></div>)}</dl>
          </section>
        ))}
      </div>
    </div>
  );
}
