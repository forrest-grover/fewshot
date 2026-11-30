import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Lightbox, { SPECTROGRAM_SECONDS } from "./Lightbox";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

// jsdom has no PointerEvent: without one, the events fired carry no button or coordinates.
if (!("PointerEvent" in window)) {
  class PointerEvent extends MouseEvent {
    pointerId: number;
    constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerId = init.pointerId ?? 0; }
  }
  Object.assign(window, { PointerEvent });
}

/** Make the spectrogram 200x100 at the page's origin, and give jsdom pointer capture. */
function frameOf(): HTMLElement {
  const frame = screen.getByTestId("spectrogram-frame");
  frame.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 100, right: 200, bottom: 100, x: 0, y: 0, toJSON: () => ({}) });
  frame.setPointerCapture = vi.fn();
  return frame;
}

describe("spectrogram playhead", () => {
  const clip = { url: "/a.wav", title: "cat: a.wav", audio: true, picture: "/a.png" };
  /** The viewer's player, as long as ``seconds``, at ``at`` seconds in. */
  function player(seconds: number, at: number, paused = true): HTMLAudioElement {
    const el = audioOf();
    Object.defineProperty(el, "duration", { configurable: true, value: seconds });
    Object.defineProperty(el, "paused", { configurable: true, value: paused });
    el.currentTime = at;
    return el;
  }
  /** The viewer's audio player. */
  function audioOf(): HTMLAudioElement {
    const el = document.querySelector("audio");
    if (!el) throw new Error("no player");
    return el;
  }
  const line = () => screen.queryByTestId("playhead")?.style.left;

  it("shows where the player is once the clip's length is known, and follows it as it plays", () => {
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    expect(line()).toBeUndefined();
    const el = player(10, 2.5);
    fireEvent.loadedMetadata(el);
    expect(line()).toBe("25%");
    const frames = vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    el.currentTime = 5;
    fireEvent.play(el);
    expect(line()).toBe("50%");
    expect(frames).toHaveBeenCalled();
    el.currentTime = 6;
    fireEvent.pause(el);
    expect(line()).toBe("60%");
    el.currentTime = 10;
    fireEvent.ended(el);
    expect(line()).toBe("100%");
  });

  it("spans only the first part of a long clip that the spectrogram draws", () => {
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    const el = player(SPECTROGRAM_SECONDS * 2, SPECTROGRAM_SECONDS / 2);
    fireEvent.timeUpdate(el);
    expect(line()).toBe("50%");
    el.currentTime = SPECTROGRAM_SECONDS * 1.5;
    fireEvent.seeked(el);
    expect(line()).toBe("100%");
  });

  it("scrubs through the clip as the pointer is dragged with the left button, and not before it has loaded", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockRejectedValue(new Error("blocked"));
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    const el = audioOf();
    const press = (frame: HTMLElement, x: number) => {
      fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: x, clientY: 50 });
      fireEvent.pointerUp(frame, { pointerId: 1, clientX: x, clientY: 50 });
    };
    press(frameOf(), 100);
    expect(play).not.toHaveBeenCalled(); // its length is unknown (NaN)
    player(4, 0);
    const frame = frameOf();
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 20, clientY: 50 }); // not pressed: nothing
    expect(el.currentTime).toBe(0);
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: 100, clientY: 50 });
    expect(el.currentTime).toBe(2);
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 150, clientY: 90 });
    expect(el.currentTime).toBe(3);
    fireEvent.pointerUp(frame, { pointerId: 1, clientX: 150, clientY: 90 });
    expect(play).toHaveBeenCalled();
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 20, clientY: 50 }); // released: nothing
    expect(el.currentTime).toBe(3);
    fireEvent.pointerDown(frame, { button: 2, pointerId: 1, clientX: 20, clientY: 50 }); // the right button is left alone
    expect(el.currentTime).toBe(3);
    fireEvent.pointerCancel(frame, { pointerId: 1 });
  });

  it("has its own play button and time, and Shift+arrows move it 5 s", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    render(<Lightbox items={[clip, { ...clip, url: "/b.wav" }]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    expect(audioOf().hasAttribute("controls")).toBe(false);
    const el = player(65.25, 0);
    fireEvent.loadedMetadata(el);
    expect(screen.getByText("0:00.0 / 1:05.3")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    expect(play).toHaveBeenCalledTimes(1);
    Object.defineProperty(el, "paused", { configurable: true, value: false });
    vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    fireEvent.play(el);
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    expect(pause).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    expect(el.currentTime).toBe(10);
    fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true });
    expect(el.currentTime).toBe(0);
  });

  it("leaves Shift+arrows alone on an image, and keeps the browser's player for a clip with no spectrogram", () => {
    const onIndex = vi.fn();
    const { rerender } = render(<Lightbox items={[{ url: "/a.jpg", title: "a" }, { url: "/b.jpg", title: "b" }]} index={0}
      onIndex={onIndex} onClose={vi.fn()} />);
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    expect(onIndex).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Play" })).toBeNull();
    rerender(<Lightbox items={[{ url: "/a.wav", title: "a", audio: true }]} index={0} onIndex={onIndex} onClose={vi.fn()} />);
    expect(audioOf().hasAttribute("controls")).toBe(true);
    expect(screen.queryByRole("button", { name: "Play" })).toBeNull();
  });
});
