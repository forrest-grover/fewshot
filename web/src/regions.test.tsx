import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type Example, type TaskDetail } from "./api";
import Examples from "./Examples";
import Lightbox, { SPECTROGRAM_SECONDS } from "./Lightbox";
import { formOf, settingsPatch } from "./settingsForm";
import { idleUploads, taskDetail } from "./test-data";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

// jsdom has no PointerEvent: without one, the events fired carry no button or coordinates.
if (!("PointerEvent" in window)) {
  class PointerEvent extends MouseEvent {
    pointerId: number;
    constructor(type: string, init: PointerEventInit = {}) { super(type, init); this.pointerId = init.pointerId ?? 0; }
  }
  Object.assign(window, { PointerEvent });
}

const example = (id: string, label: string, over: Partial<Example> = {}): Example => ({
  id, label, added: "2026-01-01T00:00:00", file: `${id}.jpg`, note: "", source: `${id}.jpg`, tags: [], ...over,
});
const task = (over: Partial<TaskDetail> = {}, region: number[] | null = null): TaskDetail => taskDetail({
  revision: 1,
  classes: [{ name: "cat", description: "", count: 1, reject_below: null }],
  examples: [example("a", "cat", { region })],
  ...over,
});

/** Make the region frame 200x100 at the page's origin, and give jsdom pointer capture. */
function frameOf(): HTMLElement {
  const frame = screen.getByTestId("region-frame");
  frame.getBoundingClientRect = () => ({ left: 0, top: 0, width: 200, height: 100, right: 200, bottom: 100, x: 0, y: 0, toJSON: () => ({}) });
  frame.setPointerCapture = vi.fn();
  return frame;
}

function drag(frame: HTMLElement, from: [number, number], to: [number, number]) {
  fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: from[0], clientY: from[1] });
  fireEvent.pointerMove(frame, { pointerId: 1, clientX: to[0], clientY: to[1] });
  fireEvent.pointerUp(frame, { pointerId: 1, clientX: to[0], clientY: to[1] });
}

describe("highlighting an example", () => {
  it("saves the box dragged on the image, as shares of it, from any corner", () => {
    const set = vi.spyOn(api, "setRegion").mockResolvedValue(task({}, [0.1, 0.2, 0.5, 0.8]));
    render(<Examples task={task()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
    drag(frameOf(), [100, 80], [20, 20]); // not highlighting: nothing is drawn
    expect(set).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }));
    expect(screen.getByRole("button", { name: "Highlight" }).getAttribute("aria-pressed")).toBe("true");
    expect(frameOf().classList.contains("drawing")).toBe(true);
    drag(frameOf(), [100, 80], [20, 20]);
    expect(set).toHaveBeenCalledWith("pets", "a", [0.1, 0.2, 0.5, 0.8]);
  });

  it("toggles highlight mode with B, which stays on from one example to the next", () => {
    const t = task({ examples: [example("a", "cat"), example("b", "cat")] });
    render(<Examples task={t} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
    const label = () => screen.getByRole("button", { name: "Highlight" }).getAttribute("aria-pressed");
    fireEvent.keyDown(window, { key: "b" });
    expect(label()).toBe("true");
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText(/cat: b.jpg/)).toBeTruthy();
    expect(label()).toBe("true");
    fireEvent.keyDown(window, { key: "B" });
    expect(label()).toBe("false");
  });

  it("ignores a click, a tiny box, other buttons, and moves without a press", () => {
    const set = vi.spyOn(api, "setRegion");
    render(<Examples task={task()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }));
    const frame = frameOf();
    fireEvent.pointerMove(frame, { clientX: 5, clientY: 5 });
    fireEvent.pointerUp(frame, { clientX: 5, clientY: 5 });
    drag(frame, [50, 50], [51, 51]);
    fireEvent.pointerDown(frame, { button: 2, clientX: 0, clientY: 0 });
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: 0, clientY: 0 });
    fireEvent.pointerCancel(frame);
    fireEvent.pointerUp(frame, { clientX: 150, clientY: 90 });
    expect(set).not.toHaveBeenCalled();
  });

  it("shows the saved box, marks the thumbnail, and clears it (Clear is off without one)", () => {
    const set = vi.spyOn(api, "setRegion").mockResolvedValue(task());
    render(<Examples task={task({}, [0.25, 0, 0.75, 0.5])} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(screen.getByText("highlight")).toBeTruthy();
    fireEvent.click(screen.getByAltText("a.jpg"));
    const box = screen.getByTestId("region-box");
    expect([box.style.left, box.style.top, box.style.width, box.style.height]).toEqual(["25%", "0%", "50%", "50%"]);
    fireEvent.click(screen.getByRole("button", { name: "Clear highlight" }));
    expect(set).toHaveBeenCalledWith("pets", "a", null);
    cleanup();
    render(<Examples task={task()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Clear highlight" }).disabled).toBe(true);
  });

  it("draws an audio example as a spectrogram, on which a drag picks a stretch of time and a band of pitches", () => {
    const set = vi.spyOn(api, "setRegion").mockResolvedValue(task({ media: "audio" }));
    render(<Examples task={task({ media: "audio" })} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByRole("button", { name: "a.jpg" }));
    expect(screen.getByAltText(/Spectrogram of/).getAttribute("src")).toBe(api.spectrogramUrl("pets", "a"));
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }));
    drag(frameOf(), [40, 30], [120, 60]);
    expect(set).toHaveBeenCalledWith("pets", "a", [0.2, 0.3, 0.6, 0.6]);
  });
});

describe("crop search setting", () => {
  it("is sent only when changed", () => {
    const t = task();
    expect(settingsPatch(t, formOf(t)).patch).toEqual({});
    expect(settingsPatch(t, { ...formOf(t), cropSearch: "best" }).patch).toEqual({ crop_search: "best" });
  });
});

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
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} onRegion={vi.fn()} />);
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

  it("while highlighting, a left drag draws a box and a right drag moves the player, with no menu", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    const onRegion = vi.fn();
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} onRegion={onRegion} />);
    fireEvent.click(screen.getByRole("button", { name: "Highlight" }));
    const el = player(8, 0);
    drag(frameOf(), [150, 50], [151, 50]); // a left click: too small a box, and no seek
    expect(el.currentTime).toBe(0);
    expect(onRegion).not.toHaveBeenCalled();
    const frame = frameOf();
    expect(fireEvent.contextMenu(frame)).toBe(false); // the menu is held back
    fireEvent.pointerDown(frame, { button: 2, pointerId: 1, clientX: 50, clientY: 50 });
    expect(el.currentTime).toBe(2);
    expect(play).toHaveBeenCalledTimes(1);
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 100, clientY: 10 });
    expect(el.currentTime).toBe(4);
    expect(screen.queryByTestId("region-box")).toBeNull();
    fireEvent.pointerUp(frame, { pointerId: 1, clientX: 100, clientY: 10 });
    expect(onRegion).not.toHaveBeenCalled();
    drag(frameOf(), [40, 30], [120, 60]);
    expect(onRegion).toHaveBeenCalledWith([0.2, 0.3, 0.6, 0.6], 0);
    expect(el.currentTime).toBe(4);
  });

  it("out of highlight mode, scrubs through the clip as the pointer is dragged, and not before it has loaded", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockRejectedValue(new Error("blocked"));
    const onRegion = vi.fn();
    render(<Lightbox items={[clip]} index={0} onIndex={vi.fn()} onClose={vi.fn()} onRegion={onRegion} />);
    expect(frameOf().classList.contains("scrub")).toBe(true);
    const el = audioOf();
    drag(frameOf(), [100, 50], [100, 50]);
    expect(play).not.toHaveBeenCalled(); // its length is unknown (NaN)
    player(4, 0);
    const frame = frameOf();
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 20, clientY: 50 }); // not pressed: nothing
    expect(el.currentTime).toBe(0);
    fireEvent.pointerDown(frame, { button: 0, pointerId: 1, clientX: 100, clientY: 50 });
    expect(el.currentTime).toBe(2);
    fireEvent.pointerMove(frame, { pointerId: 1, clientX: 150, clientY: 90 });
    expect(el.currentTime).toBe(3);
    expect(screen.queryByTestId("region-box")).toBeNull();
    fireEvent.pointerUp(frame, { pointerId: 1, clientX: 150, clientY: 90 });
    expect(onRegion).not.toHaveBeenCalled();
    expect(play).toHaveBeenCalled();
    expect(fireEvent.contextMenu(frame)).toBe(true); // the right button is left alone here
    fireEvent.pointerDown(frame, { button: 2, pointerId: 1, clientX: 20, clientY: 50 });
    expect(el.currentTime).toBe(3);
  });

  it("has its own play button and time, and Shift+arrows move it 5 s", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    render(<Lightbox items={[clip, { ...clip, url: "/b.wav" }]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    expect(audioOf().hasAttribute("controls")).toBe(false);
    expect(screen.queryByRole("button", { name: "Highlight" })).toBeNull(); // nothing to highlight with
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
    fireEvent.keyDown(window, { key: "b" }); // no highlight mode here: left to the page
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
