import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type Example, type TaskDetail } from "./api";
import Examples from "./Examples";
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
    expect(screen.getByText(/Drag on the image to highlight/)).toBeTruthy();
    drag(frameOf(), [100, 80], [20, 20]);
    expect(set).toHaveBeenCalledWith("pets", "a", [0.1, 0.2, 0.5, 0.8]);
  });

  it("ignores a click, a tiny box, other buttons, and moves without a press", () => {
    const set = vi.spyOn(api, "setRegion");
    render(<Examples task={task()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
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

  it("shows the saved box, marks the thumbnail, and clears it", () => {
    const set = vi.spyOn(api, "setRegion").mockResolvedValue(task());
    render(<Examples task={task({}, [0.25, 0, 0.75, 0.5])} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(screen.getByText("highlight")).toBeTruthy();
    fireEvent.click(screen.getByAltText("a.jpg"));
    const box = screen.getByTestId("region-box");
    expect([box.style.left, box.style.top, box.style.width, box.style.height]).toEqual(["25%", "0%", "50%", "50%"]);
    fireEvent.click(screen.getByRole("button", { name: "Clear highlight" }));
    expect(set).toHaveBeenCalledWith("pets", "a", null);
  });

  it("draws an audio example as a spectrogram, on which a drag picks a stretch of time", () => {
    const set = vi.spyOn(api, "setRegion").mockResolvedValue(task({ media: "audio" }));
    render(<Examples task={task({ media: "audio" })} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByRole("button", { name: "a.jpg" }));
    expect(screen.getByAltText(/Spectrogram of/).getAttribute("src")).toBe(api.spectrogramUrl("pets", "a"));
    expect(screen.getByText(/Drag across the spectrogram/)).toBeTruthy();
    drag(frameOf(), [40, 30], [120, 60]);
    expect(set).toHaveBeenCalledWith("pets", "a", [0.2, 0, 0.6, 1]);
  });
});

describe("crop search setting", () => {
  it("is sent only when changed", () => {
    const t = task();
    expect(settingsPatch(t, formOf(t)).patch).toEqual({});
    expect(settingsPatch(t, { ...formOf(t), cropSearch: "best" }).patch).toEqual({ crop_search: "best" });
  });
});
