import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, HttpError, SIGNED_IN_EVENT, type InboxEntry, type TaskDetail } from "./api";
import type { Uploads } from "./useUploads";
import Inbox from "./Inbox";
import { fetchInbox, stillGone } from "./inboxPages";
import { idleUploads, taskDetail } from "./test-data";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const entry = (i: number): InboxEntry => ({
  id: `i${String(i)}`, source: `${String(i)}.jpg`, file: `${String(i)}.jpg`, added: "2026-01-01T00:00:00", margin: null, prediction: null,
});
/** A server holding ``n`` inbox images. */
const server = (n: number) => vi.fn((offset: number, limit: number) => Promise.resolve({
  items: Array.from({ length: Math.max(0, Math.min(limit, n - offset)) }, (_, k) => entry(offset + k)), total: n, offset,
}));

describe("fetchInbox", () => {
  it("fetches pages until it has as many as wanted", async () => {
    const page = server(2500);
    const r = await fetchInbox(page, 1500, 1000);
    expect(page.mock.calls).toEqual([[0, 1000], [1000, 1000]]);
    expect(r?.items).toHaveLength(2000);
    expect(r?.total).toBe(2500);
  });

  it("fetches one page when fewer are wanted, and stops at the end", async () => {
    const one = server(2500);
    await fetchInbox(one, 0, 1000);
    expect(one).toHaveBeenCalledTimes(1);
    const short = server(1200);
    expect((await fetchInbox(short, 5000, 1000))?.items).toHaveLength(1200);
    expect(short).toHaveBeenCalledTimes(2);
  });

  it("gives up if a request fails", async () => {
    expect(await fetchInbox(() => Promise.resolve(undefined), 10, 5)).toBeUndefined();
  });
});

describe("Inbox", () => {
  it("keeps the pages loaded with Load more when the task changes", async () => {
    const page = server(1500);
    const inbox = vi.spyOn(api, "inbox").mockImplementation((_n, _s, offset = 0, limit = 1000) => page(offset, limit));
    const uploads = idleUploads();
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads };
    const { rerender } = render(<Inbox task={taskDetail({ inbox_count: 1500 })} {...props} />);
    await screen.findByText(/1000 loaded/);
    // Show every card loaded, then the next page.
    for (let i = 0; i < 4; i++) fireEvent.click(screen.getByText(/^Show \d+ more$/));
    fireEvent.click(await screen.findByText(/^Load \d+ more$/));
    await waitFor(() => { expect(screen.queryByText(/, \d+ loaded/)).toBeNull(); }); // all 1500 loaded
    inbox.mockClear();
    rerender(<Inbox task={taskDetail({ inbox_count: 1500, revision: 4 })} {...props} />);
    await waitFor(() => { expect(inbox).toHaveBeenCalledTimes(2); });
    expect(inbox.mock.calls.map((c) => c[2])).toEqual([0, 1000]);
    await new Promise((r) => setTimeout(r, 10));
    expect(screen.queryByText(/^Load \d+ more$/)).toBeNull();
  }, 20000); // renders 1500 cards: slow on a busy machine
});

describe("stillGone", () => {
  it("keeps changes being saved and those newer than the list, and forgets the rest", () => {
    const gone = new Map<string, number | null>([["a", null], ["b", 4], ["c", 5], ["d", 6]]);
    expect([...stillGone(gone, 5).keys()]).toEqual(["a", "d"]);
  });
});

const suggest = (i: number): InboxEntry => ({
  ...entry(i), prediction: { label: "cat", labels: ["cat"], top_label: "cat", rejected: false, confidence: 0.8, similarity: 0.5,
    scores: { cat: 0.8, dog: 0.2 }, evidence: [], error: null },
});
const classes = [{ name: "cat", description: "", count: 1, reject_below: null }, { name: "dog", description: "", count: 0, reject_below: null }];
const later = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** A server whose inbox holds ``n`` images, answering each request after ``ms``, and the Inbox
 * showing its task as the App would (each answer's task shown, so the list reloads each time). */
function labelling(n: number, ms: number, uploads: Uploads) {
  let waiting = Array.from({ length: n }, (_, i) => suggest(i));
  let revision = 1;
  const accepted: Record<string, string>[] = [];
  const task = () => taskDetail({ revision, inbox_count: waiting.length, classes });
  vi.spyOn(api, "inbox").mockImplementation(async () => {
    const items = waiting; // as it is when asked: the reply may arrive after later changes
    await later(ms);
    return { items, total: items.length, offset: 0 };
  });
  vi.spyOn(api, "acceptInbox").mockImplementation(async (_n, labels) => {
    await later(ms);
    accepted.push(labels);
    waiting = waiting.filter((i) => !(i.id in labels));
    revision += 1;
    return task();
  });
  function Harness() {
    const [t, setT] = useState<TaskDetail>(task);
    return <Inbox task={t} setTask={setT} run={(p) => p} uploads={uploads} />;
  }
  render(<Harness />);
  return { accepted };
}

describe("Inbox keys", () => {
  const idle = idleUploads();

  it.each([[0, 0], [5, 30], [40, 10]])("label one image per key press, in order (%i ms apart, server %i ms)", async (gap, ms) => {
    const { accepted } = labelling(12, ms, idle);
    await screen.findByAltText("0.jpg");
    for (let k = 0; k < 10; k++) {
      fireEvent.keyDown(document.body, { key: k % 2 ? "2" : "Enter" });
      if (gap) await act(() => later(gap));
    }
    await waitFor(() => { expect(accepted).toHaveLength(10); });
    expect(accepted).toEqual(Array.from({ length: 10 }, (_, k) => ({ [`i${String(k)}`]: k % 2 ? "dog" : "cat" })));
    await screen.findByText(/^2 waiting/);
    await waitFor(() => { expect(document.querySelectorAll(".inbox-card")).toHaveLength(2); });
  });

  it("keep labelling while images are being uploaded to the inbox", async () => {
    const uploading = idleUploads({ inbox: { skipped: [], progress: { done: 100, total: 300, cancel: vi.fn() } } });
    const { accepted } = labelling(3, 0, uploading);
    await screen.findByAltText("0.jpg");
    fireEvent.keyDown(document.body, { key: "Enter" });
    fireEvent.keyDown(document.body, { key: "Enter" });
    await waitFor(() => { expect(accepted).toEqual([{ i0: "cat" }, { i1: "cat" }]); });
    expect(screen.getByText(/Uploading 100 \/ 300/)).toBeDefined();
  });
});

describe("Inbox reloads", () => {
  it("fetch the list again once the labels sent are saved, not after each one", async () => {
    labelling(12, 20, idleUploads());
    await screen.findByAltText("0.jpg");
    const inbox = vi.mocked(api.inbox);
    inbox.mockClear();
    for (let k = 0; k < 8; k++) fireEvent.keyDown(document.body, { key: "Enter" });
    await screen.findByText(/^4 waiting/);
    await waitFor(() => { expect(document.querySelectorAll(".inbox-card")).toHaveLength(4); });
    await act(() => later(50));
    expect(inbox).toHaveBeenCalledTimes(1); // once all eight were answered
  });

  it("don't wait forever for a change whose request hangs", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const inbox = vi.spyOn(api, "inbox").mockResolvedValue({ items: [suggest(0), suggest(1)], total: 2, offset: 0 });
      vi.spyOn(api, "acceptInbox").mockReturnValue(new Promise(() => { /* never answered */ }));
      const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads: idleUploads() };
      const { rerender } = render(<Inbox task={taskDetail({ inbox_count: 2, classes })} {...props} />);
      await screen.findByAltText("0.jpg");
      fireEvent.keyDown(document.body, { key: "Enter" });
      rerender(<Inbox task={taskDetail({ inbox_count: 3, classes, revision: 4 })} {...props} />); // changed elsewhere
      await act(() => vi.advanceTimersByTimeAsync(5000));
      expect(inbox).toHaveBeenCalledTimes(1); // still waiting for the label to be saved
      await act(() => vi.advanceTimersByTimeAsync(6000));
      expect(inbox).toHaveBeenCalledTimes(2);
      expect(screen.queryByAltText("0.jpg")).toBeNull(); // still hidden: its label may yet be saved
    } finally {
      vi.useRealTimers();
    }
  });

  it("abort a fetch that a newer revision makes stale", async () => {
    const signals: (AbortSignal | undefined)[] = [];
    vi.spyOn(api, "inbox").mockImplementation((_n, _s, _o, _l, signal) => {
      signals.push(signal);
      return new Promise(() => { /* never answered */ });
    });
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads: idleUploads() };
    const { rerender } = render(<Inbox task={taskDetail({ inbox_count: 3 })} {...props} />);
    rerender(<Inbox task={taskDetail({ inbox_count: 4, revision: 4 })} {...props} />); // say, an upload's batch landed
    await waitFor(() => { expect(signals).toHaveLength(2); });
    expect(signals.map((s) => s?.aborted)).toEqual([true, false]);
  });

  it("fetch a list refused for want of a session again after signing in", async () => {
    const inbox = vi.spyOn(api, "inbox").mockRejectedValueOnce(new HttpError(401, "Not signed in"))
      .mockResolvedValue({ items: [entry(0)], total: 1, offset: 0 });
    const run = <T,>(p: Promise<T>) => p.catch(() => undefined);
    render(<Inbox task={taskDetail({ inbox_count: 1 })} setTask={vi.fn()} run={run} uploads={idleUploads()} />);
    await waitFor(() => { expect(inbox).toHaveBeenCalledTimes(1); });
    act(() => { window.dispatchEvent(new Event(SIGNED_IN_EVENT)); });
    expect(await screen.findByAltText("0.jpg")).toBeDefined();
  });
});

describe("Inbox suggestions", () => {
  it("offers none as a class deleted since the list was fetched, which accepting would make again", async () => {
    vi.spyOn(api, "inbox").mockResolvedValue({ items: [suggest(0)], total: 1, offset: 0 });
    const accept = vi.spyOn(api, "acceptInbox");
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads: idleUploads() };
    const { rerender } = render(<Inbox task={taskDetail({ classes, inbox_count: 1 })} {...props} />);
    await screen.findByRole("button", { name: "Accept cat" });
    const fetched = vi.spyOn(api, "task").mockResolvedValue(taskDetail({ classes: classes.slice(1), inbox_count: 1 }));
    rerender(<Inbox task={taskDetail({ classes: classes.slice(1), inbox_count: 1 })} {...props} />);
    await waitFor(() => { expect(fetched).toHaveBeenCalledTimes(1); }); // in case it was added again
    expect(screen.queryByRole("button", { name: "Accept cat" })).toBeNull();
    fireEvent.keyDown(document.body, { key: "Enter" });
    await later(10);
    expect(accept).not.toHaveBeenCalled();
    expect(fetched).toHaveBeenCalledTimes(1); // not again for the same task
  });

  it("offers a class added elsewhere, which the task shown hasn't yet, once it is fetched again", async () => {
    vi.spyOn(api, "inbox").mockResolvedValue({ items: [suggest(0)], total: 1, offset: 0 });
    vi.spyOn(api, "task").mockResolvedValue(taskDetail({ classes, inbox_count: 1 }));
    function Shown() {
      const [task, setTask] = useState(taskDetail({ classes: classes.slice(1), inbox_count: 1 })); // cat not yet shown
      return <Inbox task={task} setTask={setTask} run={(p) => p} uploads={idleUploads()} />;
    }
    render(<Shown />);
    expect(await screen.findByRole("button", { name: "Accept cat" })).toBeDefined();
  });
});

/** An inbox of images suggested as cat (even) and dog (odd), as the App would show it. */
function mixed(n: number) {
  let waiting = Array.from({ length: n }, (_, i) => {
    const e = suggest(i);
    return i % 2 && e.prediction ? { ...e, prediction: { ...e.prediction, label: "dog", top_label: "dog" } } : e;
  });
  const none = suggest(n);
  if (none.prediction) waiting.push({ ...none, prediction: { ...none.prediction, label: null, rejected: true } }); // no suggestion
  let revision = 1;
  const accepted: Record<string, string>[] = [];
  const dismissed: string[][] = [];
  const task = () => taskDetail({ revision, inbox_count: waiting.length, classes });
  vi.spyOn(api, "inbox").mockImplementation(() => Promise.resolve({ items: waiting, total: waiting.length, offset: 0 }));
  const take = (ids: string[]) => { waiting = waiting.filter((i) => !ids.includes(i.id)); revision += 1; return Promise.resolve(task()); };
  vi.spyOn(api, "acceptInbox").mockImplementation((_n, labels) => { accepted.push(labels); return take(Object.keys(labels)); });
  vi.spyOn(api, "dismissInbox").mockImplementation((_n, ids) => { dismissed.push(ids); return take(ids); });
  function Harness() {
    const [t, setT] = useState<TaskDetail>(task);
    return <Inbox task={t} setTask={setT} run={(p) => p} uploads={idleUploads()} />;
  }
  render(<Harness />);
  return { accepted, dismissed };
}
const key = (k: string) => { fireEvent.keyDown(document.body, { key: k }); };
const ticked = () => [...document.querySelectorAll<HTMLInputElement>(".inbox-pick input")].filter((c) => c.checked).length;

describe("Inbox selection", () => {
  it("x ticks the highlighted image, and keys then act on every ticked one", async () => {
    const { accepted, dismissed } = mixed(6);
    await screen.findByAltText("0.jpg");
    key("x"); key("j"); key("j"); key("x"); // ticks 0, then 2: the highlight stays on what x ticks
    expect(ticked()).toBe(2);
    key("Enter");
    await waitFor(() => { expect(accepted).toEqual([{ i0: "cat", i2: "cat" }]); });
    await waitFor(() => { expect(ticked()).toBe(0); });
    key("x"); key("2");
    await waitFor(() => { expect(accepted).toHaveLength(2); });
    expect(Object.values(accepted[1])).toEqual(["dog"]);
    key("x"); key("Delete");
    await waitFor(() => { expect(dismissed).toHaveLength(1); });
  });

  it("Esc unticks, and Enter does nothing for ticked images without a suggestion", async () => {
    const { accepted } = mixed(2);
    await screen.findByAltText("0.jpg");
    key("x");
    key("Escape");
    expect(ticked()).toBe(0);
    key("End"); key("x"); key("Enter"); key("9"); // the last has no suggestion; there is no class 9
    await later(10);
    expect(accepted).toEqual([]);
    expect(ticked()).toBe(1);
    key("Home"); key("Escape"); key("Escape"); // Escape without ticks is left alone
    expect(ticked()).toBe(0);
  });

  it("Shift+click ticks a range, and Select all ticks every image shown", async () => {
    mixed(6);
    await screen.findByAltText("0.jpg");
    const boxes = () => [...document.querySelectorAll<HTMLInputElement>(".inbox-pick input")];
    fireEvent.click(boxes()[1]);
    fireEvent.click(boxes()[4], { shiftKey: true });
    expect(ticked()).toBe(4);
    fireEvent.click(boxes()[2], { shiftKey: true }); // unticks 2 to 4
    expect(ticked()).toBe(1);
    fireEvent.click(screen.getByRole("button", { name: "Select all 7" }));
    expect(ticked()).toBe(7);
    fireEvent.click(screen.getByRole("button", { name: "Deselect all" }));
    expect(ticked()).toBe(0);
  });

  it("filter by suggestion, and accept the filtered ones", async () => {
    const { accepted } = mixed(6);
    await screen.findByAltText("0.jpg");
    const filter = screen.getByRole("combobox", { name: "Suggested" });
    expect([...filter.querySelectorAll("option")].map((o) => o.textContent)).toEqual(["Any class (7)", "cat (3)", "dog (3)", "No suggestion (1)"]);
    fireEvent.click(screen.getByRole("button", { name: "Select all 7" }));
    fireEvent.change(filter, { target: { value: "dog" } });
    expect(ticked()).toBe(0); // ticks the filter hides are dropped
    expect(document.querySelectorAll(".inbox-card")).toHaveLength(3);
    expect(screen.getByText(/7 waiting, 3 shown/)).toBeDefined();
    expect(screen.getByRole("button", { name: "Accept 0 suggestions" })).toBeDefined(); // none at 0.9
    fireEvent.change(screen.getByRole("spinbutton"), { target: { value: "0.5" } });
    fireEvent.click(screen.getByRole("button", { name: "Accept 3 suggestions" }));
    await waitFor(() => { expect(accepted).toEqual([{ i1: "dog", i3: "dog", i5: "dog" }]); });
    fireEvent.change(filter, { target: { value: "\u0000none" } });
    await waitFor(() => { expect(document.querySelectorAll(".inbox-card")).toHaveLength(1); });
  });
});
