import { act, cleanup, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, HttpError } from "./api";
import { useUploads, type SendBatch, type UploadStop } from "./useUploads";
import { taskDetail } from "./test-data";
import { BATCH, batchLimits, newUndoGroup } from "./upload";

afterEach(cleanup);

const files = (n: number) => Array.from({ length: n }, (_, i) => new File([new Uint8Array(10)], `${String(i)}.jpg`));
const limits = { files: 2, bytes: 1000 };

/** A ``send`` whose requests wait until ``release`` is called, recording each batch's undo group. */
function gatedSend() {
  const groups: string[] = [];
  let release: () => void = () => { /* set below */ };
  const send = vi.fn<SendBatch>((batch, signal, group) => {
    groups.push(group);
    return new Promise((res, rej) => {
      signal.addEventListener("abort", () => { rej(new DOMException("aborted", "AbortError")); });
      release = () => { res({ added: batch, errors: [], task: taskDetail() }); };
    });
  });
  return { send, groups, release: () => { act(() => { release(); }); } };
}

function setup(task: string) {
  const stops: UploadStop[] = [];
  const onTask = vi.fn();
  const hook = renderHook(({ t }) => useUploads(t, { onTask, onStop: (s) => { stops.push(s); }, limits, prepare: (fs) => Promise.resolve(fs) }),
    { initialProps: { t: task as string | null } });
  return { hook, stops, onTask };
}

describe("useUploads", () => {
  it("sends every batch of one drop with the same undo group, and reports progress per slot", async () => {
    const { hook, stops, onTask } = setup("pets");
    const { send, groups, release } = gatedSend();
    let done: Promise<unknown> = Promise.resolve();
    act(() => { done = hook.result.current.start("cat", files(5), send); });
    for (let i = 1; i <= 3; i++) {
      await waitFor(() => { expect(send).toHaveBeenCalledTimes(i); });
      expect(hook.result.current.slots.cat?.progress?.done).toBe(Math.min(5, (i - 1) * 2));
      release();
    }
    await act(() => done);
    expect(new Set(groups).size).toBe(1);
    expect(groups[0].length).toBeLessThanOrEqual(64);
    expect(onTask).toHaveBeenCalledTimes(3);
    expect(hook.result.current.slots.cat).toEqual({ skipped: [] });
    expect(stops).toEqual([]);
  });

  it("gives drops sent at the same time one undo group, and a later drop its own", async () => {
    const { hook } = setup("pets");
    const sent: { slot: string; group: string }[] = [];
    const sendTo = (slot: string): SendBatch => (batch, _signal, group) => {
      sent.push({ slot, group });
      return Promise.resolve({ added: batch, errors: [], task: taskDetail() });
    };
    // Batches to two classes go in turn: in one group, the server joins them into one undo step.
    await act(() => Promise.all([hook.result.current.start("cat", files(5), sendTo("cat")),
      hook.result.current.start("dog", files(3), sendTo("dog"))]));
    await act(() => hook.result.current.start("cat", files(3), sendTo("again")));
    const groupsOf = (slot: string) => new Set(sent.filter((s) => s.slot === slot).map((s) => s.group));
    expect(sent.map((s) => s.slot).sort()).toEqual(["again", "again", "cat", "cat", "cat", "dog", "dog"]);
    const [cat, dog, again] = ["cat", "dog", "again"].map(groupsOf);
    expect([cat.size, dog.size, again.size]).toEqual([1, 1, 1]);
    expect(new Set([...cat, ...dog]).size).toBe(1);
    expect(again.has([...cat][0])).toBe(false);
  });

  it("doesn't give a new drop the undo group of an upload that is stopping", async () => {
    const { hook } = setup("pets");
    const { send, groups, release } = gatedSend();
    act(() => { void hook.result.current.start("cat", files(5), send); });
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(1); });
    hook.rerender({ t: "birds" }); // stops it after the batch in flight, which may still land
    hook.rerender({ t: "pets" });
    const later = gatedSend();
    act(() => { void hook.result.current.start("dog", files(1), later.send); });
    await waitFor(() => { expect(later.send).toHaveBeenCalledTimes(1); });
    expect(later.groups[0]).not.toBe(groups[0]); // else undoing the new drop would undo what got in of the old
    release();
    later.release();
  });

  it("sends a batch again under the new name when a rename took effect while it was sent", async () => {
    const { hook, stops } = setup("pets");
    let renamed: () => void = () => { /* set below */ };
    const send = vi.fn<SendBatch>((batch, _signal, _group, task) => {
      if (task === "pets" && send.mock.calls.length === 1) {
        // The rename commits while this batch is still uploading: the server answers 404.
        act(() => { hook.result.current.renaming(new Promise<void>((res) => { renamed = res; })); });
        return Promise.reject(new HttpError(404, "No task 'pets'", "TASK_NOT_FOUND"));
      }
      return Promise.resolve({ added: batch, errors: [], task: taskDetail() });
    });
    let done: Promise<unknown> = Promise.resolve();
    act(() => { done = hook.result.current.start("cat", files(3), send); });
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(1); });
    act(() => { hook.result.current.rename("cats"); renamed(); }); // the App applies the new name
    await act(() => done);
    expect(send.mock.calls.map((c) => c[3])).toEqual(["pets", "cats", "cats"]);
    expect(stops).toEqual([]);
  });

  it("skips a file the server finds too large (413), sent alone, and sends the rest", async () => {
    const { hook, stops } = setup("pets");
    const send = vi.fn<SendBatch>((batch) => (batch.length === 1 && batch[0].name === "0.jpg"
      ? Promise.reject(new HttpError(413, "Request is larger than the 16 MB limit"))
      : Promise.resolve({ added: batch, errors: [], task: taskDetail() })));
    const fs = [new File([new Uint8Array(1500)], "0.jpg"), ...files(3).slice(1)]; // over limits.bytes: alone
    let skipped: Awaited<ReturnType<typeof hook.result.current.start>> = null;
    await act(async () => { skipped = await hook.result.current.start("cat", fs, send); });
    expect(send.mock.calls.map((c) => c[0].map((f) => f.name))).toEqual([["0.jpg"], ["1.jpg"], ["2.jpg"]]);
    expect(skipped).toEqual([{ file: "0.jpg", error: "Request is larger than the 16 MB limit" }]);
    expect(stops).toEqual([]);
  });

  it("lists the files of a drop that couldn't be read with those the server skipped", async () => {
    const { hook } = setup("pets");
    const send = vi.fn<SendBatch>((batch) => Promise.resolve({ added: batch, errors: [{ file: "1.jpg", error: "not an image" }], task: taskDetail() }));
    const unreadable = [{ file: "pics/b.png", error: "Couldn't read it" }];
    let skipped: Awaited<ReturnType<typeof hook.result.current.start>> = null;
    await act(async () => { skipped = await hook.result.current.start("cat", files(2), send, unreadable); });
    expect(skipped).toEqual([...unreadable, { file: "1.jpg", error: "not an image" }]);
    expect(hook.result.current.slots.cat?.skipped).toEqual(skipped);
    send.mockClear();
    await act(async () => { skipped = await hook.result.current.start("dog", [], send, unreadable); }); // nothing could be read
    expect(send).not.toHaveBeenCalled();
    expect(skipped).toEqual(unreadable);
    expect(hook.result.current.slots.dog).toEqual({ skipped: unreadable });
  });

  it("stops when a batch of several files is too large (413): a proxy's lower limit fails them all", async () => {
    const { hook, stops } = setup("pets");
    const send = vi.fn<SendBatch>(() => Promise.reject(new HttpError(413, "413 Request Entity Too Large")));
    let skipped: Awaited<ReturnType<typeof hook.result.current.start>> = [];
    await act(async () => { skipped = await hook.result.current.start("cat", files(5), send); });
    expect(send).toHaveBeenCalledTimes(1);
    expect(skipped).toBeNull();
    expect(stops).toMatchObject([{ added: 0, total: 5, error: new HttpError(413, "413 Request Entity Too Large") }]);
  });

  it("sends a batch the server itself finds too large (413 PAYLOAD_TOO_LARGE) again in halves", async () => {
    const { hook, stops, onTask } = setup("pets");
    const send = vi.fn<SendBatch>((batch) => (batch.length > 1 && batch[1].name === "1.jpg"
      ? Promise.reject(new HttpError(413, "Request is larger than the 1 MB limit", "PAYLOAD_TOO_LARGE"))
      : Promise.resolve({ added: batch, errors: [], task: taskDetail() })));
    let skipped: Awaited<ReturnType<typeof hook.result.current.start>> = null;
    await act(async () => { skipped = await hook.result.current.start("cat", files(4), send); });
    expect(send.mock.calls.map((c) => c[0].map((f) => f.name))).toEqual([["0.jpg", "1.jpg"], ["0.jpg"], ["1.jpg"], ["2.jpg", "3.jpg"]]);
    expect([skipped, stops, onTask.mock.calls.length]).toEqual([[], [], 3]);
  });

  it("goes on while the task stays open, and stops when another opens, counting the batch in flight", async () => {
    const { hook, stops } = setup("pets");
    const { send, release } = gatedSend();
    act(() => { void hook.result.current.start("cat", files(5), send); });
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(1); });
    release();
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(2); });
    hook.rerender({ t: "pets" }); // the App re-rendering, e.g. for a tab switch: nothing stops
    expect(stops).toEqual([]);
    hook.rerender({ t: "birds" });
    expect(hook.result.current.slots).toEqual({});
    expect(send.mock.calls[1][1].aborted).toBe(false); // the server may store it: wait and count it
    release();
    await waitFor(() => { expect(stops).toEqual([{ task: "pets", added: 4, total: 5, error: null }]); });
    expect(send).toHaveBeenCalledTimes(2);
  });

  it("keeps going when the task is renamed, sending the rest to its new name", async () => {
    const { hook, stops } = setup("pets");
    const { send, release } = gatedSend();
    let done: Promise<unknown> = Promise.resolve();
    act(() => { done = hook.result.current.start("cat", files(5), send); });
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(1); });
    act(() => { hook.result.current.rename("cats"); });
    expect(hook.result.current.slots.cat?.progress).toBeDefined(); // shown while the route catches up
    hook.rerender({ t: "cats" });
    expect(hook.result.current.slots.cat?.progress).toBeDefined();
    release();
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(2); });
    release();
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(3); });
    release();
    await act(() => done);
    expect(send.mock.calls.map((c) => c[3])).toEqual(["pets", "cats", "cats"]);
    expect(stops).toEqual([]);
  });

  it("stop() stops after the batch in flight and says what got in, by undo group", async () => {
    const { hook, stops } = setup("pets");
    const { send, groups, release } = gatedSend();
    act(() => { void hook.result.current.start("cat", files(5), send); });
    await waitFor(() => { expect(send).toHaveBeenCalledTimes(1); });
    expect(hook.result.current.busy).toBe(true);
    let stopped: Map<string, number[]> | null = null;
    act(() => { void hook.result.current.stop().then((m) => { stopped = m; }); });
    expect(hook.result.current.slots.cat?.progress?.stopping).toBe(true);
    expect(stopped).toBeNull();
    release();
    await waitFor(() => { expect(stopped).toEqual(new Map([[groups[0], [3]]])); }); // the batch in flight's revision
    expect(send).toHaveBeenCalledTimes(1);
    expect(stops).toEqual([{ task: "pets", added: 2, total: 5, error: null }]);
    expect(hook.result.current.busy).toBe(false);
  });

  it("stop() reports nothing when no batch had landed, and the batches of a group's earlier upload", async () => {
    const { hook } = setup("pets");
    let fail: () => void = () => { /* set below */ };
    const failing = vi.fn<SendBatch>(() => new Promise((_res, rej) => { fail = () => { rej(new Error("offline")); }; }));
    act(() => { void hook.result.current.start("cat", files(5), failing); });
    await waitFor(() => { expect(failing).toHaveBeenCalledTimes(1); });
    let first: Map<string, number[]> | null = null;
    act(() => { void hook.result.current.stop().then((m) => { first = m; }); });
    act(() => { fail(); }); // the batch in flight fails: none of the upload landed
    await waitFor(() => { expect(first).toEqual(new Map()); });
    // A drop that ended while another of its group goes on still counts.
    const done = vi.fn<SendBatch>((batch) => Promise.resolve({ added: batch, errors: [], task: taskDetail({ revision: 7 }) }));
    const held = gatedSend();
    let fast: Promise<unknown> = Promise.resolve();
    act(() => { void hook.result.current.start("dog", files(4), held.send); });
    await waitFor(() => { expect(held.send).toHaveBeenCalledTimes(1); });
    act(() => { fast = hook.result.current.start("cat", files(1), done); });
    await act(() => fast);
    let second: Map<string, number[]> | null = null;
    act(() => { void hook.result.current.stop().then((m) => { second = m; }); });
    held.release();
    await waitFor(() => { expect(second).toEqual(new Map([[held.groups[0], [7, 3]]])); });
    expect(done.mock.calls[0][2]).toBe(held.groups[0]); // the cat drop joined the dog drop's group
  });

  it("keeps how many images were moved from other classes, and counts them and those already there as added", async () => {
    const { hook, stops } = setup("pets");
    const moving: SendBatch = (batch) => Promise.resolve({
      added: batch.slice(2), unchanged: batch.slice(1, 2), errors: [], task: taskDetail(), moved: [{ id: "a", previous_label: "dog" }],
    });
    await act(async () => { await hook.result.current.start("cat", files(3), moving); });
    expect(hook.result.current.slots.cat).toEqual({ skipped: [], moved: 2 });
    await act(async () => {
      const stopping = hook.result.current.start("cat", files(3), (batch) => Promise.reject(new Error(String(batch.length))));
      await stopping;
    });
    expect(stops).toEqual([{ task: "pets", added: 0, total: 3, error: new Error("2") }]);
  });

  it("Cancel stops the rest; a failure part-way is reported with its error", async () => {
    const { hook, stops } = setup("pets");
    const gated = gatedSend();
    act(() => { void hook.result.current.start("cat", files(3), gated.send); });
    await waitFor(() => { expect(hook.result.current.slots.cat?.progress).toBeDefined(); });
    act(() => { hook.result.current.slots.cat?.progress?.cancel(); });
    gated.release(); // the batch in flight lands, and is counted
    await waitFor(() => { expect(stops).toEqual([{ task: "pets", added: 2, total: 3, error: null }]); });
    expect(gated.send).toHaveBeenCalledTimes(1);

    let calls = 0;
    const failing: SendBatch = (batch) => (++calls === 1
      ? Promise.resolve({ added: batch, errors: [{ file: "1.jpg", error: "not an image" }], task: taskDetail() })
      : Promise.reject(new Error("413 Payload Too Large")));
    let skips: unknown = undefined;
    await act(async () => { skips = await hook.result.current.start("dog", files(4), failing); });
    expect(skips).toBeNull();
    expect(stops[1]).toMatchObject({ added: 2, total: 4, error: new Error("413 Payload Too Large") });
    expect(hook.result.current.slots.dog?.skipped).toEqual([{ file: "1.jpg", error: "not an image" }]);
  });
});

describe("batchLimits", () => {
  it("keeps batches to half the server's request limit, at most 32 MB", () => {
    expect(batchLimits(1024 * 1024 * 1024)).toEqual(BATCH);
    expect(batchLimits(20 * 1024 * 1024)).toEqual({ files: 100, bytes: 10 * 1024 * 1024 });
    expect(batchLimits(undefined)).toEqual(BATCH);
    expect(batchLimits(0)).toEqual(BATCH);
  });
});

describe("newUndoGroup", () => {
  it("is new each time and fits the server's 64 characters, with or without randomUUID", () => {
    expect(newUndoGroup()).not.toBe(newUndoGroup());
    const c = crypto as { randomUUID?: unknown };
    const saved = c.randomUUID;
    c.randomUUID = undefined;
    try {
      expect(newUndoGroup()).toMatch(/^[0-9a-f]{32}$/);
    } finally {
      c.randomUUID = saved;
    }
  });
});

describe("upload requests", () => {
  it("carry undo_group when given, beside the files and label", async () => {
    const answer = () => new Response(JSON.stringify({ added: [], errors: [], task: taskDetail() }), { status: 201 });
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(answer()));
    const body = (i: number) => fetch.mock.calls[i][1]?.body as FormData;
    await api.addExamples("pets", "cat", files(2), undefined, "g-1");
    expect(body(0).get("undo_group")).toBe("g-1");
    expect(body(0).get("label")).toBe("cat");
    expect(body(0).getAll("files")).toHaveLength(2);
    await api.addToInbox("pets", files(1), undefined, "g-2");
    expect(body(1).get("undo_group")).toBe("g-2");
    await api.addToInbox("pets", files(1));
    expect(body(2).has("undo_group")).toBe(false);
  });
});
