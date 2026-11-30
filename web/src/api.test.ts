import { afterEach, describe, expect, it, vi } from "vitest";
import { api, EDIT_LOADING_TRIES, editsSettled, HttpError, LOADING_TRIES, trackEdit } from "./api";

afterEach(() => { vi.restoreAllMocks(); });

describe("api errors", () => {
  it("reads a problem's code and one-line detail", async () => {
    const problem = { type: "urn:fewshot:problem:task-not-found", title: "No such task", status: 404,
      code: "TASK_NOT_FOUND", detail: "No task 'pest'; did you mean 'pets'?", instance: "/api/tasks/pest" };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(JSON.stringify(problem), {
      status: 404, headers: { "Content-Type": "application/problem+json" } }));
    const e = await api.task("pest").catch((x: unknown) => x);
    expect(e).toBeInstanceOf(HttpError);
    expect([(e as HttpError).status, (e as HttpError).code, (e as HttpError).message]).toEqual(
      [404, "TASK_NOT_FOUND", "No task 'pest'; did you mean 'pets'?"]);
  });

  it("keeps an upload's per-file reasons, and not a 422's errors", async () => {
    const refused = { status: 400, code: "NO_IMAGES_ADDED", detail: "No images were added",
      errors: [{ file: "a.tif", error: "unreadable" }, { file: null, error: "empty" }] };
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response(JSON.stringify(refused), { status: 400 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ status: 422, detail: "1 problem", errors: [{ pointer: "/x", detail: "bad" }] }), { status: 422 }));
    const e = (await api.tasks().catch((x: unknown) => x)) as HttpError;
    expect(e.fileErrors).toEqual([{ file: "a.tif", error: "unreadable" }, { file: null, error: "empty" }]);
    expect(((await api.tasks().catch((x: unknown) => x)) as HttpError).fileErrors).toEqual([]);
  });

  it("keeps the names a near miss is close to, and sends new_class only to override it", async () => {
    const problem = { status: 422, code: "CLASS_NAME_NEAR_MISS", detail: "No class 'cot' in pets; did you mean 'cat'?", label: "cot", similar_to: ["cat"] };
    const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response(JSON.stringify(problem), { status: 422 }))
      .mockResolvedValueOnce(new Response("{}", { status: 201 }));
    const e = (await api.addClass("pets", "cot").catch((x: unknown) => x)) as HttpError;
    expect([e.code, e.similarTo, e.label]).toEqual(["CLASS_NAME_NEAR_MISS", ["cat"], "cot"]);
    await api.addClass("pets", "cot", undefined, true);
    // No description unless one is given: the server would replace an existing class's with it.
    expect(fetch.mock.calls.map((c) => JSON.parse(c[1]?.body as string) as unknown)).toEqual([
      { name: "cot" }, { name: "cot", new_class: true }]);
  });

  it("falls back to the status line for a body that isn't a problem", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("<html>bad gateway</html>", { status: 502, statusText: "Bad Gateway" }));
    const e = (await api.tasks().catch((x: unknown) => x)) as HttpError;
    expect([e.status, e.code, e.message]).toEqual([502, undefined, "502 Bad Gateway"]);
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("<html>too large</html>", { status: 413 })); // HTTP/2: no reason phrase
    expect(((await api.tasks().catch((x: unknown) => x)) as HttpError).message).toBe("HTTP 413");
  });
});

describe("editsSettled", () => {
  it("waits for the task's edits made so far, not reads, uploads, other tasks' or later edits", async () => {
    const answers: ((r: Response) => void)[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise<Response>((r) => { answers.push(r); }));
    const others = [api.task("pets"), api.predict("pets", [new File(["x"], "a.png")]), api.predictUrls("pets", ["http://x/a.png"]),
      api.addExamples("pets", "cat", [new File(["x"], "a.png")]), api.relabel("birds", "e1", "owl")];
    expect(await editsSettled("pets")).toBe("done"); // nothing to wait for

    const edit = api.relabel("pets", "e1", "dog");
    let settled: string | null = null;
    const waiting = editsSettled("pets").then((s) => { settled = s; });
    const later = api.relabel("pets", "e2", "dog"); // after: not waited for
    await new Promise((r) => setTimeout(r, 5));
    expect(settled).toBeNull();
    answers[5](new Response("{}", { status: 200 }));
    await Promise.all([edit, waiting]);
    expect(settled).toBe("done");
    for (const a of [...answers.slice(0, 5), answers[6]]) a(new Response("[]", { status: 200 }));
    await Promise.all([...others, later]);
  });

  it("says when an edit was refused, and gives up on a slow one", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(new Response("{}", { status: 412 }))
      .mockImplementationOnce(() => new Promise<Response>(() => undefined));
    const refused = api.relabel("pets", "e1", "dog").catch(() => undefined);
    expect(await editsSettled("pets")).toBe("failed");
    await refused;
    void api.relabel("stuck", "e1", "cat"); // never answered
    expect(await editsSettled("stuck", 5)).toBe("slow");
  });

  it("counts an edit queued with trackEdit", async () => {
    let send: (() => void) | undefined;
    trackEdit("pets", new Promise<void>((r) => { send = r; }));
    let settled = false;
    const waiting = editsSettled("pets").then(() => { settled = true; });
    await new Promise((r) => setTimeout(r, 5));
    expect(settled).toBe(false);
    send?.();
    await waiting;
    expect(settled).toBe(true);
  });
});

describe("a model still loading", () => {
  const loading = () => new Response(JSON.stringify({ status: 503, code: "MODEL_LOADING", detail: "Model is loading" }),
    { status: 503, headers: { "Retry-After": "2" } });

  it("is waited for as the server says, and the request sent again", async () => {
    vi.useFakeTimers();
    try {
      const fetch = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(loading())
        .mockResolvedValueOnce(new Response(JSON.stringify([]), { status: 200 }));
      const out = api.tasks();
      await vi.advanceTimersByTimeAsync(1999);
      expect(fetch).toHaveBeenCalledTimes(1);
      await vi.advanceTimersByTimeAsync(1);
      expect(await out).toEqual([]);
      expect(fetch).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it("is waited for only briefly by an edit", async () => {
    vi.useFakeTimers();
    try {
      const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(loading()));
      const out = api.updateTask("pets", { reject_below: 0.5 }).catch((e: unknown) => e);
      await vi.advanceTimersByTimeAsync(2000 * (EDIT_LOADING_TRIES + 1));
      expect(((await out) as HttpError).status).toBe(503);
      expect(fetch).toHaveBeenCalledTimes(EDIT_LOADING_TRIES + 1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops waiting as soon as the request is aborted", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(loading());
    const ctl = new AbortController();
    const out = api.inbox("pets", "uncertain", 0, 10, ctl.signal).catch((e: unknown) => e);
    await new Promise((r) => setTimeout(r, 5));
    ctl.abort();
    expect(((await out) as Error).name).toBe("AbortError");
  });

  it("fails after LOADING_TRIES, and another 503 at once", async () => {
    vi.useFakeTimers();
    try {
      const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(loading()));
      const out = api.tasks().catch((e: unknown) => e);
      await vi.advanceTimersByTimeAsync(2000 * LOADING_TRIES);
      expect(((await out) as HttpError).status).toBe(503);
      expect(fetch).toHaveBeenCalledTimes(LOADING_TRIES + 1);
      fetch.mockResolvedValueOnce(new Response(JSON.stringify({ status: 503, code: "OTHER" }), { status: 503 }));
      expect(((await api.tasks().catch((e: unknown) => e)) as HttpError).status).toBe(503);
      expect(fetch).toHaveBeenCalledTimes(LOADING_TRIES + 2);
    } finally {
      vi.useRealTimers();
    }
  });
});
