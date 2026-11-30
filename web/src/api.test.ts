import { afterEach, describe, expect, it, vi } from "vitest";
import { api, changesSettled, HttpError } from "./api";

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

describe("changesSettled", () => {
  it("waits for edits in flight, but not for reads, predictions or uploads", async () => {
    const answers: ((r: Response) => void)[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(() => new Promise<Response>((r) => { answers.push(r); }));
    const reads = [api.task("pets"), api.predict("pets", [new File(["x"], "a.png")]), api.predictUrls("pets", ["http://x/a.png"])];
    const upload = api.addExamples("pets", "cat", [new File(["x"], "a.png")]);
    let settled = false;
    void changesSettled().then(() => { settled = true; });
    await new Promise((r) => setTimeout(r, 5));
    expect(settled).toBe(true); // nothing to wait for

    const edit = api.relabel("pets", "e1", "dog");
    settled = false;
    const waiting = changesSettled().then(() => { settled = true; });
    await new Promise((r) => setTimeout(r, 5));
    expect(settled).toBe(false);
    answers[4](new Response("{}", { status: 200 }));
    await Promise.all([edit, waiting]);
    expect(settled).toBe(true);
    for (const a of answers.slice(0, 4)) a(new Response("[]", { status: 200 }));
    await Promise.all([...reads, upload]);
  });
});
