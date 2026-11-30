import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Prediction, TaskDetail } from "./api";
import App from "./App";
import { taskDetail } from "./test-data";

/** The undo/redo toast (the header has its own Undo and Redo buttons). */
const toastEl = () => document.querySelector<HTMLElement>(".toast") ?? document.body;

/** One request the App made. */
interface Call { method: string; url: string; body: unknown; signal: AbortSignal | null; headers: Headers }
type Answer = Response | Promise<Response>;
type Route = (c: Call) => Answer | undefined;

const json = (v: unknown, status = 200) => new Response(JSON.stringify(v), { status, headers: { "Content-Type": "application/json" } });
const pets: TaskDetail = taskDetail({
  classes: [{ name: "cat", description: "", count: 1, reject_below: null }, { name: "dog", description: "", count: 0, reject_below: null }],
  examples: [{ id: "e1", label: "cat", added: "2026-01-01T00:00:00", file: "e1.jpg", note: "", source: "e1.jpg", tags: [] }],
});
const birds = taskDetail({ name: "birds", revision: 1 });
const summary = (t: TaskDetail) => ({
  name: t.name, uid: t.uid, classifier: t.classifier, embedder: t.embedder, counts: {}, created: "", last_evaluation: null,
  n_classes: t.classes.length, n_examples: t.examples.length, n_inbox: 0, revision: t.revision, warnings: [],
});

let calls: Call[] = [];
/** Answer the App's requests: ``route`` first, then a server holding ``pets`` and ``birds``. */
function serve(route: Route = () => undefined) {
  calls = [];
  vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
    const c: Call = { method: init?.method ?? "GET", url: typeof input === "string" ? input : input instanceof URL ? input.href : input.url, body: init?.body, signal: init?.signal ?? null, headers: new Headers(init?.headers) };
    calls.push(c);
    const mine = route(c);
    if (mine) return Promise.resolve(mine);
    const tasks: Record<string, TaskDetail> = { pets, birds };
    if (c.url === "/api/tasks") return Promise.resolve(json([summary(pets), summary(birds)]));
    if (c.url === "/api/models") return Promise.resolve(json({ classifiers: ["gda"], embedders: [] }));
    if (c.url === "/api/health") {
      return Promise.resolve(json({ status: "ok", auth_required: false, models_loaded: [], jobs_running: 0, url_fetch: false,
        max_request_bytes: 1 << 30, max_upload_bytes: 1 << 26 }));
    }
    const m = /^\/api\/tasks\/([^/?]+)$/.exec(c.url);
    if (m && c.method === "GET") return Promise.resolve(json(tasks[m[1]]));
    if (c.url.includes("/inbox?")) return Promise.resolve(json({ items: [], total: 0, offset: 0 }));
    return Promise.resolve(json({ detail: `unexpected ${c.method} ${c.url}` }, 500));
  });
}
/** Uploads that the server answers only when ``release`` is called, a batch at a time. */
function holdUploads() {
  const waiting: (() => void)[] = [];
  let n = 0;
  const route: Route = (c) => {
    if (!(c.method === "POST" && c.url.endsWith("/examples"))) return undefined;
    const files = (c.body as FormData).getAll("files").length;
    return new Promise<Response>((res) => {
      waiting.push(() => { n += files; res(json({ added: Array.from({ length: files }, () => ({})), errors: [], task: { ...pets, revision: 3 + n } }, 201)); });
    });
  };
  return { route, release: () => { waiting.shift()?.(); } };
}
/** A server holding "pets" whose undo steps behave as the real one's: an upload batch joins the
 * step on top when that is its undo group's and nothing was saved since. Uploads are answered only
 * when ``release`` is called, a batch at a time; ``other`` makes another change meanwhile. */
function historyServer() {
  let rev = 3;
  const steps: { group: string | null; count: number; rev: number; label: string }[] = [];
  const waiting: (() => void)[] = [];
  const detail = () => {
    const top = steps[steps.length - 1] as (typeof steps)[number] | undefined;
    return { ...pets, revision: rev, can_undo: !!top, undo_label: top?.label ?? "", undo_group: top?.group ?? null, can_redo: false, redo_label: "" };
  };
  const change = (group: string | null, count: number, label: (n: number) => string) => {
    const top = steps[steps.length - 1] as (typeof steps)[number] | undefined;
    if (group && top?.group === group && top.rev === rev) {
      top.count += count;
      top.label = label(top.count);
      top.rev = ++rev;
    } else steps.push({ group, count, label: label(count), rev: ++rev });
  };
  const route: Route = (c) => {
    if (c.method === "POST" && c.url === "/api/tasks/pets/examples") {
      const form = c.body as FormData;
      const n = form.getAll("files").length, group = String(form.get("undo_group"));
      return new Promise<Response>((res) => {
        waiting.push(() => {
          change(group, n, (k) => `add ${String(k)} examples`);
          res(json({ added: Array.from({ length: n }, () => ({})), errors: [], task: detail() }, 201));
        });
      });
    }
    if (c.method === "POST" && c.url === "/api/tasks/pets/undo") {
      const undone = steps.pop();
      rev++;
      return json({ ...detail(), can_redo: true, redo_label: undone?.label ?? "" });
    }
    if (c.method === "GET" && c.url === "/api/tasks/pets") return json(detail());
    return undefined;
  };
  return { route, steps, release: () => { waiting.shift()?.(); }, other: (label: string) => { change(null, 1, () => label); } };
}
/** Drop ``n`` images on the class card at ``card`` (the first). */
function drop(container: HTMLElement, n: number, card = 0) {
  const input = container.querySelectorAll<HTMLInputElement>(".class-card input[type=file]")[card] as HTMLInputElement | undefined;
  if (!input) throw new Error("no file input");
  const files = Array.from({ length: n }, (_, i) => new File(["x"], `${String(i)}.png`, { type: "image/png" }));
  fireEvent.change(input, { target: { files } });
}
const taskLoads = (name: string) => calls.filter((c) => c.method === "GET" && c.url === `/api/tasks/${name}`).length;

async function open(hash: string) {
  await act(async () => {
    location.hash = hash;
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    await Promise.resolve();
  });
}

beforeEach(() => { location.hash = "#/pets/examples"; });
afterEach(() => { cleanup(); location.hash = ""; });

describe("App", () => {
  it.each([400, 404, 409])("fetches the task again when a change is refused with %i", async (status) => {
    serve((c) => (c.method === "DELETE" ? json({ detail: "No such example" }, status) : undefined));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete example" }));
    expect(await screen.findByText(/No such example/)).toBeDefined();
    await waitFor(() => { expect(taskLoads("pets")).toBe(2); });
  });

  it.each([["EXAMPLE_NOT_FOUND", true], ["TASK_NOT_FOUND", true], ["JOB_NOT_FOUND", false], [undefined, false]])(
    "says the task changed elsewhere for a 404 with %s only if it is about the task", async (code, said) => {
      serve((c) => (c.method === "DELETE" ? json({ detail: "Gone", code }, 404) : undefined));
      render(<App />);
      fireEvent.click(await screen.findByRole("button", { name: "Delete example" }));
      const alert = await screen.findByRole("alert");
      expect(alert.textContent).toContain("Gone");
      expect(alert.textContent?.includes("The task changed elsewhere")).toBe(said);
    });

  it("shows the task as fetched after a 404, though it is at an older revision", async () => {
    let gone = false;
    serve((c) => {
      if (c.method === "DELETE") { gone = true; return json({ detail: "No example 'e1'", code: "EXAMPLE_NOT_FOUND" }, 404); }
      if (gone && c.url === "/api/tasks/pets") return json({ ...pets, revision: 1, examples: [], classes: [{ name: "fox", description: "", count: 0, reject_below: null }] });
      return undefined;
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete example" }));
    expect(await screen.findByRole("heading", { name: "fox" })).toBeDefined();
  });

  it("shows a task deleted and made again elsewhere under its name, whose revisions started again", async () => {
    const again = taskDetail({ uid: "uid-new", revision: 1, classes: [{ name: "fox", description: "", count: 0, reject_below: null }] });
    let remade = false;
    serve((c) => {
      if (!remade) return undefined;
      if (c.url === "/api/tasks") return json([summary(again), summary(birds)]);
      if (c.url === "/api/tasks/pets") return json(again);
      return undefined;
    });
    render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    remade = true;
    act(() => { window.dispatchEvent(new Event("focus")); }); // back from the other window: the list is fetched again
    expect(await screen.findByRole("heading", { name: "fox" })).toBeDefined();
    expect(screen.queryByRole("heading", { name: "cat" })).toBeNull();
  });

  it("fetches the inbox again after signing in, if it was refused for want of a session", async () => {
    let refused = false;
    serve((c) => {
      if (c.url === "/api/login") return new Response(null, { status: 204 });
      if (c.url.includes("/inbox?") && !refused) { refused = true; return json({ detail: "Not signed in" }, 401); }
      return undefined;
    });
    location.hash = "#/pets/inbox";
    render(<App />);
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    fireEvent.change(within(dialog).getByLabelText("Token"), { target: { value: "secret" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    await waitFor(() => { expect(calls.filter((c) => c.url.includes("/inbox?"))).toHaveLength(2); });
  });

  it("doesn't fetch the task again after other errors", async () => {
    serve((c) => (c.method === "DELETE" ? json({ detail: "Disk full" }, 500) : undefined));
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete example" }));
    await screen.findByText("Disk full");
    expect(taskLoads("pets")).toBe(1);
  });

  it("Enter doesn't add a rejected prediction; a number key does", async () => {
    const rejected: Prediction = { label: null, labels: [], top_label: "cat", rejected: true, confidence: 0.3, similarity: 0.1,
      scores: { cat: 0.3, dog: 0.2 }, evidence: [], error: null };
    serve((c) => {
      if (c.url.includes("/predict")) return json([rejected]);
      if (c.method === "POST" && c.url.endsWith("/examples")) return json({ added: [{}], errors: [], task: pets }, 201);
      return undefined;
    });
    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    location.hash = "#/pets/predict";
    const { container } = render(<App />);
    await screen.findByText(/Drop images to classify/);
    const input = container.querySelector<HTMLInputElement>("input[type=file]");
    if (!input) throw new Error("no file input");
    fireEvent.change(input, { target: { files: [new File(["x"], "a.png", { type: "image/png" })] } });
    await screen.findByText(/Unknown, closest “cat”/);
    const adds = () => calls.filter((c) => c.method === "POST" && c.url.endsWith("/examples"));
    fireEvent.keyDown(document.body, { key: "Enter" });
    await new Promise((r) => setTimeout(r, 20));
    expect(adds()).toHaveLength(0);
    fireEvent.keyDown(document.body, { key: "2" });
    await waitFor(() => { expect(adds()).toHaveLength(1); });
    expect((adds()[0].body as FormData).get("label")).toBe("dog");
  });

  it("an upload goes on while tabs are switched, and stops (saying so) when another task opens", async () => {
    const held = holdUploads();
    serve(held.route);
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 150); // two batches
    await screen.findByText(/Uploading 0 \/ 150/);
    const upload = calls.find((c) => c.method === "POST");
    expect((upload?.body as FormData).get("undo_group")).toBeTruthy();

    await open("#/pets/predict");
    await screen.findByText(/Drop images to classify/);
    await open("#/pets/examples");
    await screen.findByText(/Uploading 0 \/ 150/); // still going, shown again
    expect(upload?.signal?.aborted).toBe(false);

    await open("#/birds/examples");
    expect(upload?.signal?.aborted).toBe(false); // the server may store it: it is waited for and counted
    act(() => { held.release(); });
    expect(await screen.findByText("Upload to pets stopped: 100 of 150 added")).toBeDefined();
    expect(calls.filter((c) => c.method === "POST")).toHaveLength(1);
  });

  it("Ctrl+Z during an upload stops it after the batch in flight, then undoes all of it", async () => {
    const server = historyServer();
    serve(server.route);
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 250);
    await screen.findByText(/Uploading 0 \/ 250/);
    act(() => { server.release(); });
    await screen.findByText(/Uploading 100 \/ 250/);
    expect(screen.getByRole("button", { name: "Undo" }).title).toBe("Stop the upload and undo it (Ctrl+Z)");
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await screen.findByText(/Stopping 100 \/ 250/);
    expect(calls.some((c) => c.url.endsWith("/undo"))).toBe(false); // not before the batch in flight lands
    act(() => { server.release(); });
    expect(await screen.findByText("Stopped the upload. Undid add 200 examples")).toBeDefined();
    const posts = calls.filter((c) => c.method === "POST").map((c) => c.url);
    expect(posts).toEqual(["/api/tasks/pets/examples", "/api/tasks/pets/examples", "/api/tasks/pets/undo"]);
    expect(server.steps).toEqual([]);
    // The toast offers Redo, until the task changes again (then it would redo nothing).
    expect(within(toastEl()).getByRole("button", { name: "Redo" })).toBeDefined();
  });

  it("Ctrl+Z during uploads to two classes at once undoes both", async () => {
    const server = historyServer();
    serve(server.route);
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 250);
    drop(container, 150, 1); // to "dog", while "cat" is uploading: their batches alternate
    await screen.findByText(/Uploading 0 \/ 150/);
    act(() => { server.release(); });
    act(() => { server.release(); });
    await screen.findByText(/Uploading 100 \/ 150/);
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await screen.findByText(/Stopping 100 \/ 150/);
    act(() => { server.release(); });
    act(() => { server.release(); });
    expect(await screen.findByText("Stopped the upload. Undid add 350 examples")).toBeDefined();
    expect(calls.filter((c) => c.url.endsWith("/undo"))).toHaveLength(1); // one shared undo group: one step
    expect(server.steps).toEqual([]);
  });

  it("Ctrl+Z during an upload stops at a change made meanwhile, and says the rest of the upload is under it", async () => {
    const server = historyServer();
    serve(server.route);
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 250);
    await screen.findByText(/Uploading 0 \/ 250/);
    act(() => { server.release(); });
    await screen.findByText(/Uploading 100 \/ 250/);
    server.other("relabel 1 example"); // say, in another tab: the next batch starts a new step
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await screen.findByText(/Stopping 100 \/ 250/);
    act(() => { server.release(); });
    expect(await screen.findByText("Stopped the upload. Undid add 100 examples. The rest of it is under a change made "
      + "meanwhile (relabel 1 example): undo that to reach it.")).toBeDefined();
    expect(server.steps.map((s) => s.label)).toEqual(["add 100 examples", "relabel 1 example"]);
  });

  it("undoes and redoes only at the revision shown, so a change made elsewhere meanwhile isn't undone instead", async () => {
    serve((c) => {
      if (c.url === "/api/tasks/pets/undo") return json({ ...pets, revision: 4, can_redo: true, redo_label: "add 2 examples" });
      if (c.url === "/api/tasks/pets/redo") return json({ ...pets, revision: 5 });
      return undefined;
    });
    render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    const redo = await waitFor(() => within(document.querySelector<HTMLElement>(".toast") ?? document.createElement("div")).getByRole("button", { name: "Redo" }));
    fireEvent.click(redo);
    await waitFor(() => { expect(calls.some((c) => c.url.endsWith("/redo"))).toBe(true); });
    const ifMatch = (end: string) => calls.find((c) => c.url.endsWith(end))?.headers.get("If-Match");
    expect(ifMatch("/undo")).toBe('"3"');
    expect(ifMatch("/redo")).toBe('"4"');
  });

  it("Ctrl+Z right after a change, before its answer, waits for it and undoes it at its revision", async () => {
    const answers: ((r: Response) => void)[] = [];
    serve((c) => {
      if (c.method === "PATCH") return new Promise<Response>((res) => { answers.push(res); });
      if (c.url === "/api/tasks/pets/undo") return json({ ...pets, revision: 5, can_redo: true, redo_label: "relabel 1 example" });
      return undefined;
    });
    render(<App />);
    const sel = await screen.findByLabelText("Move to class");
    fireEvent.focus(sel);
    fireEvent.change(sel, { target: { value: "dog" } });
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await new Promise((r) => setTimeout(r, 20));
    expect(calls.some((c) => c.url.endsWith("/undo"))).toBe(false); // not before the relabel's answer
    answers[0](json({ ...pets, revision: 4, can_undo: true, undo_label: "relabel 1 example" }));
    await waitFor(() => { expect(calls.some((c) => c.url.endsWith("/undo"))).toBe(true); });
    expect(calls.find((c) => c.url.endsWith("/undo"))?.headers.get("If-Match")).toBe('"4"');
    expect(await screen.findByText(/Undid relabel 1 example/)).toBeDefined();
  });

  it("an undo waiting for a change is dropped if the user opens another task meanwhile", async () => {
    const answers: ((r: Response) => void)[] = [];
    serve((c) => {
      if (c.method === "PATCH") return new Promise<Response>((res) => { answers.push(res); });
      return undefined;
    });
    render(<App />);
    const sel = await screen.findByLabelText("Move to class");
    fireEvent.focus(sel);
    fireEvent.change(sel, { target: { value: "dog" } });
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await open("#/birds/examples");
    await screen.findByRole("heading", { name: "birds" });
    answers[0](json({ ...pets, revision: 4, can_undo: true, undo_label: "relabel 1 example" }));
    await new Promise((r) => setTimeout(r, 20));
    expect(calls.some((c) => c.url.endsWith("/undo"))).toBe(false);
  });

  it.each([["undo", "z", false, "undone"], ["redo", "z", true, "redone"]])(
    "a refused %s (the task changed elsewhere) says so and reloads the task", async (which, key, shiftKey, done) => {
      let rev = 3;
      serve((c) => {
        if (c.url === `/api/tasks/pets/${which}`) {
          rev = 7; // changed elsewhere since the tab last saw it
          return c.headers.get("If-Match") === '"3"' ? json({ code: "PRECONDITION_FAILED", detail: "The task changed since that revision", revision: 7 }, 412) : undefined;
        }
        if (c.url === "/api/tasks/pets" && c.method === "GET") return json({ ...pets, revision: rev, can_redo: true, undo_label: "relabel 1 example" });
        return undefined;
      });
      render(<App />);
      await screen.findByRole("heading", { name: "cat" });
      await waitFor(() => { expect(taskLoads("pets")).toBe(1); });
      fireEvent.keyDown(document.body, { key, ctrlKey: true, shiftKey });
      expect(await screen.findByText(`The task changed elsewhere, so nothing was ${done}. It has been reloaded`)).toBeDefined();
      await waitFor(() => { expect(screen.getByRole("button", { name: "Undo" }).title).toBe("Undo relabel 1 example (Ctrl+Z)"); });
      expect(document.querySelector(".toast")).toBeNull();
    });

  it("signing in again keeps the page, and says what uploads stopped meanwhile", async () => {
    let signedOut = false;
    let posts = 0;
    serve((c) => {
      if (c.url === "/api/login") { signedOut = false; return new Response(null, { status: 204 }); }
      if (signedOut) return json({ detail: "Not signed in" }, 401);
      if (c.method === "POST" && c.url.endsWith("/examples")) {
        posts += 1;
        if (posts === 2) { signedOut = true; return json({ detail: "Not signed in" }, 401); } // the session ended mid-upload
        return json({ added: Array.from({ length: 100 }, () => ({})), errors: [], task: { ...pets, revision: 4 } }, 201);
      }
      return undefined;
    });
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 300);
    const dialog = await screen.findByRole("dialog", { name: "Sign in" });
    expect(screen.getByText(/Your session has ended/)).toBeDefined();
    expect(screen.getByRole("heading", { name: "cat" })).toBeDefined(); // the page stays behind it
    expect(screen.queryByRole("alert")).toBeNull(); // no "Not signed in" error behind the dialog
    fireEvent.change(within(dialog).getByLabelText("Token"), { target: { value: "secret" } });
    fireEvent.click(within(dialog).getByRole("button", { name: "Sign in" }));
    expect(await screen.findByText("While you were signed out: Upload stopped: 100 of 300 added; add the other 200 again.")).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByRole("heading", { name: "cat" })).toBeDefined();
    const login = calls.find((c) => c.url === "/api/login");
    expect(JSON.parse(login?.body as string)).toEqual({ token: "secret" });
  });

  it("offers Log out when the server has a token", async () => {
    serve((c) => {
      if (c.url === "/api/health") {
        return json({ status: "ok", auth_required: true, models_loaded: [], jobs_running: 0, url_fetch: false, max_request_bytes: 1 << 30, max_upload_bytes: 1 << 26 });
      }
      if (c.url === "/api/logout") return new Response(null, { status: 204 });
      return undefined;
    });
    const reload = vi.fn();
    vi.spyOn(window, "location", "get").mockReturnValue({ ...window.location, reload, hash: "#/pets/examples" } as Location);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Log out" }));
    await waitFor(() => { expect(reload).toHaveBeenCalled(); });
    expect(calls.filter((c) => c.url === "/api/logout").map((c) => c.method)).toEqual(["POST"]);
  });

  it("Log out after the session already ended just starts afresh, with no error", async () => {
    serve((c) => {
      if (c.url === "/api/health") {
        return json({ status: "ok", auth_required: true, models_loaded: [], jobs_running: 0, url_fetch: false, max_request_bytes: 1 << 30, max_upload_bytes: 1 << 26 });
      }
      if (c.url === "/api/logout") return json({ detail: "Not signed in" }, 401);
      return undefined;
    });
    const reload = vi.fn();
    vi.spyOn(window, "location", "get").mockReturnValue({ ...window.location, reload, hash: "#/pets/examples" } as Location);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Log out" }));
    await waitFor(() => { expect(reload).toHaveBeenCalled(); });
    expect(screen.queryByText("Not signed in")).toBeNull();
  });

  /** Move example e1 to class dog, with its menu. */
  const moveToDog = async () => {
    const menu = await screen.findByRole("combobox", { name: "Move to class" });
    fireEvent.focus(menu);
    fireEvent.change(menu, { target: { value: "dog" } });
  };

  it("says a class picked from those shown is gone, in its words, when the server takes it for a typo", async () => {
    serve((c) => (c.method === "PATCH" ? json({ status: 422, code: "CLASS_NAME_NEAR_MISS", label: "dog", similar_to: ["dot"],
      detail: "No class 'dog' in pets; did you mean 'dot'? Send new_class=true to create it" }, 422) : undefined));
    render(<App />);
    await moveToDog();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("There is no class “dog” any more: the task changed elsewhere and has been reloaded.");
    expect(alert.textContent).not.toContain("new_class");
    await waitFor(() => { expect(taskLoads("pets")).toBe(2); });
  });

  const nearMiss = () => json({ status: 422, code: "CLASS_NAME_NEAR_MISS", label: "dog", similar_to: ["dot"],
    detail: "No class 'dog' in pets; did you mean 'dot'? Send new_class=true to create it" }, 422);

  it("says a class an upload was dropped on is gone, in its words, when the server takes it for a typo", async () => {
    serve((c) => (c.method === "POST" && c.url.endsWith("/examples") ? nearMiss() : undefined));
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "dog" });
    drop(container, 1, 1);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("There is no class “dog” any more: the task changed elsewhere and has been reloaded. Upload stopped: 0 of 1 added");
    expect(alert.textContent).not.toContain("new_class");
    await waitFor(() => { expect(taskLoads("pets")).toBe(2); });
  });

  it("says so of an upload to a task left meanwhile, without reloading the one open", async () => {
    let answer: (r: Response) => void = () => undefined;
    serve((c) => (c.method === "POST" && c.url.endsWith("/examples") ? new Promise<Response>((res) => { answer = res; }) : undefined));
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "dog" });
    drop(container, 1, 1);
    await screen.findByText(/Uploading 0 \/ 1/);
    await open("#/birds/examples");
    await screen.findByRole("heading", { name: "birds" });
    act(() => { answer(nearMiss()); });
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("There is no class “dog” any more: the task changed elsewhere. Upload to pets stopped: 0 of 1 added×");
    expect(taskLoads("birds")).toBe(1);
  });

  it("says so when labelling as a class shown made it again, it having been deleted elsewhere", async () => {
    serve((c) => (c.method === "PATCH" ? json({ ...pets, revision: 5, created_classes: ["dog"] }) : undefined));
    render(<App />);
    await moveToDog();
    await waitFor(() => { expect(toastEl().textContent).toContain("Class “dog” had been deleted elsewhere: this made it again"); });
    expect(within(toastEl()).getByRole("button", { name: "Undo" })).toBeDefined();
  });

  it("says so when an upload to a class shown made it again", async () => {
    serve((c) => (c.method === "POST" && c.url.endsWith("/examples")
      ? json({ added: [{}], unchanged: [], moved: [], errors: [], created_classes: ["dog"], task: { ...pets, revision: 4 } }, 201) : undefined));
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "dog" });
    drop(container, 1, 1);
    await waitFor(() => { expect(toastEl().textContent).toContain("Class “dog” had been deleted elsewhere"); });
  });

  it("says nothing of a class a change created that wasn't shown", async () => {
    serve((c) => (c.method === "PATCH" ? json({ ...pets, revision: 5, created_classes: ["fox"] }) : undefined));
    render(<App />);
    await moveToDog();
    await waitFor(() => { expect(calls.some((c) => c.method === "PATCH")).toBe(true); });
    await act(() => new Promise((r) => setTimeout(r, 20)));
    expect(document.querySelector(".toast")).toBeNull();
  });

  it("says each toast in a live region that is always there, and keeps it while pointed at or focused", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      serve((c) => (c.url === "/api/tasks/pets/undo" ? json({ ...pets, revision: 4, can_redo: true, redo_label: "x" }) : undefined));
      render(<App />);
      await screen.findByRole("heading", { name: "cat" });
      const region = document.querySelector(".toast-region");
      expect(region?.getAttribute("role")).toBe("status");
      expect(region?.textContent).toBe("");
      fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
      const toast = await waitFor(() => { const t = document.querySelector<HTMLElement>(".toast"); if (!t) throw new Error("no toast"); return t; });
      const redo = within(toast).getByRole("button", { name: "Redo" });
      expect(document.querySelector(".toast-region")).toBe(region);
      expect(region?.textContent).toContain("Undid");
      const dismiss = within(toast).getByRole("button", { name: "Dismiss" });
      const later = (ms: number) => { act(() => { vi.advanceTimersByTime(ms); }); };
      act(() => { redo.focus(); });
      later(7000);
      act(() => { dismiss.focus(); }); // focus moves within it
      later(7000);
      expect(document.querySelector(".toast")).not.toBeNull();
      act(() => { dismiss.blur(); });
      fireEvent.mouseEnter(toastEl());
      later(7000);
      expect(document.querySelector(".toast")).not.toBeNull();
      fireEvent.mouseLeave(toastEl());
      later(5000);
      expect(document.querySelector(".toast")).not.toBeNull(); // a few seconds after the pointer left
      later(1500);
      expect(document.querySelector(".toast")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("lets the toast go once the focused button in it went, though no blur was said", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      serve((c) => {
        if (c.url === "/api/tasks/pets/undo") return json({ ...pets, revision: 4, can_redo: true, redo_label: "x" });
        if (c.method === "DELETE") return json({ ...pets, revision: 5, examples: [], can_redo: false });
        return undefined;
      });
      render(<App />);
      await screen.findByRole("heading", { name: "cat" });
      fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
      const redo = await waitFor(() => within(document.querySelector<HTMLElement>(".toast") ?? document.createElement("div")).getByRole("button", { name: "Redo" }));
      act(() => { redo.focus(); });
      // Chromium says no blur when a focused element is removed (jsdom does): as there.
      redo.addEventListener("focusout", (e) => { e.stopPropagation(); });
      fireEvent.click(screen.getByRole("button", { name: "Delete example" })); // the task changes: Redo goes
      await waitFor(() => { expect(within(toastEl()).queryByRole("button", { name: "Redo" })).toBeNull(); });
      await act(() => vi.advanceTimersByTimeAsync(2000)); // seen gone
      await act(() => vi.advanceTimersByTimeAsync(7000));
      expect(document.querySelector(".toast")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it.each(["Redo", "Dismiss"])("puts the focus on the page after the toast's %s, rather than nowhere", async (name) => {
    serve((c) => {
      if (c.url === "/api/tasks/pets/undo") return json({ ...pets, revision: 4, can_redo: true, redo_label: "x" });
      if (c.url === "/api/tasks/pets/redo") return json({ ...pets, revision: 5, can_redo: false });
      return undefined;
    });
    render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    const button = await waitFor(() => within(document.querySelector<HTMLElement>(".toast") ?? document.createElement("div")).getByRole("button", { name }));
    button.focus();
    fireEvent.click(button);
    expect(document.activeElement).toBe(screen.getByRole("main"));
  });

  it("drops a start answered after the task was made again elsewhere, rather than put it over the new task's evaluation", async () => {
    const two = [pets.examples[0], { ...pets.examples[0], id: "e2" }];
    const again = taskDetail({ uid: "uid-new", revision: 1, examples: two, classes: pets.classes });
    let remade = false;
    let answer: () => void = () => undefined;
    const job = (id: string) => ({ id, kind: "evaluate", task: "pets", status: "running", stage: "embedding", done: 1, total: 4, result: null, error: null });
    serve((c) => {
      if (c.method === "POST" && c.url === "/api/tasks/pets/evaluate/jobs") {
        if (!remade) return new Promise<Response>((res) => { answer = () => { res(json(job("j1"), 202)); }; });
        return json(job("j2"), 202);
      }
      if (c.url.startsWith("/api/jobs/")) return json(job(c.url.slice("/api/jobs/".length)));
      if (c.url === "/api/tasks" && remade) return json([summary(again), summary(birds)]);
      if (c.url === "/api/tasks/pets") return json(remade ? again : { ...pets, examples: two });
      return undefined;
    });
    location.hash = "#/pets/evaluate";
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Run evaluation" }));
    remade = true;
    act(() => { window.dispatchEvent(new Event("focus")); }); // the list says the task was made again
    const run = await screen.findByRole("button", { name: "Run evaluation" }); // the new task's view
    fireEvent.click(run);
    await screen.findByText(/Embedding 1 \/ 4/);
    await act(async () => { answer(); await new Promise((r) => setTimeout(r, 20)); });
    expect(screen.getByText(/Embedding 1 \/ 4/)).toBeDefined(); // the new task's run, still followed
    expect(calls.some((c) => c.url === "/api/jobs/j1")).toBe(false);
  });

  it("keeps the focus on Run evaluation while it runs", async () => {
    const two = [pets.examples[0], { ...pets.examples[0], id: "e2" }];
    serve((c) => {
      if (c.method === "POST" && c.url === "/api/tasks/pets/evaluate/jobs") {
        return json({ id: "j1", kind: "evaluate", task: "pets", status: "running", stage: "embedding", done: 1, total: 4, result: null, error: null }, 202);
      }
      if (c.url === "/api/jobs/j1") return json({ id: "j1", kind: "evaluate", task: "pets", status: "running", stage: "embedding", done: 1, total: 4, result: null, error: null });
      if (c.url === "/api/tasks/pets") return json({ ...pets, examples: two });
      return undefined;
    });
    location.hash = "#/pets/evaluate";
    render(<App />);
    const run = await screen.findByRole("button", { name: "Run evaluation" });
    run.focus();
    fireEvent.click(run);
    await screen.findByText(/Embedding 1 \/ 4/);
    const busy = screen.getByRole("button", { name: "Evaluating…" });
    expect(busy.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(busy);
    fireEvent.click(busy);
    expect(calls.filter((c) => c.url === "/api/tasks/pets/evaluate/jobs")).toHaveLength(1);
  });

  it("keeps the focus on Find near-duplicate examples while it searches", async () => {
    const two = [pets.examples[0], { ...pets.examples[0], id: "e2" }];
    let answer: () => void = () => undefined;
    serve((c) => {
      if (c.url.startsWith("/api/tasks/pets/duplicates")) return new Promise<Response>((res) => { answer = () => { res(json([])); }; });
      if (c.url === "/api/tasks/pets") return json({ ...pets, examples: two });
      return undefined;
    });
    location.hash = "#/pets/evaluate";
    render(<App />);
    const find = await screen.findByRole("button", { name: "Find near-duplicate examples" });
    find.focus();
    fireEvent.click(find);
    const busy = await screen.findByRole("button", { name: "Searching…" });
    expect(busy.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(busy);
    fireEvent.click(busy);
    expect(calls.filter((c) => c.url.startsWith("/api/tasks/pets/duplicates"))).toHaveLength(1);
    act(() => { answer(); });
    await screen.findByText("No near-duplicates.");
    expect(document.activeElement).toBe(find);
  });

  it("keeps the focus on Save settings while it saves and once saved, when there is nothing to save", async () => {
    let answer: () => void = () => undefined;
    serve((c) => (c.method === "PATCH" ? new Promise<Response>((res) => { answer = () => { res(json({ ...pets, revision: 4, temperature: 2 })); }; }) : undefined));
    location.hash = "#/pets/settings";
    render(<App />);
    const save = await screen.findByRole("button", { name: "Save settings" });
    expect(save.getAttribute("aria-disabled")).toBe("true"); // nothing to save yet
    fireEvent.click(save);
    fireEvent.change(screen.getByRole("textbox", { name: /^Confidence temperature/ }), { target: { value: "2" } });
    expect(save.getAttribute("aria-disabled")).toBe("false");
    save.focus();
    fireEvent.click(save);
    await screen.findByRole("button", { name: "Saving…" });
    expect(save.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(save);
    act(() => { answer(); });
    await screen.findByRole("button", { name: "Save settings" });
    expect(save.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(save);
    expect(calls.filter((c) => c.method === "PATCH")).toHaveLength(1);
  });

  it("keeps the focus on Load more while it loads, and as it turns into Show more", async () => {
    const entry = (i: number) => ({ id: `i${String(i)}`, source: `${String(i)}.jpg`, file: `${String(i)}.jpg`, added: "2026-01-01T00:00:00", margin: null, prediction: null });
    let answer: () => void = () => undefined;
    serve((c) => {
      const page = /\/inbox\?.*offset=(\d+)/.exec(c.url);
      if (!page) return c.url === "/api/tasks/pets" ? json({ ...pets, inbox_count: 200 }) : undefined;
      const offset = Number(page[1]);
      // Fewer than asked for: the list shrank meanwhile, so what is loaded is all there is for now.
      const r = json({ items: Array.from({ length: offset ? 100 : 10 }, (_, k) => entry(offset + k)), total: 200, offset });
      return offset ? new Promise<Response>((res) => { answer = () => { res(r); }; }) : r;
    });
    location.hash = "#/pets/inbox";
    render(<App />);
    const more = await screen.findByRole("button", { name: "Load 190 more" });
    more.focus();
    fireEvent.click(more);
    await screen.findByRole("button", { name: "Loading…" });
    expect(more.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(more);
    act(() => { answer(); });
    await screen.findByRole("button", { name: "Show 50 more" });
    expect(document.activeElement).toBe(more);
  });

  it("says each of several uploads that stopped at once", async () => {
    serve((c) => (c.method === "POST" && c.url.endsWith("/examples") ? json({ detail: "Disk full" }, 500) : undefined));
    const { container } = render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    drop(container, 1, 0);
    drop(container, 1, 1);
    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toContain("Disk full. Upload stopped: 0 of 1 added. Disk full. Upload stopped: 0 of 1 added");
    });
  });

  it("moves along the tabs as fast as the arrow keys are pressed", async () => {
    serve();
    render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    screen.getByRole("tab", { name: "Examples" }).focus();
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "ArrowRight" });
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "ArrowRight" }); // before the hash change is seen
    expect(location.hash).toBe("#/pets/predict");
  });

  it("drops the toast's Redo once the task changed", async () => {
    serve((c) => {
      if (c.url === "/api/tasks/pets/undo") return json({ ...pets, revision: 4, can_redo: true, redo_label: "x" });
      if (c.method === "DELETE") return json({ ...pets, revision: 5, examples: [], can_redo: false });
      return undefined;
    });
    render(<App />);
    await screen.findByRole("heading", { name: "cat" });
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    await waitFor(() => { within(toastEl()).getByRole("button", { name: "Redo" }); });
    fireEvent.click(screen.getByRole("button", { name: "Delete example" }));
    await waitFor(() => { expect(within(toastEl()).queryByRole("button", { name: "Redo" })).toBeNull(); });
    expect(screen.getByText(/Undid/)).toBeDefined();
  });
});

describe("Predict, as the App shows it", () => {
  const pred = (label: string): Prediction => ({ label, labels: [label], top_label: label, rejected: false, confidence: 0.9, similarity: 0.8,
    scores: { [label]: 0.9 }, evidence: [], error: null });
  const fox = { name: "fox", description: "", count: 1, reject_below: null };
  let added = 0;
  let examples: TaskDetail["examples"] = [];
  /** Answers predictions by file name (``fox.png`` is a fox, the rest cats) and adds, at a new
   * revision, answered when ``hold`` (if given) resolves. */
  const predictServer = (over: Route = () => undefined, hold?: () => Promise<void>): Route => (c) => {
    const mine = over(c);
    if (mine) return mine;
    if (c.url.includes("/predict")) return json((c.body as FormData).getAll("files").map((f) => pred((f as File).name.startsWith("fox") ? "fox" : "cat")));
    if (c.method === "POST" && c.url.endsWith("/examples")) {
      const n = ++added;
      examples.push({ ...pets.examples[0], id: `x${String(n)}` });
      const answer = () => json({ added: [{ id: `x${String(n)}` }], unchanged: [], moved: [], errors: [], created_classes: [],
        task: { ...pets, revision: 3 + n, examples: [...examples] } }, 201);
      return hold ? hold().then(answer) : answer();
    }
    return undefined;
  };
  const classify = async (container: HTMLElement, names: string[]) => {
    const input = container.querySelector<HTMLInputElement>("input[type=file]");
    if (!input) throw new Error("no file input");
    fireEvent.change(input, { target: { files: names.map((n) => new File(["x"], n, { type: "image/png" })) } });
    await waitFor(() => { expect(document.querySelectorAll(".result")).toHaveLength(names.length); });
    await waitFor(() => { expect(document.activeElement).toBe(document.querySelector(".result")); }); // the top result, once shown
  };
  const highlighted = () => document.querySelector(".result.current .file")?.textContent;
  beforeEach(() => {
    added = 0;
    examples = [...pets.examples];
    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    location.hash = "#/pets/predict";
  });

  it("fetches the task once for a class a prediction names that is gone, not again at each label", async () => {
    serve(predictServer());
    const { container } = render(<App />);
    await screen.findByText(/Drop images to classify/);
    await classify(container, ["a.png", "b.png", "c.png", "fox.png"]);
    await waitFor(() => { expect(taskLoads("pets")).toBe(2); }); // fox may have been added elsewhere: asked once
    for (const name of ["a.png", "b.png", "c.png"]) {
      expect(highlighted()).toBe(name);
      fireEvent.keyDown(document.body, { key: "1" });
      await waitFor(() => { expect(highlighted()).not.toBe(name); });
    }
    await waitFor(() => { expect(calls.filter((c) => c.method === "POST" && c.url.endsWith("/examples"))).toHaveLength(3); });
    await act(() => new Promise((r) => setTimeout(r, 50)));
    expect(taskLoads("pets")).toBe(2); // each label made a new revision, but brought no new class
  });

  it.each([[0, "b.png"], [2, "c.png"]])(
    "after adding as a class not shown, with %i arrow presses meanwhile, highlights %s", async (presses, then) => {
      let foxAdded = false;
      let release: () => void = () => undefined;
      const held = new Promise<void>((r) => { release = r; });
      serve(predictServer((c) => (c.method === "GET" && c.url === "/api/tasks/pets" && foxAdded ? json({ ...pets, classes: [...pets.classes, fox] }) : undefined),
        () => held));
      const { container } = render(<App />);
      await screen.findByText(/Drop images to classify/);
      await classify(container, ["fox.png", "b.png", "c.png", "d.png"]);
      await waitFor(() => { expect(taskLoads("pets")).toBe(2); });
      foxAdded = true; // added elsewhere since
      fireEvent.keyDown(document.body, { key: "Enter" });
      await waitFor(() => { expect(calls.some((c) => c.method === "POST" && c.url.endsWith("/examples"))).toBe(true); });
      expect(highlighted()).toBe("fox.png"); // checked with the server first: the highlight waits
      for (let i = 0; i < presses; i++) fireEvent.keyDown(document.body, { key: "ArrowDown" });
      await act(async () => { release(); await held; await new Promise((r) => setTimeout(r, 20)); });
      expect(highlighted()).toBe(then);
      expect(document.activeElement?.querySelector(".file")?.textContent).toBe(then);
    });
});
