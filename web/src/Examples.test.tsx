import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, HttpError, type Example, type TaskDetail } from "./api";
import { skipLine } from "./files";
import { isAbort } from "./upload";
import Examples from "./Examples";
import TagEditor from "./TagEditor";
import { idleUploads, taskDetail } from "./test-data";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const example = (id: string, label: string, over: Partial<Example> = {}): Example => ({
  id, label, added: "2026-01-01T00:00:00", file: `${id}.jpg`, note: "", source: `${id}.jpg`, tags: [], ...over,
});
/** The task as a fresh response would bring it: new objects throughout. */
const pets = (rev: number, tags: string[] = []): TaskDetail => taskDetail({
  revision: rev,
  classes: [{ name: "cat", description: "", count: 2, reject_below: null }, { name: "dog", description: "", count: 1, reject_below: null }],
  examples: [example("a", "cat", { tags }), example("b", "cat"), example("c", "dog")],
});

describe("Examples while changing", () => {
  it("can't rename or delete a class whose upload is running, which would bring the old name back", () => {
    const uploads = idleUploads({ cat: { skipped: [], progress: { done: 0, total: 300, cancel: vi.fn() } } });
    render(<Examples task={pets(1)} setTask={vi.fn()} run={(p) => p} uploads={uploads} />);
    const [catRename, dogRename] = screen.getAllByRole("button", { name: "Rename" });
    const [catDelete, dogDelete] = screen.getAllByRole("button", { name: "Delete" });
    expect([catRename, catDelete].map((b) => (b as HTMLButtonElement).disabled)).toEqual([true, true]);
    expect([dogRename, dogDelete].map((b) => (b as HTMLButtonElement).disabled)).toEqual([false, false]);
  });

  it("in the viewer, deletes once for a double or held Delete, while the first is unanswered", async () => {
    let answer: (t: TaskDetail) => void = () => { /* set below */ };
    const del = vi.spyOn(api, "deleteExample").mockImplementation(() => new Promise((res) => { answer = res; }));
    const relabel = vi.spyOn(api, "relabel").mockResolvedValue(pets(2));
    render(<Examples task={pets(1)} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByAltText("a.jpg"));
    await screen.findByRole("dialog");
    fireEvent.keyDown(window, { key: "Delete" });
    fireEvent.keyDown(window, { key: "Delete" }); // pressed again before the answer
    fireEvent.keyDown(window, { key: "Delete", repeat: true }); // held
    fireEvent.keyDown(window, { key: "2", repeat: true });
    expect(del.mock.calls).toEqual([["pets", "a"]]);
    expect(relabel).not.toHaveBeenCalled();
    await act(async () => { answer(pets(2)); await Promise.resolve(); });
    fireEvent.keyDown(window, { key: "Delete" }); // answered: a new press acts again
    expect(del).toHaveBeenCalledTimes(2);
    fireEvent.keyDown(window, { key: "2" }); // nor another change to it while that is unanswered
    expect(relabel).not.toHaveBeenCalled();
    await act(async () => { answer(pets(3)); await Promise.resolve(); });
    fireEvent.keyDown(window, { key: "2" });
    expect(relabel).toHaveBeenCalledTimes(1);
  });
});

describe("Examples new classes", () => {
  const nearMiss = () => new HttpError(422, "No class 'cot' in pets; did you mean 'cat'? Send new_class=true to create it",
    "CLASS_NAME_NEAR_MISS", [], ["cat"]);
  const addCot = () => {
    fireEvent.change(screen.getByPlaceholderText("New class name"), { target: { value: "cot" } });
    fireEvent.click(screen.getByRole("button", { name: "Add class" }));
  };

  it("asks before adding one whose name is close to an existing class's, and adds it if told to", async () => {
    const add = vi.spyOn(api, "addClass").mockRejectedValueOnce(nearMiss()).mockResolvedValueOnce(pets(2));
    const ask = vi.spyOn(window, "confirm").mockReturnValue(true);
    const errors: unknown[] = [];
    const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e); return undefined; });
    const setTask = vi.fn();
    render(<Examples task={pets(1)} setTask={setTask} run={run} uploads={idleUploads()} />);
    addCot();
    await waitFor(() => { expect(setTask).toHaveBeenCalledWith(pets(2)); });
    expect(ask).toHaveBeenCalledWith("Did you mean “cat”? Create “cot” anyway?");
    expect(add.mock.calls).toEqual([["pets", "cot"], ["pets", "cot", undefined, true]]);
    expect(errors).toEqual([]);
    expect(screen.getByPlaceholderText<HTMLInputElement>("New class name").value).toBe("");
  });

  it("says a class is already there rather than send it (which could change it) and clear the name", async () => {
    const add = vi.spyOn(api, "addClass");
    const load = vi.spyOn(api, "task").mockResolvedValue(pets(1)); // still there
    const errors: unknown[] = [];
    const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e); return undefined; });
    render(<Examples task={pets(1)} setTask={vi.fn()} run={run} uploads={idleUploads()} />);
    fireEvent.change(screen.getByPlaceholderText("New class name"), { target: { value: " cat " } });
    fireEvent.click(screen.getByRole("button", { name: "Add class" }));
    await waitFor(() => { expect(errors).toHaveLength(1); });
    expect((errors[0] as Error).message).toBe("Class “cat” already exists.");
    expect(add).not.toHaveBeenCalled();
    expect(screen.getByPlaceholderText<HTMLInputElement>("New class name").value).toBe(" cat ");
    expect(load).toHaveBeenCalledWith("pets");
  });

  it("adds a class shown that the task, fetched again, no longer has (deleted elsewhere)", async () => {
    const gone = { ...pets(2), classes: pets(2).classes.slice(1) };
    vi.spyOn(api, "task").mockResolvedValue(gone);
    const add = vi.spyOn(api, "addClass").mockResolvedValue(pets(3));
    const setTask = vi.fn();
    render(<Examples task={pets(1)} setTask={setTask} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.change(screen.getByPlaceholderText("New class name"), { target: { value: "cat" } });
    fireEvent.click(screen.getByRole("button", { name: "Add class" }));
    await waitFor(() => { expect(setTask).toHaveBeenCalledWith(pets(3)); });
    expect(setTask.mock.calls[0]).toEqual([gone]);
    expect(add.mock.calls).toEqual([["pets", "cat"]]);
  });

  it("adds nothing if the task can't be fetched again to check a class shown is still there", async () => {
    vi.spyOn(api, "task").mockRejectedValue(new Error("offline"));
    const add = vi.spyOn(api, "addClass");
    const errors: unknown[] = [];
    const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e); return undefined; });
    render(<Examples task={pets(1)} setTask={vi.fn()} run={run} uploads={idleUploads()} />);
    fireEvent.change(screen.getByPlaceholderText("New class name"), { target: { value: "cat" } });
    fireEvent.click(screen.getByRole("button", { name: "Add class" }));
    await waitFor(() => { expect(errors).toHaveLength(1); });
    expect((errors[0] as Error).message).toBe("offline");
    expect(add).not.toHaveBeenCalled();
  });

  it("asks once about a near miss submitted twice before the answer", async () => {
    let refuse: (e: unknown) => void = () => { /* set below */ };
    const add = vi.spyOn(api, "addClass").mockImplementationOnce(() => new Promise((_res, rej) => { refuse = rej; }))
      .mockResolvedValueOnce(pets(2));
    const ask = vi.spyOn(window, "confirm").mockReturnValue(true);
    const setTask = vi.fn();
    render(<Examples task={pets(1)} setTask={setTask} run={(p) => p} uploads={idleUploads()} />);
    addCot();
    fireEvent.click(screen.getByRole("button", { name: "Add class" })); // Enter again, before the answer
    await act(async () => { refuse(nearMiss()); await Promise.resolve(); });
    await waitFor(() => { expect(setTask).toHaveBeenCalledWith(pets(2)); });
    expect(ask).toHaveBeenCalledTimes(1);
    expect(add).toHaveBeenCalledTimes(2); // the first, and its override
  });

  it("keeps the name typed, to correct, if the user meant the existing class", async () => {
    const add = vi.spyOn(api, "addClass").mockRejectedValueOnce(nearMiss());
    vi.spyOn(window, "confirm").mockReturnValue(false);
    const errors: unknown[] = [];
    const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e); return undefined; });
    render(<Examples task={pets(1)} setTask={vi.fn()} run={run} uploads={idleUploads()} />);
    addCot();
    await waitFor(() => { expect(errors).toHaveLength(1); });
    expect(isAbort(errors[0])).toBe(true); // which the App doesn't show
    expect(add).toHaveBeenCalledTimes(1);
    expect(screen.getByPlaceholderText<HTMLInputElement>("New class name").value).toBe("cot");
  });
});

describe("Examples drops", () => {
  it("upload what of a dropped folder could be read, and list what couldn't as skipped", async () => {
    const uploads = idleUploads();
    const start = vi.spyOn(uploads, "start");
    render(<Examples task={pets(1)} setTask={vi.fn()} run={(p) => p} uploads={uploads} />);
    const ok = { isFile: true, isDirectory: false, name: "a.png", fullPath: "/pics/a.png",
      file: (res: (f: File) => void) => { res(new File(["x"], "a.png", { type: "image/png" })); } };
    const bad = { isFile: true, isDirectory: false, name: "b.png", fullPath: "/pics/b.png",
      file: (_res: unknown, rej: (e: Error) => void) => { rej(new DOMException("Not found", "NotFoundError")); } };
    let read = 0;
    const folder = { isFile: false, isDirectory: true, name: "pics", fullPath: "/pics",
      createReader: () => ({ readEntries: (res: (es: unknown[]) => void) => { res(read++ ? [] : [ok, bad]); } }) };
    const card = screen.getByRole("heading", { name: "cat" }).closest("section") ?? document.body;
    fireEvent.drop(card, { dataTransfer: { types: ["Files"], items: [{ webkitGetAsEntry: () => folder }], files: [], getData: () => "" } });
    await waitFor(() => { expect(start).toHaveBeenCalledTimes(1); });
    const [slot, files, , unreadable] = start.mock.calls[0];
    expect([slot, files.map((f) => f.name), unreadable]).toEqual(["cat", ["a.png"], [{ file: "pics/b.png", error: "Couldn't read it: Not found" }]]);
  });

  it("list at most 20 of a big drop's skipped files, and count the rest", () => {
    const skipped = Array.from({ length: 25 }, (_, i) => ({ file: `${String(i)}.png`, error: "unreadable" }));
    render(<Examples task={pets(1)} setTask={vi.fn()} run={(p) => p} uploads={idleUploads({ cat: { skipped } })} />);
    const items = screen.getByText(/Skipped 25 files/).querySelectorAll("li");
    expect(items).toHaveLength(21);
    expect(items[20].textContent).toBe("and 5 more");
    expect(skipLine(skipped)).toMatch(/^0\.png: unreadable; .*19\.png: unreadable; and 5 more$/);
    expect(skipLine(skipped.slice(0, 2))).toBe("0.png: unreadable; 1.png: unreadable");
  });

  it("say so when a drop can't be read at all", async () => {
    const uploads = idleUploads();
    const start = vi.spyOn(uploads, "start");
    render(<Examples task={pets(1)} setTask={vi.fn()} run={(p) => p} uploads={uploads} />);
    const card = screen.getByRole("heading", { name: "dog" }).closest("section") ?? document.body;
    const items = [{ webkitGetAsEntry: () => { throw new Error("gone"); } }];
    fireEvent.drop(card, { dataTransfer: { types: ["Files"], items, files: [], getData: () => "" } });
    await waitFor(() => { expect(start).toHaveBeenCalledTimes(1); });
    expect(start.mock.calls[0][3]).toEqual([{ file: null, error: "Couldn't read the drop: gone" }]);
  });
});

describe("Examples thumbnails", () => {
  it("re-render only when what they show changes, not on every response", () => {
    const urls = vi.spyOn(api, "imageUrl");
    const uploads = idleUploads();
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads };
    const { rerender } = render(<Examples task={pets(1)} {...props} />);
    expect(urls).toHaveBeenCalledTimes(3);
    rerender(<Examples task={pets(2)} {...props} />); // say, after an unrelated change
    expect(urls).toHaveBeenCalledTimes(3);
    rerender(<Examples task={pets(3, ["blurry"])} {...props} />);
    expect(urls).toHaveBeenCalledTimes(4); // only the tagged one
    expect(urls).toHaveBeenLastCalledWith("pets", "a", expect.any(Number));
  });

  it("open in the viewer after a response brought new objects for the same examples", async () => {
    const props = { setTask: vi.fn(), run: <T,>(p: Promise<T>) => p, uploads: idleUploads() };
    const { rerender } = render(<Examples task={pets(1)} {...props} />);
    rerender(<Examples task={pets(2)} {...props} />); // say, after an undo: the thumbnails keep the old objects
    fireEvent.click(screen.getByAltText("b.jpg"));
    expect((await screen.findByRole("dialog")).textContent).toContain("2 / 2");
  });
});

describe("Examples' tag editor", () => {
  it("for several, removes only tags marked for removal of those there on opening, not one added elsewhere since", () => {
    const onSave = vi.fn();
    const { rerender } = render(<TagEditor title="Tags" allTags={[]} tags={["x", "z"]} onSave={onSave} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Remove tag z" }));
    rerender(<TagEditor title="Tags" allTags={[]} tags={["x", "y", "z"]} onSave={onSave} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(onSave).toHaveBeenCalledWith({ add: [], remove: ["z"] });
  });

  it("for several, keeps a tag marked for removal and then added back", () => {
    const onSave = vi.fn();
    render(<TagEditor title="Tags" allTags={[]} tags={["x", "z"]} onSave={onSave} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Remove tag z" }));
    const input = screen.getByPlaceholderText(/Enter to add/);
    fireEvent.change(input, { target: { value: "z" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.queryByRole("button", { name: "Keep tag z" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(onSave).toHaveBeenCalledWith({ add: ["z"], remove: [] });
  });
});

describe("Examples paste", () => {
  const paste = () => {
    const e = new Event("paste", { bubbles: true, cancelable: true });
    Object.defineProperty(e, "clipboardData", { value: { files: [new File(["x"], "image.png", { type: "image/png" })] } });
    window.dispatchEvent(e);
  };

  it("takes no pasted images behind a dialog", async () => {
    const errors: unknown[] = [];
    const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e); return undefined; });
    render(<Examples task={pets(1)} setTask={vi.fn()} run={run} uploads={idleUploads()} />);
    const dialog = document.body.appendChild(document.createElement("div"));
    dialog.setAttribute("aria-modal", "true");
    paste();
    await Promise.resolve();
    expect(errors).toEqual([]);
    dialog.remove();
    paste(); // with two classes and none pointed at: says to point at one
    await waitFor(() => { expect(errors).toEqual([new Error("Point at a class to paste into it.")]); });
  });
});
