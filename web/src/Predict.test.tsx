import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type Prediction, type TaskDetail } from "./api";
import Predict from "./Predict";
import { usePredictResults } from "./predictResults";
import { taskDetail } from "./test-data";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const pets = taskDetail({ classes: [{ name: "cat", description: "", count: 1, reject_below: null }, { name: "dog", description: "", count: 1, reject_below: null }] });
const pred = (label: string): Prediction => ({
  label, labels: [label], top_label: label, confidence: 0.9, similarity: 0.8, rejected: false, error: null,
  scores: { [label]: 0.9 }, evidence: [],
});

/** The Predict tab with its results state held above it, as the App does; ``errors`` collects
 * what the error box would show. */
function Host({ task, errors, onState, setTask = vi.fn() }: {
  task: TaskDetail; errors: string[]; onState?: (s: ReturnType<typeof usePredictResults>) => void; setTask?: (t: TaskDetail) => void;
}) {
  const state = usePredictResults(task.name);
  onState?.(state);
  const run = <T,>(p: Promise<T>) => p.catch((e: unknown) => { errors.push(e instanceof Error ? e.message : String(e)); return undefined; });
  return <Predict task={task} setTask={setTask} run={run} state={state} urlFetch limits={{ files: 1, bytes: 1 << 20 }} />;
}
/** Host, showing the task that Predict sets unless older than the one shown (as the App does). */
function Shown({ task: first, errors }: { task: TaskDetail; errors: string[] }) {
  const [task, setTask] = useState(first);
  return <Host task={task} errors={errors} setTask={(t) => { setTask((cur) => (cur.revision > t.revision ? cur : t)); }} />;
}
const classify = async (urls: string[]) => {
  fireEvent.change(screen.getByRole("textbox", { name: "Image URLs to classify" }), { target: { value: urls.join(" ") } });
  fireEvent.click(screen.getByRole("button", { name: "Classify URLs" }));
  await screen.findAllByText(/^https:/);
};
const blue = { name: "blue", description: "", count: 1, reject_below: null };

describe("Predict", () => {
  it("shows a URL's host instead of loading the remote image, and says why Add as added nothing", async () => {
    vi.spyOn(api, "predictUrls").mockResolvedValue([pred("cat")]);
    const add = vi.spyOn(api, "addExampleUrls").mockResolvedValue({ added: [], unchanged: [], created_classes: [], errors: [{ file: "https://example.com/c.jpg", error: "timed out" }], task: pets, moved: [] });
    const errors: string[] = [];
    const { container } = render(<Host task={pets} errors={errors} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Image URLs to classify" }), { target: { value: "https://example.com/c.jpg" } });
    fireEvent.click(screen.getByRole("button", { name: "Classify URLs" }));
    // The page's content policy blocks images from other sites: none is asked for.
    expect(await screen.findByRole("img", { name: "https://example.com/c.jpg" })).toBeDefined();
    expect(screen.getByText("example.com")).toBeDefined();
    expect([...container.querySelectorAll("img")].map((i) => i.getAttribute("src"))).toEqual([]);
    fireEvent.click(screen.getByRole("button", { name: "Add as cat" }));
    await waitFor(() => { expect(errors).toEqual(["Not added: timed out"]); });
    expect(add).toHaveBeenCalledWith("pets", "cat", ["https://example.com/c.jpg"]);
  });

  it("doesn't add a result as its prediction once that class is deleted, which would make it again", async () => {
    vi.spyOn(api, "predictUrls").mockResolvedValue([pred("cat")]);
    const add = vi.spyOn(api, "addExampleUrls");
    const errors: string[] = [];
    const { rerender } = render(<Host task={pets} errors={errors} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Image URLs to classify" }), { target: { value: "https://example.com/c.jpg" } });
    fireEvent.click(screen.getByRole("button", { name: "Classify URLs" }));
    await screen.findByRole("button", { name: "Add as cat" });
    const gone = { ...pets, classes: pets.classes.slice(1) };
    vi.spyOn(api, "task").mockResolvedValue(gone);
    rerender(<Host task={gone} errors={errors} />); // cat deleted (or renamed) here
    expect(screen.queryByRole("button", { name: "Add as cat" })).toBeNull();
    fireEvent.keyDown(document.body, { key: "Enter" });
    // Not "add the class again": had it been renamed, that would make a second one.
    await waitFor(() => { expect(errors).toEqual(["There is no class “cat” any more: it was deleted or renamed elsewhere. Pick a class to add it as."]); });
    expect(add).not.toHaveBeenCalled();
  });

  it("offers a class added elsewhere that a prediction names, once the task is fetched again", async () => {
    vi.spyOn(api, "predictUrls").mockResolvedValue([pred("blue")]);
    const fetched = vi.spyOn(api, "task").mockResolvedValue({ ...pets, classes: [...pets.classes, blue] });
    const add = vi.spyOn(api, "addExampleUrls").mockResolvedValue({ added: [{ id: "n1" }], unchanged: [], created_classes: [], errors: [], task: pets, moved: [] } as unknown as Awaited<ReturnType<typeof api.addExampleUrls>>);
    render(<Shown task={pets} errors={[]} />);
    await classify(["https://example.com/b.jpg"]);
    fireEvent.click(await screen.findByRole("button", { name: "Add as blue" }));
    await waitFor(() => { expect(add).toHaveBeenCalledWith("pets", "blue", ["https://example.com/b.jpg"]); });
    expect(fetched).toHaveBeenCalledTimes(1);
  });

  it("Enter adds as a class not shown that the server has, and moves on; one it hasn't is refused, and the highlight stays", async () => {
    vi.spyOn(api, "predictUrls").mockResolvedValue([pred("blue"), pred("red"), pred("cat")]);
    const withBlue = { ...pets, classes: [...pets.classes, blue] };
    // Blue is added elsewhere after the check made when the results show, before Enter.
    vi.spyOn(api, "task").mockResolvedValueOnce(pets).mockResolvedValue(withBlue);
    const added = { ...withBlue, revision: 4, examples: [{ id: "n1", label: "blue" }] as TaskDetail["examples"] };
    const add = vi.spyOn(api, "addExampleUrls").mockResolvedValue({ added: [{ id: "n1" }], unchanged: [], created_classes: [], errors: [], task: added, moved: [] } as unknown as Awaited<ReturnType<typeof api.addExampleUrls>>);
    const errors: string[] = [];
    const { container } = render(<Shown task={pets} errors={errors} />);
    await classify(["https://example.com/b.jpg", "https://example.com/r.jpg", "https://example.com/c.jpg"]);
    const current = () => container.querySelector(".result.current .file")?.textContent;
    await waitFor(() => { expect(api.task).toHaveBeenCalledTimes(1); });
    expect(screen.queryByRole("button", { name: "Add as blue" })).toBeNull();
    expect(current()).toBe("https://example.com/b.jpg");
    fireEvent.keyDown(document.body, { key: "Enter" });
    await waitFor(() => { expect(current()).toBe("https://example.com/r.jpg"); });
    expect(add).toHaveBeenCalledWith("pets", "blue", ["https://example.com/b.jpg"]);
    await screen.findByText("Added as blue");
    fireEvent.keyDown(document.body, { key: "Enter" });
    await waitFor(() => { expect(errors).toEqual(["There is no class “red” any more: it was deleted or renamed elsewhere. Pick a class to add it as."]); });
    expect(current()).toBe("https://example.com/r.jpg");
    expect(add).toHaveBeenCalledTimes(1);
  });

  it.each([
    [[], true, "Add a class on the Examples tab first."],
    [[{ name: "cat", description: "", count: 0, reject_below: null }], true, "Add images or a description to a class on the Examples tab first."],
    [[{ name: "cat", description: "a cat", count: 0, reject_below: null }], false, "Add images to a class on the Examples tab first."],
  ])("can't classify while no class has examples (or a description the model reads): %j", (classes, supportsText, hint) => {
    render(<Host task={taskDetail({ classes, supports_text: supportsText })} errors={[]} />);
    expect(screen.getByText(hint)).toBeDefined();
    expect(screen.getByRole("button", { name: /Drop images to classify/ }).getAttribute("aria-disabled")).toBe("true");
  });

  it("can classify with a class described for a model that reads text, though no class has examples", () => {
    render(<Host task={taskDetail({ classes: [{ name: "cat", description: "a cat", count: 0, reject_below: null }] })} errors={[]} />);
    expect(screen.queryByText(/on the Examples tab first/)).toBeNull();
    expect(screen.getByRole("button", { name: /Drop images to classify/ }).getAttribute("aria-disabled")).toBe("false");
  });

  it("says which files of a drop it couldn't read, and classifies the rest", async () => {
    const predict = vi.spyOn(api, "predict").mockImplementation((_n, fs) => Promise.resolve(fs.map(() => pred("cat"))));
    URL.createObjectURL = () => "blob:x";
    URL.revokeObjectURL = () => { /* nothing to release */ };
    const errors: string[] = [];
    render(<Host task={pets} errors={errors} />);
    const ok = { isFile: true, isDirectory: false, name: "a.png", fullPath: "/a.png", file: (res: (f: File) => void) => { res(new File(["x"], "a.png", { type: "image/png" })); } };
    const bad = { isFile: true, isDirectory: false, name: "b.png", fullPath: "/b.png", file: (_r: unknown, rej: (e: Error) => void) => { rej(new Error("gone")); } };
    fireEvent.drop(screen.getByRole("button", { name: /Drop images to classify/ }),
      { dataTransfer: { types: ["Files"], items: [ok, bad].map((e) => ({ webkitGetAsEntry: () => e })), files: [] } });
    await waitFor(() => { expect(predict).toHaveBeenCalledTimes(1); });
    expect(errors).toEqual(["Skipped: b.png: Couldn't read it: gone"]);
  });

  it("sends a classification's later batches to the task's new name after a rename", async () => {
    const releases: (() => void)[] = [];
    const predict = vi.spyOn(api, "predict").mockImplementation((_n, fs) => new Promise((res) => {
      releases.push(() => { res(fs.map(() => pred("cat"))); });
    }));
    let blobs = 0; // jsdom has no object URLs
    URL.createObjectURL = () => `blob:${String(++blobs)}`;
    URL.revokeObjectURL = () => { /* nothing to release */ };
    const errors: string[] = [];
    let state: ReturnType<typeof usePredictResults> | null = null;
    const { container, rerender } = render(<Host task={pets} errors={errors} onState={(s) => { state = s; }} />);
    const input = container.querySelector<HTMLInputElement>("input[type=file]");
    if (!input) throw new Error("no file input");
    const files = ["a", "b", "c"].map((n) => new File(["x"], `${n}.png`, { type: "image/png" }));
    fireEvent.change(input, { target: { files } });
    await waitFor(() => { expect(predict).toHaveBeenCalledTimes(1); });
    act(() => { state?.rename("cats"); }); // Settings renamed the task; the route follows later
    act(() => { releases[0](); });
    await waitFor(() => { expect(predict).toHaveBeenCalledTimes(2); });
    rerender(<Host task={{ ...pets, name: "cats" }} errors={errors} onState={(s) => { state = s; }} />);
    act(() => { releases[1](); });
    await waitFor(() => { expect(predict).toHaveBeenCalledTimes(3); });
    act(() => { releases[2](); });
    expect(predict.mock.calls.map((c) => c[0])).toEqual(["pets", "cats", "cats"]);
    await waitFor(() => { expect(screen.getAllByText(/^[abc]\.png$/)).toHaveLength(3); }); // every result landed
    expect(errors).toEqual([]);
  });
});
