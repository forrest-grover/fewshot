import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup } from "@testing-library/react";
import { ClassSelect, DropZone, ErrorBoundary } from "./ui";

afterEach(cleanup);

const options = () => Array.from(screen.getByRole<HTMLSelectElement>("combobox").options).map((o) => o.textContent);

describe("ClassSelect", () => {
  it("holds only the current class until used, then all of them", () => {
    const onPick = vi.fn();
    render(<ClassSelect value="dog" classes={["cat", "dog", "fox"]} aria-label="Move to class" onPick={onPick} />);
    expect(options()).toEqual(["dog"]);
    fireEvent.mouseDown(screen.getByRole("combobox"));
    expect(options()).toEqual(["cat", "dog", "fox"]);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "fox" } });
    expect(onPick).toHaveBeenCalledWith("fox");
  });

  it("numbers classes by their place, skipping one excluded, under a placeholder", () => {
    render(<ClassSelect classes={["cat", "dog", "fox"]} numbered exclude="dog" placeholder="Add as other…" aria-label="Add as" onPick={vi.fn()} />);
    expect(options()).toEqual(["Add as other…"]);
    fireEvent.focus(screen.getByRole("combobox"));
    expect(options()).toEqual(["Add as other…", "1 · cat", "3 · fox"]);
  });
});

describe("DropZone", () => {
  it("stays highlighted while a drag moves over its children", () => {
    render(<DropZone onFiles={vi.fn()}><span>inside</span></DropZone>);
    const zone = screen.getByRole("button");
    const files = { types: ["Files"] };
    fireEvent.dragOver(zone, { dataTransfer: files });
    expect(zone.className).toContain("over");
    // jsdom has no DragEvent, and a plain Event drops relatedTarget: use a MouseEvent.
    const leave = (to: Element) => { fireEvent(zone, new MouseEvent("dragleave", { bubbles: true, relatedTarget: to })); };
    leave(screen.getByText("inside")); // onto a child
    expect(zone.className).toContain("over");
    leave(document.body); // out of it
    expect(zone.className).not.toContain("over");
  });

  const entry = (name: string, readable: boolean) => ({
    isFile: true, isDirectory: false, name, fullPath: `/${name}`,
    file: (res: (f: File) => void, rej: (e: Error) => void) => {
      if (readable) res(new File(["x"], name, { type: "image/png" })); else rej(new Error("A requested file or directory could not be found"));
    },
  });
  const dropOn = (items: { webkitGetAsEntry: () => unknown }[]) => {
    fireEvent.drop(screen.getByRole("button"), { dataTransfer: { types: ["Files"], items, files: [] } });
  };

  it("keeps the files of a drop it could read, and says which it couldn't", async () => {
    const onFiles = vi.fn();
    render(<DropZone onFiles={onFiles} />);
    dropOn([entry("a.png", true), entry("b.png", false)].map((e) => ({ webkitGetAsEntry: () => e })));
    await waitFor(() => { expect(onFiles).toHaveBeenCalledTimes(1); });
    const [files, unreadable] = onFiles.mock.calls[0] as [File[], unknown];
    expect(files.map((f) => f.name)).toEqual(["a.png"]);
    expect(unreadable).toEqual([{ file: "b.png", error: "Couldn't read it: A requested file or directory could not be found" }]);
  });

  it("keeps what it read of a folder it couldn't read to the end", async () => {
    const onFiles = vi.fn();
    render(<DropZone onFiles={onFiles} />);
    let reads = 0;
    const folder = { isFile: false, isDirectory: true, name: "pics", fullPath: "/pics", createReader: () => ({
      readEntries: (res: (es: unknown[]) => void, rej: (e: Error) => void) => { if (reads++) rej(new Error("no permission")); else res([entry("pics/a.png", true)]); },
    }) };
    dropOn([{ webkitGetAsEntry: () => folder }]);
    await waitFor(() => { expect(onFiles).toHaveBeenCalledTimes(1); });
    const [files, unreadable] = onFiles.mock.calls[0] as [File[], unknown];
    expect(files.map((f) => f.name)).toEqual(["pics/a.png"]);
    expect(unreadable).toEqual([{ file: "pics/", error: "Couldn't read all of it: no permission" }]);
  });

  it("says nothing of files it couldn't read that it wouldn't take anyway", async () => {
    const onFiles = vi.fn();
    render(<DropZone onFiles={onFiles} />);
    dropOn([entry("a.png", true), entry(".DS_Store", false), entry("notes.txt", false), entry("b.jpg", false)]
      .map((e) => ({ webkitGetAsEntry: () => e })));
    await waitFor(() => { expect(onFiles).toHaveBeenCalledTimes(1); });
    const [, unreadable] = onFiles.mock.calls[0] as [File[], { file: string }[]];
    expect(unreadable.map((u) => u.file)).toEqual(["b.jpg"]);
  });

  it("says so when a drop can't be read at all", async () => {
    const onFiles = vi.fn();
    render(<DropZone onFiles={onFiles} />);
    dropOn([{ webkitGetAsEntry: () => { throw new Error("gone"); } }]);
    await waitFor(() => { expect(onFiles).toHaveBeenCalledWith([], [{ file: null, error: "Couldn't read the drop: gone" }]); });
  });
});

describe("ErrorBoundary", () => {
  it("says what went wrong, with a way to reload, rather than leave the page blank", () => {
    vi.spyOn(console, "error").mockImplementation(() => { /* React reports the error too */ });
    const Broken = () => { throw new RangeError("Maximum call stack size exceeded"); };
    render(<ErrorBoundary><Broken /></ErrorBoundary>);
    expect(screen.getByRole("alert").textContent).toContain("Maximum call stack size exceeded");
    expect(screen.getByRole("button", { name: "Reload" })).toBeDefined();
    vi.restoreAllMocks();
  });
});
