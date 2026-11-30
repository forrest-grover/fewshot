import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, type Example, type ModelInfo, type TaskDetail } from "./api";
import Compare from "./Compare";
import Examples from "./Examples";
import { isMedia, prepareFor } from "./files";
import { things } from "./format";
import Inbox from "./Inbox";
import Lightbox from "./Lightbox";
import Predict from "./Predict";
import { usePredictResults } from "./predictResults";
import Settings from "./Settings";
import { idleUploads, taskDetail } from "./test-data";
import { DropZone } from "./ui";

afterEach(() => { cleanup(); vi.restoreAllMocks(); });

const clip = (id: string, label: string): Example => ({
  id, label, added: "2026-01-01T00:00:00", file: `${id}.wav`, note: "", source: `${id}.wav`, tags: [],
});
const sounds = (over: Partial<TaskDetail> = {}): TaskDetail => taskDetail({
  name: "sounds", embedder: "clap:laion/larger_clap_general", media: "audio",
  classes: [{ name: "dog", description: "", count: 1, reject_below: null }, { name: "rain", description: "", count: 1, reject_below: null }],
  examples: [clip("a", "dog"), clip("b", "rain")], ...over,
});
const models: ModelInfo = {
  classifiers: ["gda"],
  embedders: [
    { spec: "openclip:ViT-B-32@openai", label: "CLIP", supports_text: true, notes: "", media: "image" },
    { spec: "clap:laion/larger_clap_general", label: "CLAP", supports_text: true, notes: "", media: "audio" },
    { spec: "whisper:openai/whisper-small", label: "Whisper", supports_text: false, notes: "", media: "audio" },
  ],
};
const wav = (name: string) => new File(["RIFF"], name, { type: "audio/wav" });
const png = (name: string) => new File(["x"], name, { type: "image/png" });

describe("audio files", () => {
  it("are told apart from images by type or extension, and sent as they are", async () => {
    expect([wav("a.wav"), new File(["x"], "b.OGG"), new File(["x"], "c.webm", { type: "video/webm" }), png("d.png")]
      .map((f) => isMedia(f, "audio"))).toEqual([true, true, true, false]);
    expect(isMedia(png("d.png"), "image")).toBe(true);
    const fs = [wav("a.wav")];
    expect(await prepareFor("audio")(fs)).toBe(fs);
    expect([things("audio"), things("audio", 1), things("image", 3)]).toEqual(["audio files", "1 audio file", "3 images"]);
  });

  it("are what an audio drop zone takes and offers to choose", () => {
    const onFiles = vi.fn();
    const { container } = render(<DropZone media="audio" onFiles={onFiles} />);
    expect(screen.getByText("Drop audio files or folders here, or click to choose")).toBeTruthy();
    const input = container.querySelector<HTMLInputElement>("input[type=file]");
    if (!input) throw new Error("no file input");
    expect(input.accept).toContain("audio/*");
    fireEvent.change(input, { target: { files: [png("x.png"), wav("y.wav")] } });
    expect(onFiles).toHaveBeenCalledWith([expect.objectContaining({ name: "y.wav" })], []);
  });
});

describe("the Examples tab's view", () => {
  afterEach(() => { localStorage.clear(); });
  const pressed = (name: string) => screen.getByRole("button", { name }).getAttribute("aria-pressed");

  it("lists sounds as files by default, and in the grid shows each as its spectrogram", () => {
    const { container, unmount } = render(<Examples task={sounds()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect([pressed("List"), pressed("Grid")]).toEqual(["true", "false"]);
    expect(container.querySelector(".thumbs.list")).toBeTruthy();
    expect(screen.getByRole("button", { name: "a.wav" }).className).toBe("file-name");
    fireEvent.click(screen.getByRole("button", { name: "Grid" }));
    expect(container.querySelector(".thumbs.grid")).toBeTruthy();
    const tile = screen.getByRole("button", { name: "a.wav" });
    expect(tile.querySelector("img")?.getAttribute("src")).toBe(api.spectrogramUrl("sounds", "a", 240));
    expect(within(tile).getByRole("button", { name: "Play a.wav" })).toBeTruthy();
    unmount();
    render(<Examples task={sounds()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(pressed("Grid")).toBe("true"); // remembered for the task
  });

  it("shows images as a grid by default, which can be a list of files", () => {
    const pics = sounds({ name: "pics", media: "image" });
    const { container } = render(<Examples task={pics} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(pressed("Grid")).toBe("true");
    expect(screen.getByAltText("a.wav")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "List" }));
    expect(container.querySelector(".thumbs.list .thumb img")?.getAttribute("src")).toBe(api.imageUrl("pics", "a", 240));
    fireEvent.click(screen.getByRole("button", { name: "a.wav" }));
    expect(screen.getByRole("dialog")).toBeTruthy();
  });

  it("falls back to the default when storage fails", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("private"); });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("private"); });
    render(<Examples task={sounds()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    fireEvent.click(screen.getByRole("button", { name: "Grid" }));
    expect(pressed("Grid")).toBe("true");
  });
});

describe("an audio task", () => {
  it("shows its examples as players, played one at a time, and opens them in a player", async () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    const { container } = render(<Examples task={sounds()} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(container.querySelector(".thumb img")).toBeNull();
    expect(screen.getAllByText("Add audio files")).toHaveLength(2);
    const audios = container.querySelectorAll("audio");
    expect([...audios].map((a) => a.getAttribute("src"))).toEqual([api.imageUrl("sounds", "a"), api.imageUrl("sounds", "b")]);
    fireEvent.click(screen.getByRole("button", { name: "Play a.wav" }));
    expect(play).toHaveBeenCalledTimes(1);
    fireEvent.play(audios[0]);
    expect(screen.getByRole("button", { name: "Pause a.wav" })).toBeTruthy();
    expect(pause).toHaveBeenCalled(); // the other clip, so two never play at once
    Object.defineProperty(audios[0], "paused", { configurable: true, value: false });
    fireEvent.click(screen.getByRole("button", { name: "Pause a.wav" }));
    fireEvent.pause(audios[0]);
    expect(screen.getByRole("button", { name: "Play a.wav" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "a.wav" })); // the tile around the button
    const dialog = await screen.findByRole("dialog");
    const player = dialog.querySelector("audio");
    // Played from its spectrogram's own controls.
    expect([player?.getAttribute("src"), player?.hasAttribute("controls")]).toEqual([api.imageUrl("sounds", "a"), false]);
    expect(within(dialog).getByRole("button", { name: "Play" })).toBeTruthy();
  });

  it("plays and pauses in the viewer with Space", () => {
    const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
    const { container } = render(<Lightbox items={[{ url: "/a.wav", title: "a", audio: true }]} index={0} onIndex={vi.fn()} onClose={vi.fn()} />);
    const player = container.querySelector("audio");
    if (!player) throw new Error("no player");
    Object.defineProperty(player, "paused", { configurable: true, value: true });
    fireEvent.keyDown(window, { key: " " });
    Object.defineProperty(player, "paused", { configurable: true, value: false });
    fireEvent.keyDown(window, { key: " " });
    expect([play.mock.calls.length, pause.mock.calls.length]).toEqual([1, 1]);
  });

  it("lists inbox audio as players", async () => {
    vi.spyOn(api, "inbox").mockResolvedValue({ items: [{ id: "i1", file: "i1.wav", source: "street.wav", added: "", prediction: null }], total: 1, offset: 0 });
    const { container } = render(<Inbox task={sounds({ inbox_count: 1 })} setTask={vi.fn()} run={(p) => p} uploads={idleUploads()} />);
    expect(await screen.findByRole("button", { name: "Play street.wav" })).toBeTruthy();
    expect(container.querySelector(".inbox-img")).toBeNull();
    expect(screen.getByText("Drop unlabelled audio files, or click to choose")).toBeTruthy();
  });

  it("classifies dropped audio unshrunk, shows a player, and plays the evidence", async () => {
    const sent: File[][] = [];
    vi.spyOn(api, "predict").mockImplementation((_n, fs) => {
      sent.push(fs);
      return Promise.resolve(fs.map(() => ({ label: "dog", labels: ["dog"], top_label: "dog", confidence: 0.9, similarity: 0.8,
        rejected: false, error: null, scores: { dog: 0.9 }, evidence: [{ id: "a", label: "dog", similarity: 0.9 }] })));
    });
    URL.createObjectURL = vi.fn(() => "blob:x");
    URL.revokeObjectURL = vi.fn();
    function Host() {
      const state = usePredictResults("sounds");
      return <Predict task={sounds()} setTask={vi.fn()} run={(p) => p} state={state} urlFetch limits={{ files: 10, bytes: 1 << 20 }} />;
    }
    const { container } = render(<Host />);
    expect(screen.getByPlaceholderText("Audio URLs")).toBeTruthy();
    const input = container.querySelector<HTMLInputElement>("input[type=file]");
    if (!input) throw new Error("no file input");
    const f = wav("bark.wav");
    fireEvent.change(input, { target: { files: [f] } });
    await waitFor(() => { expect(sent).toHaveLength(1); });
    expect(sent[0][0]).toBe(f);
    expect(await screen.findByRole("button", { name: "Play bark.wav" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Play dog example" })).toBeTruthy();
  });

  it("offers only audio embedders once it holds files, and no mirror-image setting", () => {
    const { container } = render(<Settings task={sounds()} models={models} setTask={vi.fn()} run={(p) => p}
      onDeleted={vi.fn()} onRenamed={vi.fn()} onDuplicated={vi.fn()} />);
    const options = [...container.querySelectorAll("optgroup")].map((g) => [g.label, [...g.querySelectorAll("option")].map((o) => o.value)]);
    expect(options).toEqual([["Audio", ["clap:laion/larger_clap_general", "whisper:openai/whisper-small"]]]);
    expect(screen.queryByText("Average each image with its mirror image")).toBeNull();
  });

  it("turns mirror images off when an empty image task switches to an audio embedder", async () => {
    const update = vi.spyOn(api, "updateTask").mockResolvedValue(sounds());
    render(<Settings task={taskDetail({ flip: true })} models={models} setTask={vi.fn()} run={(p) => p}
      onDeleted={vi.fn()} onRenamed={vi.fn()} onDuplicated={vi.fn()} />);
    expect(screen.getByText("Average each image with its mirror image")).toBeTruthy();
    fireEvent.change(screen.getAllByRole("combobox")[0], { target: { value: "whisper:openai/whisper-small" } });
    expect(screen.queryByText("Average each image with its mirror image")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() => { expect(update).toHaveBeenCalled(); });
    expect(update.mock.calls[0][1]).toMatchObject({ embedder: "whisper:openai/whisper-small", flip: false });
  });

  it.each(["whisper:openai/whisper-tiny", "clap:laion/clap-htsat-unfused"])(
    "takes a custom spec of an audio backend (%s) for audio: mirror images off", async (spec) => {
      const update = vi.spyOn(api, "updateTask").mockResolvedValue(sounds());
      render(<Settings task={taskDetail({ flip: true })} models={models} setTask={vi.fn()} run={(p) => p}
        onDeleted={vi.fn()} onRenamed={vi.fn()} onDuplicated={vi.fn()} />);
      fireEvent.change(screen.getAllByRole("combobox")[0], { target: { value: "__custom" } });
      fireEvent.change(screen.getByPlaceholderText(/openclip:ViT-B-16/), { target: { value: spec } });
      expect(screen.queryByText("Average each image with its mirror image")).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Save settings" }));
      await waitFor(() => { expect(update).toHaveBeenCalled(); });
      expect(update.mock.calls[0][1]).toMatchObject({ embedder: spec, flip: false });
    });

  it("compares only with other audio models", () => {
    render(<Compare task={sounds()} models={models} setTask={vi.fn()} run={(p) => p} state={null} setState={vi.fn()} />);
    expect(screen.getByLabelText("Whisper")).toBeTruthy();
    expect(screen.queryByLabelText("CLIP")).toBeNull();
  });
});
