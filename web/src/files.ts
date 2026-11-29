import { useEffect, useRef } from "react";
import { shrinkImages } from "./images";
import { typingAt } from "./keys";

// Image (or audio) files from drops (with folders) and pastes, and thumbnails dragged between classes.

/** What a task holds: images, or audio files (its embedder's kind; see the API's ``media``). */
export type Media = "image" | "audio";

const IMAGE_RE = /\.(jpe?g|png|webp|bmp|gif|tiff?)$/i;
const AUDIO_RE = /\.(wav|flac|mp3|ogg|oga|opus|m4a|aac|webm|aiff?)$/i;

/** The file picker's ``accept`` for each kind. WebM and Ogg files may be typed as video. */
export const ACCEPT: Record<Media, string> = {
  image: "image/*",
  audio: "audio/*,.wav,.flac,.mp3,.ogg,.oga,.opus,.m4a,.aac,.webm,.aiff,.aif",
};

/** Drag type carrying example ids (JSON array) when a thumbnail is dragged to another class. */
export const EXAMPLE_DRAG = "application/x-fewshot-examples";

export const isImage = (f: File) => f.type.startsWith("image/") || IMAGE_RE.test(f.name);
/** Whether ``f`` is a file of kind ``media``, by its type or its extension. */
export const isMedia = (f: File, media: Media) =>
  (media === "audio" ? f.type.startsWith("audio/") || AUDIO_RE.test(f.name) : isImage(f));

/** How files are prepared for upload: images scaled down (``shrinkImages``), audio sent as it is. */
export const prepareFor = (media: Media) =>
  (media === "audio" ? (fs: File[]) => Promise.resolve(fs) : shrinkImages);

/** Call ``onFiles`` with the images (or audio files) in a paste (Ctrl/Cmd+V) that isn't into a form field. */
export function usePasteImages(onFiles: (files: File[]) => void, media: Media = "image") {
  const latest = useRef(onFiles);
  latest.current = onFiles;
  const kind = useRef(media);
  kind.current = media;
  useEffect(() => {
    const on = (e: ClipboardEvent) => {
      if (typingAt(e.target)) return;
      const files = Array.from(e.clipboardData?.files ?? []).filter((f) => isMedia(f, kind.current));
      if (!files.length) return;
      e.preventDefault();
      // Pasted screenshots are all called "image.png"; give each a distinct, dated name.
      const stamp = new Date().toISOString().replace(/[:.]/g, "-");
      latest.current(files.map((f, i) => (f.name === "image.png" || !f.name
        ? new File([f], `pasted-${stamp}-${String(i)}.${f.type.split("/")[1] || "png"}`, { type: f.type })
        : f)));
    };
    window.addEventListener("paste", on);
    return () => { window.removeEventListener("paste", on); };
  }, []);
}

/** A dropped file or folder that couldn't be read (moved or deleted since, no permission) and why;
 * with no ``file``, the drop as a whole. The shape of an upload's skipped files. */
export interface Unreadable { file: string | null; error: string }

/** An error's message (a DOMException, which the file system API rejects with, too). */
const message = (e: unknown) => (e instanceof Error || e instanceof DOMException ? e.message : String(e));
const why = (e: unknown) => `Couldn't read it: ${message(e)}`;

/** Collect image files from a drop, including files inside dropped folders. A file or folder that
 * can't be read is left out and listed in ``unreadable`` (by its path in the drop); the rest are kept. */
export async function filesFromDrop(dt: DataTransfer): Promise<{ files: File[]; unreadable: Unreadable[] }> {
  const entries = Array.from(dt.items)
    .map((i) => i.webkitGetAsEntry())
    .filter((e): e is FileSystemEntry => e !== null);
  if (!entries.length) return { files: Array.from(dt.files), unreadable: [] };
  const files: File[] = [];
  const unreadable: Unreadable[] = [];
  const named = (e: FileSystemEntry) => (e.fullPath || e.name).replace(/^\//, "");
  const walk = async (e: FileSystemEntry): Promise<void> => {
    if (e.isFile) {
      try {
        files.push(await new Promise<File>((res, rej) => { (e as FileSystemFileEntry).file(res, rej); }));
      } catch (err) {
        unreadable.push({ file: named(e), error: why(err) });
      }
    } else if (e.isDirectory) {
      const reader = (e as FileSystemDirectoryEntry).createReader();
      let batch: FileSystemEntry[];
      do {
        try {
          batch = await new Promise((res, rej) => { reader.readEntries(res, rej); });
        } catch (err) {
          unreadable.push({ file: `${named(e)}/`, error: why(err) }); // what was read of it is kept
          return;
        }
        for (const c of batch) await walk(c);
      } while (batch.length);
    }
  };
  for (const e of entries) await walk(e);
  return { files, unreadable };
}

/** What a drop's ``filesFromDrop`` failing as a whole is reported as. */
export const dropFailed = (e: unknown): Unreadable[] => [{ file: null, error: `Couldn't read the drop: ${message(e)}` }];
