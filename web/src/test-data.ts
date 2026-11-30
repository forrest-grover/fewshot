import type { TaskDetail } from "./api";
import type { Uploads } from "./useUploads";

/** A saved task for tests, with ``over`` applied. */
export function taskDetail(over: Partial<TaskDetail> = {}): TaskDetail {
  return {
    name: "pets", embedder: "openclip:ViT-B-32@openai", media: "image", supports_text: true, classifier: "gda",
    classifier_params: {}, text_weight: 1, reject_below: null, reject_below_zero_shot: null, flip: false, crop_search: "auto",
    names_as_text: true, temperature: null, revision: 3, inbox_count: 0, can_undo: true, can_redo: false,
    undo_label: "add 2 examples", redo_label: "", classes: [], examples: [], uid: `uid-${over.name ?? "pets"}`, ...over,
  };
}

/** Uploads (see useUploads) with nothing being sent, and ``slots`` as given. */
export function idleUploads(slots: Uploads["slots"] = {}): Uploads {
  const nothing = () => { /* nothing to do */ };
  return { slots, start: () => Promise.resolve([]), dismiss: nothing, stop: () => Promise.resolve(new Map()), rename: nothing, renaming: nothing, busy: false };
}
