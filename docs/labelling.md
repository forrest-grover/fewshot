# Labelling and the web UI

Run `fewshot serve` and open http://127.0.0.1:8000, or start the Docker container. Without the web UI build, that address answers 404 and the API docs are at `/docs`.

The home page lists every task with its size, its inbox, the accuracy of its last evaluation, and warnings such as classes with too few examples. A task has five tabs:

- Examples: drop or paste images onto a class, drag thumbnails between classes, tag, search and filter. View switches between a grid of pictures and a list of files, one row each; an audio task starts as a list and an image task as a grid, and the browser remembers the choice per task. In the grid a sound shows as its spectrogram, with a play button.
- Inbox: label unlabelled images from the model's suggestions.
- Predict: drop or paste images, or link them when the server runs with `--allow-urls`, and see the most similar examples behind each answer.
- Evaluate: accuracy, a confusion matrix, suggested thresholds, near-duplicate examples, and "Compare models".
- Settings: model, classifier, thresholds, rename, duplicate and export.

Adding a class whose name is close to an existing one (`beagle` next to `Beagle`, or `c2` next to `c1`) asks first whether you meant the existing class; see [the rule](cli.md#class-names-that-look-like-typos). Adding a class that already exists says so and changes nothing (the task is fetched again first, in case the class was deleted elsewhere).

If someone deletes a class in another window or from the CLI, labelling into it from a page that still shows it either reloads the task and says the class is gone, or creates the class again and tells you, with an Undo button. Which happens depends on whether the name is close to a class that is left.

A class deleted from the page you are on is not made again by a result or suggestion picked before the delete: the Predict tab's "Add as" button and Enter, and the inbox's suggestion, stop offering it. A result or suggestion naming a class the page doesn't show yet (one added, or renamed to, in another window) fetches the task again, and is offered once the class is there; Enter on one checks with the server first, and says so if the class is gone.

Press `?` for the keyboard shortcuts. Number keys 1 to 9 move the selected examples to that class, Ctrl+Z undoes and Ctrl+Shift+Z redoes. Large drops upload in batches with a progress bar and a Cancel button.

## Highlighting what tells a class

When an image shows more than its class, say a cup on a cluttered desk, you can highlight the part that matters. Open the example on the Examples tab, turn on Highlight under the picture or press B (it stays on as you step through examples with ← and →, and a dashed outline shows it is on), and drag a box over that part; Clear, next to it, removes the box, and undo works as for any change. The example is then learnt from the box alone, and its thumbnail is marked "highlight". From the CLI, `fewshot example region TASK ID LEFT TOP RIGHT BOTTOM` sets a box, each edge a share (0 to 1) of the image's width or height from its top left corner, and `--clear` removes it; `fewshot example ls` shows a box as `@left,top,right,bottom`.

Images to predict are still seen whole, so they need no highlighting. Once a task has a highlighted example, each image to predict is also looked at as 9 crops, so a small object in a busy scene can match its highlighted examples; see [crop search](models.md#crop-search).

In an audio task the viewer shows each clip as a spectrogram, which is also its player: time runs left to right over the whole clip, and pitch bottom to top. A white line shows where the player is, the button and time under it play and pause, and Space does too. Click or drag on the spectrogram to move through the clip, or press Shift+← or Shift+→ to move 5 s. With Highlight on, drag a box on it around the sound that tells the class, say one bark in a clip of street noise: the example is learnt from that stretch of the clip with only the pitches between the box's top and bottom, so a bird call over traffic rumble can be kept and the rumble cut. A box from the spectrogram's top to its bottom edge keeps every pitch, and one that reaches the top also keeps the pitches above 8 kHz, which the spectrogram doesn't draw. While Highlight is on, drag with the right button to move through the clip.

## The inbox

Each task has an inbox for files you haven't labelled yet. The model suggests a class for each one, and you choose the order:

- `uncertain`, the default, puts first the files the model is least sure about.
- `confident` puts the surest suggestions first, to accept many at once.
- `novel` puts first the files least like any example, which shows what the task doesn't cover yet.
- `added` keeps the order they came in.

On the Inbox tab, Enter accepts the highlighted suggestion, 1 to 9 label it as that class, and Delete dismisses it. Arrow keys or j and k move the highlight, and Home and End jump to the first and last image loaded.

To act on several images at once, tick them: `x` ticks the highlighted one, Shift+click on a checkbox ticks the range from the last one ticked, and "Select all" ticks every image shown. While any are ticked, Enter accepts the suggestions of those that have one, 1 to 9 label them all as that class, Delete dismisses them, and Esc unticks them.

The "Suggested" menu shows only the images suggested as one class, or those without a suggestion, with a count for each among the images loaded. Changing it unticks everything, so nothing hidden is labelled. "Accept N suggestions" labels every image shown above a confidence you set, so with the menu on one class it accepts only that class. From the command line:

```bash
fewshot inbox add pets ./unlabelled/
fewshot inbox ls pets --sort uncertain        # each item's id and suggestion
fewshot inbox accept pets 3f2a9c01 7be41d22 --label Beagle
fewshot inbox accept pets --min-confidence 0.9
fewshot inbox dismiss pets 5c0e11aa
```

Ids can be shortened to any unique prefix of four or more characters. An accepted file becomes an example straight away, and the suggestions for the rest are recomputed with it.

## Undo

Every change to a task can be undone, from the UI with Ctrl+Z, with `fewshot undo`, or with `POST /api/tasks/{name}/undo`.

The UI undoes and redoes only the change it shows as the last: if the task was changed in another window or from the CLI since the page last fetched it, nothing is undone, the task is reloaded, and the page says so. Press Ctrl+Z again to undo the change now on top.
