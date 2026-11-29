# Changelog

## Unreleased

### Documentation

- The README is a short front page: install, a worked Quickstart, one example per interface and the model presets. Reference material moved to `docs/`: the CLI, labelling and the web UI, the Python library and client, the REST API (routes, errors and the status policy, concurrent edits, the compatibility policy), models and classifiers with the benchmark protocol, audio, deploying, the workspace, and development with dependency pinning. Earlier entries that cite README sections refer to these pages. The docs give no accuracy or speed figures; `fewshot bench` and `fewshot compare` measure them on your own data.
- **Changed:** the preset notes (`fewshot models`, `/api/models`, the UI's model menus) say what each model takes and needs, without accuracy or speed claims. `fewshot -h` says `clap:` and `whisper:` specs work as well as `openclip:` and `timm:`.
- **Fixed:** `docker-compose.yml` passes on every server setting docs/deploying.md lists (`FEWSHOT_ALLOWED_HOSTS`, `FEWSHOT_ALLOW_URLS`, …) from the shell or `--env-file`; before, all but the token and forwarded IPs were dropped.
- **Fixed:** The nginx sample in docs/deploying.md sends `Host $http_host`, so a proxy on a port other than 443 isn't refused as cross-site, and uses HTTP/1.1 so chunked uploads stream. The cross-site refusal message gives the same advice.
- **Changed:** The package description and `fewshot -h` say images and sounds, not just images.
- **Docs:** `UNKNOWN_CLASSIFIER` is no longer listed among the API's 400 codes (an unknown classifier is a 422 `VALIDATION_FAILED`), and the schema's description now covers sounds.
- **Fixed:** The `dev` extra declares setuptools, which the wheel test builds with.

### Audio

- A task can hold audio files instead of images: create it with an audio embedder, `clap:laion/larger_clap_general` (sounds; reads class descriptions and names as text) or `whisper:openai/whisper-small` (spoken words), or any `clap:<repo>` or `whisper:<repo>` model. Uploads, `add`, `import` (`.wav`, `.flac`, `.mp3`, `.ogg`/`.opus`, `.m4a`/`.aac`, `.webm`, `.aiff`), the inbox, prediction, URLs, evaluation, `bench`, exports and the web UI all take audio files in such a task, decoded with PyAV (`pip install -e ".[audio]"`; in the Docker image). A clip is embedded in windows of the model's length, averaged, up to its first 5 minutes. docs/audio.md covers the formats and the two models.
- `media` ("image" or "audio") in task details, task lists and `/api/models`. An audio example is served as its file (`audio/*`) by `.../examples/{id}/image`, with or without `size`. The UI's content policy allows `media-src 'self' blob:`.
- An embedder of the other kind is refused while a task holds examples or inbox items, `flip` is refused for audio, importing an export with an embedder of the other kind (`import-task -e`, the API's `embedder`) or with files of both kinds is refused, and such an import turns `flip` off for audio; comparing a task with a model of the other kind reports it as unusable; `compare --presets` and the UI offer only the task's kind.
- In the UI, audio shows as a play button and the file's name where an image would be, plays one clip at a time, opens in a player (Space pauses), is uploaded unscaled, and the embedder menus group presets into Images and Audio.
- The CLI's messages count audio files in an audio task ("Imported 3 audio files"), and say "1 image" rather than "1 images"; "Nothing new" says "the image is" or "all 3 images are". `fewshot inbox accept` says "Labelled 2 images; 5 left".
- **Fixed:** Fused CLAP models (such as `clap:laion/clap-htsat-fused`) gave a clip a random vector that depended on the other clips in its batch; they are now deterministic. Unfused models, the preset included, are unchanged.
- **Fixed:** Audio files with a damaged frame, or MP3s joined end to end (the second's ID3 tag mid-stream), are read with the damaged packets skipped instead of being refused; a file is refused only if more than a quarter of its packets can't be decoded.
- **Fixed:** Decoding a stream that changes rate often stops at the 5-minute limit instead of reading past it.
- **Fixed:** An audio stream whose sample rate or channels change part way, such as two files joined together, now decodes instead of failing with a bare "Frame does not match AudioResampler setup." error.

### Command line

Help and discovery
- `-h` works everywhere, as `--help` does, and `fewshot --version` prints the versions of fewshot, torch, open_clip and Python, for reporting results.
- `fewshot -h` lists commands by topic (Tasks, Labelling, Predicting, Evaluating, Maintenance, Server), each with its whole one-line summary, and ends with the environment variables and exit statuses. Every command's help describes its arguments and ends with examples.
- Aliases: `ls`/`list` and `rm`/`delete` in every group (and at the top level), `example add` (the same as `add`), `bench --shots` (`--shot` still works), and `-e` for `--embedder` in `create`, `config`, `bench` and `import-task`.
- New `fewshot class ls TASK [--json]`; its JSON has the same keys as `show --json`'s classes and the API's (`name`, `description`, `count`, `reject_below`).
- New global options: `-q`/`--quiet` (`FEWSHOT_QUIET`), `--debug` (`FEWSHOT_DEBUG`) and `--device` (`FEWSHOT_DEVICE`). These and `--root` go before or after the command name.
- A bad `--device`, or one this machine doesn't have, is a usage error before the command runs, naming `--device` (or `FEWSHOT_DEVICE` when that set it).

Output
- **Changed:** confirmations, hints, warnings and counts are printed on stderr, not stdout, so stdout holds only results (`dupes | wc -l` counts pairs; `list` with no tasks prints nothing). Scripts that read lines such as "Imported 40 images" or "Exported ..." from stdout must read stderr.
- `add` and `import` say what changed: how many were added, moved from which classes and skipped as already there, and the task's new size; `undo` and `redo` say how the number of examples and classes changed. `create` and a first `import` say what to do next.
- `list` has a header on a terminal, explains the `*` of an outdated evaluation, and prints warnings on stderr; `show` aligns its columns and prints `on`/`off`/`none`.
- `bench` takes `--json`, `--jsonl` and `--csv` (one record per run: embedder, classifier, way, shot, query, episodes, seed, text template, flip, names, accuracy, std, ci95) and `--seed`, and labels its interval as the 95% CI. `cache info`, `cache prune` and `gc` take `--json`. `eval --json`/`--csv` and `dupes` give each example's file name (`source`, `sources`).
- **Changed:** `bench --query N` is the most test images per class, not an exact number, and a class needs only more images than `--shots` to be used; classes with fewer are left out and named. Before, every class with fewer than shots + query images was dropped without a word, so `--way 0` ran on fewer classes at more shots (52 of Flowers-102's 102 at 16 shots with `--query 50`) and its results didn't match the README's protocol. Results on datasets whose classes all have enough images are unchanged (the same random draws).
- `bench --names` offers the class names as text, as a task's names-as-text does, in runs without `--text-template` (text embedders only); its records say whether they were offered (`names`), and the text output marks them `+names`.
- **Changed:** a file or class folder name that isn't UTF-8 is read as Windows-1252 (`caf\xe9` is `café`), the code page such names nearly always come from, where each byte that isn't UTF-8 became U+FFFD: two such folders (`caf\xe9`, `caf\xe8`) became one class and the second replaced the first. Two folders that still read as the same class (one in Windows-1252, one in UTF-8) are refused, naming both. The Python client reads such file names the same way. Importing such a folder again into a task where an older version named its class with U+FFFD (`caf\ufffd`) is refused, however many letters were lost, giving the `fewshot class rename` that matches them.
- CSV output (`--csv`, and the web UI's exports) quotes a cell containing `;`, so a spreadsheet set to use `;` as its separator keeps it whole and can't read the part after it as a formula.
- `eval` suggests a `--temperature` only when it would lower the calibration error by more than 0.005 (see the API's `temperature_helps`).
- Ids are shown at one length (12 characters) everywhere.
- The first model load is announced with its device; weights are loaded from the Hugging Face cache without contacting the Hub, and a download is announced. Library warnings are hidden unless `--debug`. Without a terminal, long runs print their progress every 10%.

Behaviour
- **Changed:** `add` (and `inbox accept --label`, `example relabel`) refuses a new class whose name is close to an existing class's (`abysinian` for `Abyssinian`) as a likely typo; `--new-class` creates it anyway. A new class is announced.
- **Changed:** `import` refuses, importing nothing, a folder with class folders whose names are close to existing classes (`beagle/` for `Beagle`), naming them; `--new-class` imports them as new classes. The classes an import creates are named.
- **Changed:** a missing file given to `predict`, `add` or `inbox add` no longer stops the command: `predict` gives it an error row, the others skip it, and the command exits 1 at the end.
- **Changed:** `inbox add` no longer exits 1 when images were only skipped as labelled or waiting already; `--strict` (also on `add` and `import`) makes any skip a failure.
- Adding or importing images that are all there already no longer creates a revision or undo step (in the library and the API too).
- `delete` without `--yes` and without a terminal fails at once, naming `--yes`; its prompt says it can't be undone. `class rm` and `example rm` say how to undo. `gc --dry-run` reports without removing.
- `export TASK -` writes the zip to stdout (refusing a terminal) and `import-task -` reads one from stdin.
- Errors name the next step: the workspace and closest task for a missing task, the closest class for a missing class, `fewshot models` for a bad embedder, the options to lower for a `bench` dataset that is too small, `--name` for an imported task that exists, `import-task` for a zip given to `import`. An unknown `--param` key is a usage error (status 2), and `--param`'s help lists each classifier's parameters.
- Creating the workspace is announced, and `list` says where it looked when it finds no tasks.
- Ctrl-C prints "Interrupted" (and what was kept), with no traceback, and exits 130.
- **Fixed:** `predict --csv` and `bench --csv` print each batch as it finishes, rather than when the output buffer fills.
- **Fixed:** `predict --csv` leaves an unreadable image's `top_label`, `confidence` and `similarity` empty (they are null in JSON), and `--evidence` with `--csv` adds an `evidence` column (as JSON) instead of being ignored.
- **Fixed:** `predict --json`/`--jsonl`/`--csv` and `watch`'s `predictions.jsonl` name a file whose name isn't UTF-8 as Windows-1252, one path component at a time, as stored sources are, so the output is valid UTF-8.
- **Fixed:** `predict --from-file` keeps leading and trailing spaces in names; only line endings are removed, and blank lines are skipped.
- **Changed:** `predict` (and `add`, `inbox add`) search symlinked subfolders of a folder, each folder once, so a link loop is safe.
- **Fixed:** `import` with the same image in two class folders imports it into one class only. An image that is an example already stays in its class, and a new one goes to the first folder in sorted order. Each copy left out is a warning that names both files, and the folder's next image takes its place under `--shots`. Copies left out don't make the command fail (only `--strict` does), so re-importing an unchanged folder still says "Nothing new". `Task.add_examples_from_dir` follows the same rule and raises a `UserWarning` for each copy.
- **Fixed:** `inbox add` counts an image given twice once.
- **Fixed:** `export TASK dir/` refuses a path ending in `/` when the folder doesn't exist, instead of writing a file named `dir`.
- **Fixed:** output that can't be written (`> /dev/full`) is an error with exit status 1, not exit 120 with "Exception ignored"; a reader that goes away (`| head`) exits 1 quietly.
- **Fixed:** `bench` says which 0-shot runs it skips and why, fails if nothing is left to run, and warns when `--text-template`/`--names` are ignored for an embedder without text.
- **Changed:** `watch --once` exits 1 if any file went to `_error` or couldn't be moved.
- **Fixed:** the unknown-parameter error of `config --param` no longer lists `text_weight`, a task setting with its own option.
- **Fixed:** a command run with stdout closed (`fewshot models >&-`) exits 0 instead of failing with a traceback.
- **Fixed:** a task renamed or deleted while a command changes it gives "Error: No task ..." (exit 1), not a traceback.
- **Fixed:** folders searched with their subfolders list a folder reached both directly and through a symlink at its real path, whatever order they were made in.
- **Fixed:** `fewshot bench --flip` with an audio embedder is refused, as for tasks, instead of reporting `flip: true`.

### Library
- `evaluate.benchmark` also returns `seed` and `std`, and `Workspace.gc` takes `dry_run`.
- Deleting a task while `gc` runs in another process no longer fails: the task folder stays locked until it is gone, so `gc` doesn't take it for a crash's leftover and remove it first (the delete then reported an error and left the task's stored images behind). `cache prune` no longer deletes the vectors of a task renamed while it locks the tasks: it lists them again once all are locked, and starts over if they changed.
- An evaluation's `calibration` has `temperature_helps`: whether its temperature lowers the calibration error by more than `evaluate.TEMPERATURE_MARGIN` (0.005).
- `embedders.check_device(device, name)` checks a device; a bad `FEWSHOT_DEVICE` is reported as such by `get_embedder`, not as a model that could not be loaded.
- **Fixed:** `pip install .` (a non-editable install) now serves the web UI when it was built first: the wheel carries `web/dist` as `fewshot/web`. `fewshot serve` says when it has no UI to serve.
- **Added:** The package ships `py.typed`, so type checkers use its annotations, including the client's TypedDict results.
- **Fixed:** `fewshot cache prune` opened one file per task and, with many tasks, failed by calling healthy tasks unreadable; it now holds every task still with one workspace lock. Running out of open files or memory is no longer reported as an unreadable task.
- **Fixed:** Decoding an image no longer makes an extra full-size copy when it has no EXIF rotation.
- **Fixed:** `fewshot cache prune` is no longer kept waiting by a steady stream of changes: changes that start after it wait for it, and it says when it is waiting.
- **Fixed:** Creating or renaming a task onto a folder that holds files but no `task.json` now says so and what to do, instead of "already exists".
- **Fixed:** `fewshot gc` (and creating a task of the same name) deleted a task folder that had lost its `task.json` but still held images and history; such a folder is now logged and left alone.
- **Fixed:** Readers of one task in several threads waited for each other, and a nested `Task.locked` dropped the guard against changing the task inside a read.
- **Fixed:** A transparent image is composited on white a strip at a time, so a small file holding a huge transparent image no longer takes several hundred MB to decode. The pixels are unchanged.
- **Fixed:** LAB images are no longer treated as having an alpha band.
- **Fixed:** A custom embedder registered without a `spec` attribute is named by its spec in errors, instead of raising `AttributeError: spec`. The Python docs show a complete minimal subclass.

### API and web UI
- **Changed:** the evaluation report's `calibration` has a new field, `temperature_helps`. The Evaluate tab offers a temperature only when it is true, as the CLI does.

Errors
- **Changed:** every error, the framework's 404 and 405 included, is an RFC 9457 problem (`application/problem+json`): `{type, title, status, detail, instance, code}` plus members such as `task`, `label`, `similar_to` and `pointer`. `detail` stays a one-line string; `code` is stable (see the README's code table). The one break is the 422 body: its list of problems moved from `detail` to `errors` (each entry has `pointer` or `parameter`, `detail` and `code`, and still pydantic's `loc` and `msg`, deprecated, for one version), and `detail` is now a summary sentence. A 422 lists every problem at once.
- **Changed:** statuses follow one policy (README, Errors): 409 for conflicts (creating, renaming, duplicating or importing onto a task name that is taken, renaming a class onto another, undo or redo with nothing to do), which were 400; 422, which was 400, for a field out of its range or choices (`folds` below 2, `text_weight` outside 0–100, a reject threshold outside -1–1, a temperature outside 0.01–100, an unknown classifier, an empty `class-thresholds` body); 415 for an upload route sent something other than a multipart form, and for a JSON route sent a body that isn't `application/json` (a form, or `curl -d` without a content type; it was a 422 saying the body wasn't an object); 412 for a failed `If-Match`. `/openapi.json` declares the error responses of every route, as `application/problem+json`.
- A body that isn't valid JSON is a 422 saying where parsing stopped (`the body isn't valid JSON (at character 8): Expecting value`), with an empty `pointer`.
- A problem's `type` is `urn:fewshot:problem:<code>`, a name rather than a link.
- **Changed:** a URL whose host doesn't resolve, or resolves to an address that isn't public, is refused with the same message, `<host> doesn't resolve to a public address`, without the address (it was `<host> is not a public address (10.1.2.3)` or `Can't resolve <host>: ...`), so a caller can't learn which internal names exist or where they point; the server logs it at INFO.
- A task whose task.json can't be read is reported naming the file but not where the workspace is on the server (`Task 't' can't be loaded: task.json: Permission denied`); other paths in the workspace are cut to the part below it (whole paths only: `/data` leaves `/database` alone), and the server logs the whole error as a warning. `/openapi.json` declares `GET .../examples/{eid}/image` as returning image bytes, not JSON.
- A missing task's 404 names the closest tasks (`similar_to`) and how to create one; a missing token (`NOT_SIGNED_IN`) is told apart from a wrong one (`WRONG_TOKEN`). An unexpected error is a 500 `INTERNAL` that is logged and says nothing more.

Requests
- **Changed:** a label close to an existing class's (the same but for case, or one or two letters off) is refused with 422 `CLASS_NAME_NEAR_MISS` on every route that labels images (uploads, `.../examples/urls`, relabelling one or several examples, accepting inbox images), as the CLI refuses it; send `new_class=true` to create it. Scripts that relied on the API creating such names must send it.
- **Changed:** unknown query parameters (`?topk=`) are a 422, as unknown body fields are; `GET .../examples?label=` with a class the task doesn't have is a 404 `CLASS_NOT_FOUND`, not an empty page.
- `PATCH /api/tasks/{name}` is a JSON Merge Patch: `null` clears `reject_below`, `reject_below_zero_shot` or `temperature` (it was ignored), and null for another field is a 422. `clear_reject`, `clear_reject_zero_shot` and `clear_temperature` still work, are deprecated in the schema, and are answered with `Deprecation: true`.
- Responses carrying a task send `ETag: "<revision>"`, and changes to a task honour `If-Match` (412 `PRECONDITION_FAILED` with the current `revision` if it moved on), compared under the task's write lock with the change, so of several changes sent at once with the same `If-Match` only one is made; without `If-Match` nothing changes. The schema declares `If-Match` on every route that changes a task, and the `ETag` of every response that carries one.

Responses
- **Changed:** uploads say what was deduplicated: `added` lists only the examples (or inbox images) new to the task, `unchanged` those there already, `moved` those moved from another class (they were in `added` before), and `created_classes` the class an upload created. An upload that stores nothing new answers 200, not 201; 400 `NO_IMAGES_ADDED` is only for an upload that could add nothing (no readable image, or for the inbox, only images that are examples already), and lists each file and why in `errors` (`[{file, error}]`, as a successful upload's `errors`).
- Accepting inbox images and relabelling one or several examples answer the task with `created_classes`, the classes the change created (as uploads do).
- **Changed:** a prediction for an unreadable image has `top_label`, `confidence` and `similarity` null (they were `""`, 0.0 and 0.0), in the API and in `fewshot predict --json`.
- **Changed:** `POST .../evaluate/jobs` and `.../compare/jobs` refuse a task without examples at once (400 `NO_EXAMPLES`) instead of starting a job that fails. A job's 202 carries `Location` and `Retry-After`, a running job's `GET` carries `Retry-After`, `status` is an enum in the schema, and a failed job has `problem` (with its `code`) beside `error`. 429 `TOO_MANY_JOBS` carries `Retry-After`.
- Evaluation reports give each held-out prediction's `source`, and duplicate pairs their `sources`, as the CLI's JSON does. `/api/health` reports `version` and `api_version` (`1`), every response carries `X-Fewshot-Version`, and the OpenAPI schema has the package version, tags, a summary per route and examples. The README states the compatibility policy.
- `fewshot list --json` and `GET /api/tasks` warn about a task with only one class that has examples, whose evaluation accuracy is always 1.0. Evaluating such a task is allowed (its suggested reject threshold is what one-class detection needs), and the evaluation report says so in a new field, `warnings`, which `fewshot eval` prints and the Evaluate tab shows.
- **Fixed:** Uploads and URL fetches no longer hold a whole request in memory. Images are stored and classified in batches of about 64 MB at most, URL downloads wait in temporary files, and once a request's size limit is reached the URLs left aren't fetched.
- **Fixed:** 413 and 500 responses now carry `X-Fewshot-Version`, and every `/api` answer, refusals and 500s included, carries `Cache-Control: no-store`.
- **Changed:** A server token must be printable ASCII with no spaces at either end, so it works as `Authorization: Bearer` as well as at `/api/login`. A token that doesn't qualify is refused at startup with a clear message.
- **Added:** The OpenAPI schema declares the Bearer token and the session cookie (an Authorize button in `/docs`, and a token hook in generated clients), with `/api/health` and `/api/login` marked open.
- **Fixed:** Paging through the inbox computes its suggestions once per version of the task, not once per page.
- **Added:** Task responses and `GET /api/tasks` include the task's `uid`, which tells a task from one deleted and re-created under the same name.
- **Fixed:** A task reloaded while another process saved it twice in quick succession could show its old content under the newest revision, so a stale ETag passed If-Match and a stale classifier could be cached; it is now read again.
- **Fixed:** An If-Match change (or delete) racing a rename of the task was made without the revision check; the check now follows the task, and a different task under the same name is refused with 412.
- **Fixed:** An evaluation or comparison that finishes after its task was deleted and made again under the same name is no longer saved as the new task's, and its suggested thresholds aren't set on it.
- **Fixed:** Renaming a task while it is evaluated or compared over the API no longer fails the job: the job follows the task and keeps its report under the new name. A task deleted, or renamed by another process, ends the job with `TASK_NOT_FOUND` rather than an internal error.
- **Fixed:** A task folder copied by hand is no longer served its original's inbox listing. Kept inbox listings are capped by item count.
- **Fixed:** URL downloads no longer fail the whole request when the temporary folder is full or unwritable; they are held in memory, within the request size limit.

### Python client
- `Client()` reads `FEWSHOT_URL` (default `http://127.0.0.1:8000`) and `FEWSHOT_TOKEN`.
- Errors are a hierarchy under `FewshotError`: `ApiError` (with `status`, `status_code`, `code`, `detail`, `body`, `fields`; `str()` is `CODE: detail`) and its subclasses by status (`BadRequestError`, `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `ConflictError`, `PreconditionFailedError`, `ValidationError` with `.errors`, `RateLimitError` with `.retry_after`, `ServerError`); `APIConnectionError` and `APITimeoutError`; `JobFailedError`, `JobCancelledError` and `JobResultExpiredError` (`JobError`s, with `job_id`). `PermissionDeniedError` (403) is not an `AuthenticationError` (401): it is about the server's settings, not the token. **Changed:** a failed connection was `ApiError` with status 0, and a failed, cancelled or expired evaluation `ApiError` with the made-up statuses 400, 409 and 410; they are no longer `ApiError`s (catch `FewshotError`). A file that can't be read given to `request(files=...)` raises `FewshotError` (it was `ApiError` 0).
- `start_evaluate` and `start_compare` return a `Job` (`.id`, `.status()`, `.wait(timeout=, on_progress=)`, `.cancel()`, `.result()`), `client.job(id)` comes back to one, and `evaluate` and the new `compare` wait for one (`evaluate(task, folds, poll)` keeps its positional arguments; the new ones are keyword-only), with `timeout=` (`APITimeoutError` with the job's id) and a Ctrl-C message naming the job.
- `inbox()` takes `offset` and `limit`; `iter_inbox`, `examples` and `iter_examples` page through the inbox and the examples.
- Images may be `bytes`, binary file objects and PIL images too; another type raises `TypeError` naming its index before anything is sent. A `predict` result for a file that can't be read has every key, as the server's.
- Upload results combine `added`, `unchanged`, `moved`, `created_classes` and `errors` over the batches (`moved` was dropped); a batch the server refuses adds each of its files' reasons to `errors`. `accept_inbox` returns `TaskEdited`, the task with `created_classes`. `add_examples` and `accept_inbox` take `new_class=`, and the methods that change a task `if_match=`.
- Methods return `TypedDict`s mirroring the API's schemas (`Prediction`, `TaskDetail`, `AddResult`, `InboxPage`, `EvalReport`, `JobInfo`...); they are plain dicts at runtime.
- **Fixed:** `Client.predict` re-sends a batch the server finds too large in halves (an image too large alone gets an error row), and file objects are measured when batching.
- **Changed:** every error is now a `FewshotError`: `add_examples(..., [])` raises `BadRequestError` (it raised `ValueError`), and a wrong number of predictions raises `FewshotError` (it raised a bare `StopIteration`). Prediction `file` is the path given for every path, readable or not. `Client("127.0.0.1:8000")` raises a `FewshotError` saying the URL needs `http://` or `https://`.

### Web UI
- Shorter copy: help text says what a setting does in one line, without benchmark figures or how it works inside; the explanatory paragraphs on New task, Inbox, Evaluate and Compare, and the keyboard-hint sentences, are gone (Shortcuts lists the keys, including drag and Shift+click). Embedder notes are shorter in the UI and `fewshot models`. Undo, Redo, New task and Add images lose their glyphs, and the tag button is an icon.
- Evaluate shows its numbers as one summary line instead of tiles; the home page lists tasks in a table; class sections on the Examples tab are separated by rules instead of boxes; secondary buttons are neutral instead of tinted, and tags are square-cornered.
- A drop made while a cancelled upload's last batch is still being sent (or after switching tasks and back meanwhile) is its own undo step: it joined the cancelled upload's, so undoing it also undid the images the cancel said got in.
- A file the server refuses as too large (413, for a file the browser couldn't shrink, sent alone) is skipped and named, as an unreadable batch is, instead of ending the upload; a batch of several files the server itself finds too large (sent before `/api/health` gave its limit) is sent again in halves, and a 413 for several files from something else (a proxy with a lower limit than the server's) ends the upload, since every batch would fail; an error response without a reason phrase (HTTP/2) reads `HTTP 413`, not `413 `; an unreadable batch lists each file's reason. An upload going on while its task is renamed waits for the rename, and a batch sent as it took effect is sent again under the new name (it was lost with an error). Shrunk images keep their file names (`IMG_1.png` was stored and searched as `IMG_1.jpg`). Relative scores show as `>99%` or `<1%` at the ends, with two significant digits, so an image that fits no class no longer shows as `100.0%`; similarities show two decimals.
- The Python client's uploads do the same with a 413: an image the server refuses as too large on its own is listed in `errors` by its file name (it was `None`), a batch of several the server itself refuses is sent again in halves, and a 413 for several images from a proxy raises, rather than each batch becoming an error.
- Clearing a setting sends `null`. An "Add as" of an image that is an example already counts it as added, and a refused change reloads the task on 412 too.
- **Fixed:** The web UI can add a class whose name is close to an existing one (`c2` next to `c1`): it asks whether you meant the existing class, then creates it with `new_class`.
- **Fixed:** The web UI no longer keeps showing a stale task after it was deleted and re-created elsewhere under the same name. Only 404s about the task, a class or an example say "The task changed elsewhere".
- **Fixed:** Dropping a folder with an unreadable file no longer silently drops everything: the readable files upload and the others are listed as skipped.
- **Fixed:** The Inbox no longer refetches the whole list after every label while you label quickly; stale fetches are aborted. After signing in again, it fetches the list it couldn't load.
- **Fixed:** Predict is disabled, with an explanation, until a class has examples or a description, instead of failing with a 400.
- **Fixed:** In the web UI, adding a class that already exists no longer clears its description. It says the class exists and changes nothing. Pressing Enter twice on a near-miss name asks once.
- **Fixed:** In the web UI, labelling, moving or dropping into a class deleted elsewhere no longer shows "Send new_class=true…". It reloads the task and says the class is gone, or, if the class was made again, says so and offers Undo.
- **Fixed:** The web UI no longer shows the evaluation, comparison or prediction results of a task deleted and made again under the same name elsewhere as if they were current.
- **Fixed:** In Settings, a custom `whisper:` spec counts as audio, so the mirror-image setting is hidden and turned off.
- **Fixed:** In the inbox, a save that hangs no longer stops the list from refreshing; it is fetched anyway after 10 s.
- **Fixed:** Drops no longer list unreadable non-image files such as `.DS_Store`, say when a folder was only partly read, and list at most 20 skipped files ("and N more").
