# Workspace and storage

A workspace is the folder in `$FEWSHOT_HOME`, `./fewshot_data` by default, or the one `--root` names. It holds one folder per task, with the task's `task.json` and images, and a SQLite cache of embeddings that every task shares. Images are stored once per workspace in `blobs/` and hard-linked into each task that uses them, or copied where the file system has no hard links.

## Sharing a workspace

The server, the CLI and your own code can use one workspace at the same time. A task made in the web UI can be evaluated from the CLI while the server runs. Each change locks the task, starts from the latest saved `task.json` and replaces the file atomically. On Linux and macOS the lock uses `flock`, and CI runs the locking, sync, rename and hard-link tests on both. The cache runs in SQLite's WAL mode, where readers never wait for a writer.

## Undo history

Every change to a task can be undone and redone until the next change. The task's `history/` folder keeps the last 20 versions of `task.json`, and `fewshot predict --revision N` can predict with any of them, with a version undone and not yet redone, or with a revision a rename, undo or redo replaced by the same version under a new number (a rename doesn't count as a change to undo, and keeps the evaluation current). A whole upload or import counts as one change.

## Devices and models

Models run on CUDA when it is available, then on Apple's GPU, then on the CPU. `FEWSHOT_DEVICE` or `--device` picks one. Two built-in models stay loaded at once, and `FEWSHOT_MAX_MODELS` changes that number. When the GPU runs out of memory, batches are halved until they fit.

Model weights download from Hugging Face into `$HF_HOME` the first time a model is used. With `HF_HUB_OFFLINE=1`, fewshot uses only the models already downloaded.

## Upkeep

- `fewshot --version` prints the versions of fewshot, torch, open_clip and Python, which a bug report needs.
- `fewshot cache info` shows the cache file's size and how many vectors each model has cached.
- `fewshot cache prune` deletes cached vectors and stored images that no task uses. `--dry-run` reports how many vectors it would delete, and writes nothing. `--vacuum` gives the freed space back to the disk. It first waits for the changes in progress to finish, and says so if that takes more than a second. While it waits, a change that starts in any process waits too, for at most two seconds, before it is let through. If the prune is still waiting after 30 seconds, behind a change that takes longer or changes that keep overlapping, those waits double, to four, eight and at most 16 seconds, until one of them outlasts the changes in progress. So the prune always gets its turn, unless changes that each take more than 16 seconds keep overlapping. Ordinary changes take far less. Even a large import unpacks and checks its images first, and holds up the prune only while it links them into the new task. Two prunes take turns, the second waiting for the first to finish, using the lock file `.prune.lock` in the workspace folder. A dry run creates no `.prune.lock`. Where the file doesn't exist yet, or the user can't create it, a dry run doesn't take turns, and both prunes hold up changes. Once a prune runs, every change to a task waits until it is done. Reads never wait for it. On Windows it does not hold tasks still, so run it while nothing else changes the workspace.
- `fewshot gc` removes what crashes and undo history leave behind, such as half-made task folders. It leaves alone a task folder that has lost its `task.json` but still holds files, as a partial restore can leave, and logs a warning. Copy a version from its `history/` folder back to `task.json` to recover it.
