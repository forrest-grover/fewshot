# CLI

`fewshot -h` lists the commands by topic, and every command takes `-h` with examples.

## Common commands

```bash
fewshot create pets-l --embedder openclip:PE-Core-L-14-336@meta   # default: PE Core B/16
fewshot import pets ./photos --shots 5        # ./photos/<class>/<image>, up to 5 per class
fewshot add pets Beagle a.jpg b.jpg           # files, folders and http(s) URLs
fewshot class describe pets "a photo of a {}, a type of pet"
fewshot eval pets --apply-class-thresholds    # cross-validate, then set per-class thresholds
fewshot predict pets new/ --jsonl             # also --json, --csv, --top, --evidence
fewshot config pets --classifier knn --param k=3 --reject-below 0.7
fewshot example region pets 3f2a9c01 0.2 0.1 0.8 0.9   # learn that example from this box
fewshot undo pets                             # and fewshot redo pets
```

## Output and exit status

Results go to stdout and everything else to stderr. `fewshot dupes pets | wc -l` counts duplicate pairs, for example. Most commands that list things take `--json`.

These flags go before or after the command name:

- `-q` hides everything but results and errors.
- `--debug` shows tracebacks.
- `--device cpu` or `--device cuda:1` picks the device.
- `--root` picks the workspace.

A command exits 0 on success and 1 on failure, including failure on some of its inputs. A usage error exits with 2 and Ctrl-C with 130. Commands that take many files carry on past one they can't read and report it at the end.

## Importing a folder

`fewshot import TASK FOLDER` makes a class of each subfolder of FOLDER, named as the folder is but without surrounding spaces (so ` cat ` is class `cat`, and a ` cat ` folder beside a `cat` one is refused). Images that are examples of their class already are skipped, so importing the same folder again adds only what is new.

An image can be an example of one class only, so when the same file content is in several class folders, one copy at most is imported. `import` first reads the files of each class folder to find which are copies: all of them, or with `--shots N` the first N. It then gives each image it found one class:

- a new image goes to the first of its folders in sorted order;
- an image that is already an example stays in its class, unless its class's folder doesn't have it and just one other folder does. Then it moves to that folder, but only if every other folder was read in full, and with `--shots`, only if that folder has a shot left for it.

Each class folder then takes the images given to it, in file name order. A copy in any other folder is left out with a warning, once per folder, that names it, another copy (the one imported, if any) and the class the image is in (the same image twice in one folder is taken once, silently). A copy doesn't use up one of `--shots`: a folder that takes fewer than N reads as many more of its files, and the images are given again, until every folder takes N or has been read in full. So with `--shots`, `import` reads about N files per folder, plus one for each copy, and never looks at the rest. An image whose file in an earlier folder wasn't read goes to the later folder that read it, where a full import would have put it in the earlier one (a full import afterwards leaves it where it is).

Copies left out don't make the command fail (only `--strict` does). When nothing new is left to import, `import` says what was already there and what was left out, and exits 0. The task is read again after the files are looked at, so an example moved meanwhile (in the web UI, say) is seen, and given its class by the rules above. One moved or added later, while the files are imported, is left where it was put, with a warning (`FILE: left in CLASS ...`, naming the file in the folder): the import chose its class by what the task held before, so it doesn't undo the change. One deleted then isn't added back: it is left out, with a warning (`FILE: left out, as another process deleted it ...`), and a copy of it left out says the image wasn't imported. Neither is counted as already in the task: the summary says how many were left so (`left 1 where another process put it`, `left out 1 another process deleted meanwhile`), and `--strict` fails on them. Importing the folder again gives them their classes by the rules. The files taken are read again to be imported, and one that changed in between is reported and skipped (exit 1); a copy of it left out says the image wasn't imported. A folder whose name can't be a class (one with a `\`, say) is reported and plays no part in finding copies. `task.add_examples_from_dir` in Python follows the same rules.

## Class names that look like typos

`add`, `import` and `inbox accept` refuse a new class whose name is close to an existing one: the same name in another case, or within two edits of it (one edit for names of four characters or fewer). `beagle/` next to an existing `Beagle` is refused this way. Pass `--new-class` to create it anyway.

Class names and tags are stored in Unicode's composed form (NFC), so `café` typed and `café` from a macOS folder or zip name, which spell the accent as a separate character, are the same class. A task saved before names were normalised may hold the decomposed spelling; a name typed either way finds that class.

## Predicting many files

`fewshot predict` classifies 256 files at a time and prints each batch as it finishes. `--from-file -` reads paths from stdin as they arrive, which lets a long list stream through:

```bash
find photos -name '*.jpg' | fewshot predict pets --from-file - --jsonl
```

A file that can't be read gets a row with `error` set, or a line on stderr in text output, and the command exits 1 at the end. Its `top_label`, `confidence` and `similarity` are null in JSON and empty in CSV.

Folders are searched with their subfolders, symlinked ones included (even ones that point outside the folder), each folder once. A folder reached both directly and through a link is listed at its real path. A `--from-file` list has one path or URL per line; only the line ending is removed, so a name may start or end with spaces, and blank lines are skipped. With `--csv --evidence N`, an `evidence` column holds the most similar examples as a JSON list, the same as `--json` gives, so a class name with `:` or `;` in it stays whole. The `labels` and `scores` columns separate classes with `;` (and `scores` a class from its score with `=`); use `--json` or `--jsonl` if a class name holds either. In JSON and CSV, a file name that isn't UTF-8 is read as Windows-1252, as the stored `source` of an added file is, so the output is always valid UTF-8; text output prints the name's bytes as they are.

## Sorting files as they arrive

`fewshot watch TASK FOLDER --out OUT` classifies each file that lands in FOLDER and moves it to `OUT/<class>/`. Files the task rejects, or that fall below `--min-confidence`, go to `OUT/_unknown/`, and files it can't read go to `OUT/_error/`. Each file also gets a JSON line in `OUT/predictions.jsonl`. A class named like one of these, in any case (`_Unknown`, `Predictions.jsonl`), or starting with `_class_`, goes to `OUT/_class_<name>/` instead. A class name longer than 255 bytes in UTF-8 (about 85 Chinese characters), too long for a folder name, is cut short to fit and ended by `~` and 8 hex digits of its hash.

```bash
fewshot watch pets ./incoming --out ./sorted
fewshot watch pets ./incoming --out ./sorted --copy --once --min-confidence 0.8
```

Half-copied files wait: a file is handled once its size and modification time have stayed the same for one `--interval` and it was last changed at least an `--interval` ago. Moving a file onto another filesystem copies it to a hidden name in its class folder, checks that the original hasn't changed meanwhile, and only then renames the copy into place and removes the original; a file that changed is left for a later look. The task is re-read for each batch of files ready at a look at the folder, and examples you label while it runs change the sorting from the next batch on. `--copy` leaves the originals in place and `--once` stops after the files already there, exiting 1 if any went to `OUT/_error/` or couldn't be moved.

## Comparing models

```bash
fewshot compare pets --presets                # every preset for the task's kind of file
fewshot compare pets -e timm:vit_small_patch14_dinov2.lvd142m
```

Each embedder is cross-validated on the task's examples with its other settings. Nothing changes until you run `fewshot config pets --embedder ...`.

## Moving a task

`fewshot export` writes a task's settings, classes, labels, inbox and images to a zip, and `fewshot import-task` creates a task from one:

```bash
fewshot export pets pets.zip && fewshot import-task pets.zip --name pets-copy
```

The inbox commands are in [labelling.md](labelling.md), and `fewshot cache` and `fewshot gc` in [workspace.md](workspace.md).
