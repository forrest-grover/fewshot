"""`fewshot predict` and `fewshot watch`: classifying images with a task."""

from __future__ import annotations

import errno
import hashlib
import itertools
import json
import os
import shutil
import time
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from . import cli_common, services
from .classifiers import NotReady
from .cli_common import FLAGS as _FLAGS
from .cli_common import (
    ID_LEN,
    MAX_DOWNLOAD,
    ROOT_OPT,
    TASK_ARG,
    App,
    Source,
    examples,
    fail,
    fail_on,
    get_task,
    images_in,
    make_pipeline,
    note,
    one_format,
    progress,
    say,
    things,
    usage,
    workspace,
    write_csv,
)
from .cli_common import echo_json as _echo_json
from .cli_common import error_text as _error_text
from .cli_common import expand as _expand
from .fetch import is_url
from .folders import readable_name
from .store import Workspace

if TYPE_CHECKING:
    from .pipeline import Pipeline, Prediction

commands = App()
PREDICT_CHUNK = 256  # images classified (and printed) at a time


@commands.command(rich_help_panel="Predicting", help=f"""Classify images with a task.

    Images are classified {PREDICT_CHUNK} at a time: text, CSV and JSON lines are printed as each
    batch finishes, and --from-file is read as it arrives, so a long list can be piped through.
    An image that can't be read (a missing file, a broken image, a URL that fails) doesn't stop
    the others: it gets a row with "error" set (in text, a line on stderr), and the command exits
    1 at the end.""", epilog=examples(
    "fewshot predict pets new/ https://example.com/cat.jpg",
    "fewshot predict pets new/ --json                 # also --jsonl, --csv",
    "find photos -name '*.jpg' | fewshot predict pets --from-file - --jsonl",
    "fewshot predict pets new/ --revision 41          # with an earlier version of the task"))
def predict(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals  # one per CLI option
    name: str = TASK_ARG,
    paths: list[str] = typer.Argument(None, metavar="IMAGE", help="Image files, folders or http(s) URLs",
                                      show_default=False),
    from_file: Path | None = typer.Option(None, "--from-file", help="Read more paths or URLs, one per line, from "
                                                                     "this file ('-' for stdin)"),
    as_json: bool = typer.Option(False, "--json", help="Print a JSON list, once every image is classified"),
    as_jsonl: bool = typer.Option(False, "--jsonl", help="Print one JSON object per image as each batch finishes"),
    as_csv: bool = typer.Option(False, "--csv", help="Print CSV: one row per image"),
    top: int = typer.Option(3, min=1, help="Scores to show per image (and to include, with --json/--jsonl)"),
    evidence: int = typer.Option(0, min=0, max=20, help="Also show this many of the most similar labelled examples "
                                                        "(with --csv, in an evidence column, as JSON)"),
    revision: int | None = typer.Option(None, help="Use this earlier version of the task (one kept for undo)"),
    root: Path | None = ROOT_OPT,
) -> None:
    """Classify images; the help text is in the decorator, to name PREDICT_CHUNK's value."""
    t = get_task(root, name)
    fmt = one_format(json=as_json, jsonl=as_jsonl, csv=as_csv)
    if not paths and from_file is None:
        usage("Give images to classify, or --from-file")
    named = _expand(paths, t.media) if paths else []
    try:
        cfg = None if revision is None else t.version(revision)
    except KeyError as e:
        fail(_error_text(e))
    _FLAGS.interrupt_note = "no task was changed"
    pipe = make_pipeline(workspace(root))
    files: list[Source] = []  # every file so far (all of them for --json, else the last batch)
    collected: list[Prediction] = []
    done = failed = 0
    sources = itertools.chain(named, _listed(from_file, t.media) if from_file is not None else [])
    first = list(itertools.islice(sources, 1))  # waits for the first line of a list, before any progress bar
    sources = itertools.chain(first, sources)
    with progress("Classifying") as update:
        while part := list(itertools.islice(sources, PREDICT_CHUNK)):
            try:
                preds = services.predict(pipe, t, _loaded(part), top_k=top if fmt in {"json", "jsonl"} else None,
                                         evidence=evidence, cfg=cfg)
            except ValueError as e:
                fail_on(e, name)
            failed += sum(p.error is not None for p in preds)
            if fmt == "json":
                files += part
                collected += preds
            else:
                _output_predictions(part, preds, fmt, top, header=done == 0, evidence=evidence > 0)
            done += len(part)
            update(done, len(named) if from_file is None else None)
    if not done:
        fail(f"No {things(t.media)} to classify")
    if fmt == "json":
        _output_predictions(files, collected, fmt, top)
    if failed:
        fail(f"{failed} of {things(t.media, done)} could not be read")


def _listed(from_file: Path, media: str = "image") -> Iterator[Source]:
    """The images a --from-file list names, read line by line as it arrives (``-``: stdin): URLs,
    files (a missing one too, so it gets an error row) and the images in folders."""
    if str(from_file) == "-":
        if cli_common.stdin_is_terminal():
            say("Reading image paths from stdin, one per line; Ctrl-D to finish")
        yield from _named_in(cli_common.stdin("the list of images"), media)
        return
    try:
        f = from_file.open(encoding="utf-8", errors="surrogateescape")  # names that aren't UTF-8 as on disk
    except OSError as e:
        fail(f"Can't read {from_file}: {e.strerror or e}")
    with f:
        yield from _named_in(f, media)


def _named_in(lines: Iterable[str], media: str = "image") -> Iterator[Source]:
    for raw in lines:
        line = raw.rstrip("\r\n")  # only the line ending: a file name may start or end with spaces
        if not line.strip():
            continue
        if is_url(line):
            yield line
        elif Path(line).is_dir():
            yield from images_in(Path(line), media=media)
        else:
            yield Path(line)


def _output_predictions(files: list[Source], preds: list[Prediction], fmt: str, top: int,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                        header: bool = True, evidence: bool = False) -> None:
    """Print predictions as JSON, JSON lines, CSV (with a ``header`` row, and with ``evidence``
    an evidence column) or text."""
    if fmt == "json":
        _echo_json([{"file": _shown(f), **p.to_dict()} for f, p in zip(files, preds, strict=True)])
    elif fmt == "jsonl":
        for f, p in zip(files, preds, strict=True):
            typer.echo(json.dumps({"file": _shown(f), **p.to_dict()}))
    elif fmt == "csv":
        columns = ["file", "label", "labels", "top_label", "confidence", "similarity", "rejected", "error", "scores"]
        write_csv(columns + ["evidence"] * evidence,
                  [_csv_row(f, p, top, evidence) for f, p in zip(files, preds, strict=True)], header)
    else:
        _print_predictions(files, preds, top)


def _csv_row(f: Source, p: Prediction, top: int, evidence: bool) -> list[object]:
    """One CSV row. An unreadable image's top label, confidence and similarity are empty, as they
    are null in JSON. The evidence column holds the evidence as JSON (as ``--json`` gives it), since
    a class name may hold any separator."""
    unread = p.error is not None
    row: list[object] = [_shown(f), p.label or "", ";".join(p.labels), "" if unread else p.top_label,
                         "" if unread else f"{p.confidence:.4f}", "" if unread else f"{p.similarity:.4f}",
                         p.rejected, p.error or "", ";".join(f"{c}={v:.4f}" for c, v in list(p.scores.items())[:top])]
    if evidence:
        row.append("" if unread else json.dumps(p.evidence, ensure_ascii=False))
    return row


def _shown(f: Source) -> str:
    """A file or URL as output names it, as valid Unicode: a file name that isn't UTF-8 is read
    one path component at a time by ``folders.readable_name``, as the library reads a ``source``."""
    if isinstance(f, str):
        return readable_name(f)
    return os.sep.join(readable_name(part) for part in str(f).split(os.sep))


def _loaded(files: list[Source]) -> list[services.Blob]:
    """Files as they are (the pipeline reads them a few at a time) and URLs downloaded, several at
    a time; a URL that can't be fetched carries its error."""
    urls = [f for f in files if isinstance(f, str)]
    fetched = iter(services.fetch_urls(urls, MAX_DOWNLOAD) if urls else [])
    return [services.Blob(str(f), f) if isinstance(f, Path) else next(fetched) for f in files]


def _print_predictions(files: list[Source], preds: list[Prediction], top: int) -> None:
    for f, p in zip(files, preds, strict=True):
        if p.error is not None:
            typer.secho(f"{f}: error: {p.error}", fg="yellow", err=True)
            continue
        best = list(p.scores.items())[:top]
        label = ", ".join(p.labels) if p.label is not None else f"unknown (closest: {p.top_label})" + (
            f"; matches {', '.join(p.labels)}" if p.labels else "")
        scores = "  ".join(f"{c}={v:.2f}" for c, v in best)
        typer.echo(f"{f}: {label}  sim={p.similarity:.3f}  {scores}")
        for e in p.evidence:
            typer.echo(f"    like {e['id'][:ID_LEN]} ({e['label']}, sim={e['similarity']:.3f})")


# ---- watch -------------------------------------------------------------------------
WATCH_SETTLE = 30.0  # seconds after its last change that an unreadable file is given up on
WATCH_MAX_BACKOFF = 300.0  # longest wait before trying again to move a file that couldn't be moved


@commands.command(rich_help_panel="Predicting", help=f"""Sort images into class folders as they arrive in FOLDER.

    Each image is classified and moved to OUT/<class>/, and logged as a JSON line in
    OUT/predictions.jsonl.

    A file is handled once its size and modification time have stayed the same for one interval
    and it was last changed at least an interval ago (so half-copied files wait); one that can't
    be read yet is retried until it is {WATCH_SETTLE:g} seconds old, then goes to _error. A class
    name too long for a folder name is cut short and ended by a hash. The task is re-read for each
    batch of files, so labelling more examples improves the sorting as it runs. With --once, exits 1
    if any file went to _error or couldn't be moved. Ctrl-C stops it.""", epilog=examples(
    "fewshot watch pets ./incoming --out ./sorted",
    "fewshot watch pets ./incoming --out ./sorted --copy --once --min-confidence 0.8"))
def watch(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals  # one per CLI option
    name: str = TASK_ARG,
    folder: Path = typer.Argument(..., metavar="FOLDER", help="Folder new images arrive in", show_default=False),
    out: Path = typer.Option(..., help="Where images go: OUT/<class>/, OUT/_unknown/ (rejected or not confident "
                                       "enough) or OUT/_error/ (a class named _unknown, _error or "
                                       "predictions.jsonl, in any case, goes to OUT/_class_<name>/)"),
    copy: bool = typer.Option(False, "--copy", help="Copy instead of moving (then each file is handled once per run)"),
    min_confidence: float | None = typer.Option(None, min=0, max=1,
                                                help="Below this, an image goes to _unknown"),
    interval: float = typer.Option(2.0, min=0.1, help="Seconds between looks at the folder"),
    once: bool = typer.Option(False, "--once", help="Handle what is there now and stop"),
    root: Path | None = ROOT_OPT,
) -> None:
    """Sort arriving images; the help text is in the decorator, to name WATCH_SETTLE's value."""
    if not folder.is_dir():
        fail(f"Not a directory: {folder}")
    ws = workspace(root)
    media = get_task(root, name).media
    pipe = make_pipeline(ws)
    last: dict[Path, tuple[int, int]] = {}  # files seen in the last look, and their sizes and mtimes
    done: set[Path] = set()  # with --copy, files already copied
    retry = Backoff(interval)
    failed = 0  # with --once, files that went to _error or couldn't be moved
    try:
        while True:
            sizes = _sizes(folder, media)
            ready = [f for f, n in sizes.items() if f not in done and n[0] > 0 and not retry.waiting(f)
                     and (once or (last.get(f) == n and _settled(n[1] / 1e9, interval)))]
            last, done = sizes, done & sizes.keys()  # forget files that went away
            retry.keep(sizes.keys())
            try:
                handled, failed = _sort_files(ws, pipe, name, ready, out, copy, min_confidence,
                                              settle=0 if once else WATCH_SETTLE, retry=retry) if ready else (set(), 0)
                done |= handled
            except NotReady as e:  # the task can't predict yet (no examples): wait for some
                if once:
                    fail_on(e, name)
                note(f"Waiting: {e}")
            except ValueError as e:  # can't ever predict as set up (a bad device, a model that won't load)
                fail_on(e, name)
            if once:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        say("Stopped")
        return
    if failed:  # --once: as predict does, a partial failure exits 1
        fail(f"{failed} of {things(media, len(ready))} could not be read or moved")


class Backoff:
    """When to try again to move files whose move failed: after ``interval`` seconds, then twice
    as long after each further failure, up to ``WATCH_MAX_BACKOFF``."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._failed: dict[Path, tuple[int, float]] = {}  # file -> (failures, when to try next)

    def failed(self, f: Path) -> float:
        """Note that moving ``f`` failed again; returns the seconds until it is tried again."""
        n = self._failed.get(f, (0, 0.0))[0] + 1
        wait: float = min(self.interval * 2.0 ** (n - 1), WATCH_MAX_BACKOFF)
        self._failed[f] = (n, time.monotonic() + wait)
        return wait

    def succeeded(self, f: Path) -> None:
        """Forget ``f``'s failures."""
        self._failed.pop(f, None)

    def waiting(self, f: Path) -> bool:
        """Whether ``f`` failed lately and isn't due to be tried again yet."""
        return f in self._failed and time.monotonic() < self._failed[f][1]

    def keep(self, files: Iterable[Path]) -> None:
        """Forget the files not among ``files`` (gone from the folder)."""
        present = set(files)
        self._failed = {f: v for f, v in self._failed.items() if f in present}


def _sizes(folder: Path, media: str = "image") -> dict[Path, tuple[int, int]]:
    """The images (or audio files) in ``folder`` with their sizes and modification times (in ns),
    skipping any gone since they were listed."""
    out = {}
    for f in images_in(folder, recursive=False, media=media):
        try:
            st = f.stat()
        except OSError:
            continue
        out[f] = (st.st_size, st.st_mtime_ns)
    return out


def _sort_files(ws: Workspace, pipe: Pipeline, name: str, files: list[Path], out: Path,  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
                copy: bool, min_confidence: float | None, settle: float, retry: Backoff) -> tuple[set[Path], int]:
    """Classify ``files`` with the task's current version and move (or copy) each into its folder
    under ``out``, appending a JSON line per file to ``out/predictions.jsonl``. Returns the files
    handled, and how many went to _error or couldn't be moved. An unreadable file changed less
    than ``settle`` seconds ago may still be arriving and is left for next time; a file that
    can't be moved is noted in ``retry``, to wait before trying again. Raises ``NotReady`` if the
    task can't predict yet (no examples), and ``ValueError`` if it can't predict as set up."""
    try:
        preds = pipe.predict(ws.get(name), files)
    except KeyError:
        fail(f"Task {name!r} is gone (renamed or deleted); stopping")
    handled = set()
    failed = 0
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "a", encoding="utf-8") as log:
        for f, p in zip(files, preds, strict=True):
            try:
                if p.error and not _settled(f.stat().st_mtime, settle):
                    continue
                dest = _place(f, out / _folder_for(p, min_confidence), copy)
            except OSError as e:  # removed meanwhile, or the destination can't be written
                typer.secho(f"{f.name}: {e}; trying again in {retry.failed(f):g} s", fg="yellow", err=True)
                failed += 1
                continue
            failed += p.error is not None
            retry.succeeded(f)
            handled.add(f)
            log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "file": _shown(f), "to": _shown(dest),
                                  "task": name, **p.to_dict()}) + "\n")
            typer.echo(f"{f.name} -> {dest.parent.name}")
    return handled, failed


WATCH_RESERVED = {"_unknown", "_error", "predictions.jsonl"}  # watch's own names in OUT
CLASS_PREFIX = "_class_"  # put before a class name that would be one of them
MAX_FOLDER_BYTES = 255  # the longest file name most filesystems take, in UTF-8 bytes
HASH_LEN = 8  # hex digits of a class name's hash ending a folder name cut short


def _folder_for(p: Prediction, min_confidence: float | None) -> str:
    """The folder under OUT a prediction sends its image to: its class's, except that a class
    named like one of watch's own, in any case (or like such a folder, starting with
    CLASS_PREFIX), goes to CLASS_PREFIX + its name, so no class shares a folder with another or
    with watch's own; see ``class_folder`` for a name too long to be a folder's."""
    unsure = p.rejected or (min_confidence is not None and p.confidence < min_confidence)
    if p.error:
        return "_error"
    if unsure or not p.label:
        return "_unknown"
    folded = p.label.casefold()
    own = folded in WATCH_RESERVED or folded.startswith(CLASS_PREFIX)
    return class_folder(CLASS_PREFIX + p.label if own else p.label)


def class_folder(name: str) -> str:
    """``name`` as a folder name: itself, or if it is longer than ``MAX_FOLDER_BYTES`` in UTF-8
    (a class name of 100 Chinese characters is 300 bytes), cut to fit (between characters) and
    ended by ``~`` and ``HASH_LEN`` hex digits of its hash, so different long names stay apart."""
    raw = name.encode("utf-8")
    if len(raw) <= MAX_FOLDER_BYTES:
        return name
    digest = hashlib.sha256(raw).hexdigest()[:HASH_LEN]
    return raw[:MAX_FOLDER_BYTES - HASH_LEN - 1].decode("utf-8", "ignore") + "~" + digest


def _settled(mtime: float, seconds: float) -> bool:
    """Whether a file last changed at ``mtime`` (epoch seconds) has been left alone ``seconds``. A
    time in the future (a camera's or file server's clock ahead, a zip's local times) counts as
    settled, else the file would wait until the clock caught up."""
    age = time.time() - mtime
    return age >= seconds or age < 0


def _place(f: Path, folder: Path, copy: bool) -> Path:
    """Move (or copy) ``f`` into ``folder`` under a free name; returns where it went."""
    dest = _free_name(folder / f.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(f, dest)
        return dest
    try:
        os.rename(f, dest)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        _move_across(f, dest)
    return dest


def _move_across(f: Path, dest: Path) -> None:
    """Move ``f`` to ``dest`` on another filesystem: copy it to a hidden temporary name beside
    ``dest``, and only if ``f`` is unchanged since (size and modification time: a writer may still
    be at it) rename the copy into place and delete ``f``. Otherwise the copy is removed and
    ``OSError`` raised, leaving ``f`` for a later look."""
    before = f.stat()
    tmp = dest.with_name(f".fewshot-{uuid.uuid4().hex[:12]}.tmp")  # short: dest's own name may be at the limit
    try:
        shutil.copy2(f, tmp)
        after = f.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise OSError(errno.EAGAIN, "changed while it was being moved; left for the next look")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    f.unlink()


def _free_name(path: Path) -> Path:
    """``path``, or ``name-1.ext``, ``name-2.ext``... if it is taken: files are never overwritten."""
    n = 0
    candidate = path
    while candidate.exists():
        n += 1
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
    return candidate
