"""Helpers shared by the command-line modules: the command classes, options, messages, errors,
task lookup, inputs and output."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
import time
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, get_args
from urllib.parse import urlsplit

import typer
from typer.core import TyperCommand, TyperGroup

from . import services
from .classifiers import NotReady
from .embedders import report_loading
from .exceptions import ClassNameNearMiss
from .fetch import fetch_url, is_url
from .folders import deleted_meanwhile, image_files, moved_meanwhile, readable_name
from .inbox import ALREADY_LABELLED
from .services import Added, Blob
from .store import Task, Workspace
from .text import closest

if TYPE_CHECKING:
    from .pipeline import Pipeline

MAX_DOWNLOAD = 50 * 1024 * 1024  # largest image fetched from a URL
CropSearch = Literal["auto", "off", "combined", "best"]  # TaskConfig.crop_search
ClassifierName = Literal["gda", "knn", "logreg", "prototype"]  # classifiers.CLASSIFIERS (a test keeps them equal)
CLASSIFIER_LIST = " | ".join(get_args(ClassifierName))
InboxSort = Literal["uncertain", "confident", "novel", "added"]  # Pipeline.inbox_suggestions's orders
JSON_OPT = typer.Option(False, "--json", help="Print JSON")
ROOT_HELP = "Workspace directory [default: $FEWSHOT_HOME, else ./fewshot_data]"
ROOT_OPT = typer.Option(None, "--root", help=ROOT_HELP)  # FEWSHOT_HOME is read by the Workspace itself
DEVICE_HELP = ("Torch device models run on, e.g. cpu, cuda:1, mps [default: $FEWSHOT_DEVICE, else CUDA, then "
               "Apple's GPU, then the CPU]")
TASK_ARG = typer.Argument(..., metavar="TASK", help="Task name; see `fewshot list`", show_default=False)
CLASS_ARG = typer.Argument(..., metavar="CLASS", help="Class name", show_default=False)
IMAGES_ARG = typer.Argument(..., metavar="IMAGE", help="Image files, folders or http(s) URLs", show_default=False)
IDS_ARG = typer.Argument(..., metavar="ID", help="Example ids, or unique prefixes of 4+ characters",
                         show_default=False)
INBOX_IDS_ARG = typer.Argument(..., metavar="ID", help="Inbox image ids, or unique prefixes of 4+ characters",
                               show_default=False)
STRICT_OPT = typer.Option(False, "--strict", help="Exit 1 if any image was skipped as already there")
NEW_CLASS_OPT = typer.Option(False, "--new-class", help="Create CLASS even if its name is close to an existing "
                                                       "class's (without it, a near miss such as 'beagel' for "
                                                       "'Beagle' is refused as a likely typo)")
CLASSIFIER_HELP = ("How examples are turned into predictions: gda (Gaussian discriminant analysis), prototype, "
                   "knn or logreg")
ID_LEN = 12  # characters of an id shown in human output; any unique prefix of 4+ is accepted as input

# Exit statuses: 1 when the command failed (or failed for some of its inputs), 2 for a usage error
# (options that don't go together, missing arguments), as for the usage errors Typer reports itself;
# 130 when interrupted (Ctrl-C).
FAILED, USAGE, INTERRUPTED = 1, 2, 130
PANELS = ("Tasks", "Labelling", "Predicting", "Evaluating", "Maintenance", "Server")  # the root help's sections
HELP_OPTIONS: dict[str, Any] = {"help_option_names": ["-h", "--help"]}


@dataclass
class Flags:
    """Options that hold for the whole run: set by the root command and by each command's own
    -q/--debug/--device (and --root, which each command takes as an argument)."""

    quiet: bool = False
    debug: bool = False
    device: str | None = None  # --device (FEWSHOT_DEVICE alone isn't copied here)
    root: Path | None = None  # --root given before the command
    interrupt_note: str = ""  # what to say after "Interrupted"; set by commands that know what was saved
    # Whether the last command ran with --debug (or FEWSHOT_DEBUG), kept after it ends (and resets
    # the rest) for ``cli.main``, which handles the errors it raised; see ``debugging``.
    ran_with_debug: bool = False

    def reset(self) -> None:
        """Back to the defaults."""
        self.quiet = self.debug = self.ran_with_debug = False
        self.device = self.root = None
        self.interrupt_note = ""

    def debugging(self) -> bool:
        """Whether tracebacks are shown: --debug (or FEWSHOT_DEBUG) given to the command running, or
        to the one that just ended (whose error ``cli.main`` is handling)."""
        return self.debug or self.ran_with_debug


FLAGS = Flags()


def shared_options() -> list[Any]:
    """The -q/--quiet, --debug and --device options every command takes (the root command too),
    as Typer makes them."""
    holder = typer.Typer(add_completion=False)

    @holder.command()
    def options(  # pragma: no cover  # never run: only its parameters are used
        quiet: bool = typer.Option(False, "-q", "--quiet", envvar="FEWSHOT_QUIET", show_envvar=True,
                                   help="Print no status messages, only results and errors"),
        debug: bool = typer.Option(False, "--debug", envvar="FEWSHOT_DEBUG", show_envvar=True,
                                   help="Show tracebacks and the warnings of the libraries used"),
        device: str | None = typer.Option(None, "--device", help=DEVICE_HELP),
    ) -> None:
        del quiet, debug, device

    return list(typer.main.get_command(holder).params)


class Command(TyperCommand):
    """A command with the shared options, and a clean exit (status 130) when interrupted."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.params.extend(shared_options())

    def invoke(self, ctx: Any) -> Any:
        FLAGS.quiet |= ctx.params.pop("quiet")  # a command's option adds to the root's, never turns it off
        FLAGS.debug |= ctx.params.pop("debug")
        FLAGS.device = ctx.params.pop("device") or FLAGS.device  # after the command wins over before it
        before = os.environ.get("FEWSHOT_DEVICE")
        try:
            if FLAGS.device:
                check_device()  # now, even for a command whose embeddings are all cached
                os.environ["FEWSHOT_DEVICE"] = FLAGS.device  # where the library reads it
            with library_output():
                return super().invoke(ctx)
        except KeyboardInterrupt:
            interrupted()
        finally:
            if before is None:
                os.environ.pop("FEWSHOT_DEVICE", None)
            else:
                os.environ["FEWSHOT_DEVICE"] = before
            debug = FLAGS.debug
            FLAGS.reset()  # back to the defaults for whatever runs next in this process
            FLAGS.ran_with_debug = debug


QUIET_LOGGERS = ("huggingface_hub", "timm", "open_clip", "httpx", "urllib3", "PIL")  # chatty libraries


@contextlib.contextmanager
def library_output() -> Iterator[None]:
    """While a command runs: model loads and downloads announced, and (without --debug) the
    warnings and log messages of the libraries used hidden."""
    report_loading(say)
    levels = {name: logging.getLogger(name).level for name in QUIET_LOGGERS}
    with warnings.catch_warnings():
        if not FLAGS.debug:
            warnings.filterwarnings("ignore", module=r"(?!fewshot)")
            for name in QUIET_LOGGERS:
                logging.getLogger(name).setLevel(logging.ERROR)
        try:
            yield
        finally:
            report_loading(None)
            for name, level in levels.items():
                logging.getLogger(name).setLevel(level)


def interrupted() -> NoReturn:
    """Say that Ctrl-C stopped the command (and, where the command knows, what it had saved); exit 130."""
    typer.echo("\nInterrupted" + (f"; {FLAGS.interrupt_note}" if FLAGS.interrupt_note else ""), err=True)
    raise typer.Exit(INTERRUPTED)


class Group(TyperGroup):
    """A group of commands whose help lists them under their ``rich_help_panel`` headings (which
    Typer shows only with Rich markup on), each with the first sentence of its help in full."""

    def format_commands(self, ctx: Any, formatter: Any) -> None:
        panels: dict[str, list[tuple[str, str]]] = {}
        for name in self.list_commands(ctx):
            cmd = self.get_command(ctx, name)
            if cmd is not None and not cmd.hidden:
                panel = getattr(cmd, "rich_help_panel", None) or "Commands"
                panels.setdefault(panel, []).append((name, cmd.get_short_help_str(limit=1000)))
        for panel in sorted(panels, key=lambda p: PANELS.index(p) if p in PANELS else len(PANELS)):
            with formatter.section(panel):
                formatter.write_dl(panels[panel])


class App(typer.Typer):
    """A Typer app whose commands take -h as well as --help and the shared options."""

    def command(self, name: str | None = None, *, cls: type[TyperCommand] | None = None,
                context_settings: dict[Any, Any] | None = None, **kwargs: Any) -> Callable[[Any], Any]:
        return super().command(name, cls=cls or Command, context_settings={**HELP_OPTIONS, **(context_settings or {})},
                               **kwargs)


def command_group(help_text: str, epilog: str | None = None) -> App:
    """A group of commands. Help is printed as written: with Rich markup on, Typer would take
    ``[default: ...]`` and any other text in brackets for markup and drop it."""
    return App(help=help_text, epilog=epilog, no_args_is_help=True, rich_markup_mode=None, cls=Group,
               context_settings=HELP_OPTIONS)


def examples(*lines: str) -> str:
    """A help epilog of example command lines, printed as written (``\\b`` stops Click rewrapping them)."""
    return "\b\nExamples:\n" + "\n".join(f"  {line}" for line in lines)


def classifier_names(names: list[str]) -> list[str]:
    """Check a repeatable --classifier option's values (Typer can't make a list of choices)."""
    for n in names:
        if n not in get_args(ClassifierName):
            raise typer.BadParameter(f"{n!r} is not one of " + ", ".join(map(repr, get_args(ClassifierName))))
    return names


# ---- messages -----------------------------------------------------------------
def say(msg: str) -> None:
    """Print a status message (what a command did, or a hint) on stderr, unless --quiet."""
    if not FLAGS.quiet:
        typer.echo(msg, err=True)


def note(msg: str) -> None:
    """Print a warning on stderr (in yellow), unless --quiet."""
    if not FLAGS.quiet:
        typer.secho(msg, fg="yellow", err=True)


def fail(msg: str, code: int = FAILED) -> NoReturn:
    """Print ``msg`` as an error and exit with status ``code`` (1: the command failed); with
    --debug, after the traceback of the exception being handled, if any."""
    if FLAGS.debug and sys.exc_info()[1] is not None:
        traceback.print_exc()
    typer.secho(f"Error: {msg}", fg="red", err=True)
    raise typer.Exit(code)


def usage(msg: str) -> NoReturn:
    """Print ``msg`` as an error and exit with status 2: the command was called wrongly."""
    fail(msg, USAGE)


def error_text(e: Exception) -> str:
    """The readable message of an error: for a KeyError its first argument, not its repr."""
    return str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)


MODEL_ERRORS = ("Could not load embedder", "Bad embedder spec", "Unknown embedder backend", "Embedder spec is empty")


def explained(e: Exception, task: str = "TASK") -> str:
    """The message of ``e`` with the next step to take, for the errors that have one."""
    msg = error_text(e)
    if isinstance(e, NotReady):
        return (f"{msg}; add examples with `fewshot add {task} CLASS FILE...` or describe classes with "
                f"`fewshot class add {task} CLASS --desc ...`")
    if msg.startswith("Task has no examples"):
        return f"{msg}; add some with `fewshot add {task} CLASS FILE...` or `fewshot import {task} FOLDER`"
    if msg.startswith(MODEL_ERRORS) and "HF_HUB_OFFLINE" not in msg:
        return f"{msg}; see `fewshot models`"
    return msg


def fail_on(e: Exception, task: str = "TASK") -> NoReturn:
    """Fail with ``e``'s message and the next step to take (see ``explained``)."""
    fail(explained(e, task))


def did_you_mean(name: str, names: Sequence[str]) -> str:
    """``"; did you mean 'x'?"`` for the names closest to ``name`` (the same but for case first), or ``""``."""
    close = closest(name, names)
    return f"; did you mean {' or '.join(map(repr, close))}?" if close else ""


def check_new_class(t: Task, label: str, new_class: bool) -> bool:
    """Before labelling images as ``label``: whether it is a new class. Unless ``new_class``, a
    new name close to an existing class's is refused as a likely typo (see
    ``services.check_new_class``)."""
    try:
        return services.check_new_class(t, label, new_class)
    except ClassNameNearMiss as e:
        fail(f"{e} Pass --new-class to create it")


def check_class(t: Task, label: str) -> None:
    """Exit with an error (and the closest names) unless ``t`` has class ``label``."""
    if label not in t.class_names():
        fail(f"No class {label!r} in {t.name}{did_you_mean(label, t.class_names())}; see `fewshot class ls {t.name}`")


def stdin_is_terminal() -> bool:
    """Whether stdin is a terminal (someone to ask, or to tell what is read from it); not when it
    is closed (``<&-``, where ``sys.stdin`` is None)."""
    return sys.stdin is not None and sys.stdin.isatty()


def stdin(what: str) -> Any:
    """``sys.stdin``, to read ``what`` from; exit with an error if it is closed (``<&-``, where
    ``sys.stdin`` is None)."""
    if sys.stdin is None:
        fail(f"Can't read {what} from stdin: it is closed; give a file, or redirect it, e.g. `< FILE`")
    return sys.stdin


def stdout_is_terminal() -> bool:
    """Whether stdout is a terminal (a person reading, not a program or a file); not when it is
    closed (``>&-``, where ``sys.stdout`` is None)."""
    return sys.stdout is not None and sys.stdout.isatty()


# ---- the workspace and tasks ---------------------------------------------------------
def workspace(root: Path | None, create: bool = False) -> Workspace:
    """The workspace at ``root`` (default: the --root given before the command, else FEWSHOT_HOME,
    else ./fewshot_data). Unless ``create``
    (for commands that make tasks), a missing one isn't made: it reads as empty, so a mistyped
    --root doesn't leave a new folder behind. Making one is announced."""
    root = root or FLAGS.root
    ws = Workspace(root, create=False)
    if create and not (ws.root / "tasks").is_dir():
        ws = Workspace(root, create=True)
        say(f"Created workspace {ws.root} (set FEWSHOT_HOME or --root to use another)")
    return ws


def get_task(root: Path | None, name: str) -> Task:
    """Task ``name``, or exit with an error saying where it was looked for and what there is."""
    ws = workspace(root)
    try:
        return ws.get(name)
    except KeyError as e:
        msg = error_text(e)
        if not msg.startswith("No task"):  # there, but unreadable
            fail(msg)
        names = [p.name for p in ws.task_folders()]
        there = f"tasks: {', '.join(names[:10])}{', ...' if len(names) > 10 else ''}" if names else "no tasks"
        fail(f"No task {name!r} in {ws.root} ({there}){did_you_mean(name, names)}; run `fewshot list` "
             "or set --root/FEWSHOT_HOME")


def check_device() -> None:
    """Exit with a usage error unless the device asked for (by --device, else FEWSHOT_DEVICE) is one
    this machine has, naming the one of them that was used."""
    from .embedders import check_device as check  # pylint: disable=import-outside-toplevel  # imports torch

    device = FLAGS.device or os.environ.get("FEWSHOT_DEVICE", "").strip()
    if device:
        try:
            check(device, "--device" if FLAGS.device else "FEWSHOT_DEVICE")
        except ValueError as e:
            usage(str(e))


def make_pipeline(ws: Workspace) -> Pipeline:
    """A pipeline for ``ws``, once the device is checked (models may not be loaded at all if every
    embedding is cached, but a bad device should still be reported). Imported lazily, since it
    imports torch and `fewshot --help` should be fast."""
    from .pipeline import Pipeline  # pylint: disable=import-outside-toplevel

    check_device()
    return Pipeline(ws)


# ---- inputs ----------------------------------------------------------------------
Source = Path | str  # an image file, or an http(s) URL


def images_in(folder: Path, recursive: bool = True, media: str = "image") -> list[Path]:
    """Image (or with ``media`` "audio", audio) files under ``folder``, sorted; hidden and system
    files and folders, folders and broken links with such names are left out."""
    return image_files(folder, recursive, media)


def expand(paths: list[str], media: str = "image") -> list[Source]:
    """URLs and files named on the command line plus the images (or audio files) inside named
    folders; a path that doesn't exist is kept, to fail as an unreadable file does. Fails if
    there are none."""
    out: list[Source] = []
    for arg in paths:
        p = Path(arg)
        out += [arg] if is_url(arg) else images_in(p, media=media) if p.is_dir() else [p]
    if not out:
        fail(f"No {'images' if media == 'image' else 'audio files'} found in " + ", ".join(paths))
    return out


def read_source(src: Source) -> bytes:
    """The bytes of a file or URL; ``ValueError`` says why they couldn't be read."""
    if isinstance(src, str):
        return fetch_url(src, MAX_DOWNLOAD)
    try:
        return src.read_bytes()
    except OSError as e:
        raise ValueError(e.strerror or str(e)) from None


def source_name(src: Source) -> str:
    """The file name of a path or URL (as valid Unicode, see ``readable_name``): of a URL, the last
    part of its path, else its host; never its query, fragment or user info, which may hold
    credentials (a presigned URL's signature, say) that mustn't be stored as the image's source."""
    if isinstance(src, Path):
        return readable_name(src.name)
    url = urlsplit(src)
    return readable_name(url.path.rstrip("/").rsplit("/", 1)[-1] or url.hostname or "")


Update = Callable[..., None]  # update(done, total, stage=None)
STAGES = {"embedding": "Embedding", "evaluating": "Cross-validating fold"}  # the library's stage names, shown
PLAIN_AFTER = 3.0  # seconds after which a run without a terminal prints its progress every 10%
PLAIN_EVERY = 10.0  # seconds after which it prints its progress again anyway, if it isn't 10% further on


@contextlib.contextmanager
def progress(what: str) -> Iterator[Update]:
    """Progress on stderr while the block runs: a bar on a terminal, else (for runs longer than a
    few seconds) a line every 10%, and every ``PLAIN_EVERY`` seconds when it gets no further (its
    total grew, say, as an import's first pass reads more files), unless --quiet. Yields
    ``update(done, total, stage=None)``, where ``stage`` (``"embedding"``, ``"evaluating"`` or any
    text) replaces ``what``."""
    from rich.console import Console  # pylint: disable=import-outside-toplevel  # keeps --help fast
    from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn  # pylint: disable=import-outside-toplevel

    tty = sys.stderr is not None and sys.stderr.isatty()  # None: closed (`2>&-`), so nothing is shown
    start, shown_pct, last = time.monotonic(), {"": -1}, [0.0]  # last: when a line was printed

    with Progress(TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                  console=Console(stderr=True), transient=True, disable=not tty or FLAGS.quiet) as shown:
        tid = shown.add_task(what, total=None)

        def update(done: int, total: int | None, stage: str | None = None) -> None:
            model, _, step = (stage or "").rpartition(" ")  # compare's stages are like "2/3 embedding"
            label = STAGES.get(step, stage or what) + (f" (model {model})" if model and step in STAGES else "")
            shown.update(tid, completed=done, total=total, description=label)
            now = time.monotonic()
            if tty or FLAGS.quiet or not total or now - start < PLAIN_AFTER:
                return
            pct = 100 * done // total // 10 * 10
            if pct > shown_pct.get(label, -1) or now - last[0] >= PLAIN_EVERY:
                shown_pct[label], last[0] = max(pct, shown_pct.get(label, -1)), now
                typer.echo(f"{label} {done}/{total} ({pct}%)", err=True)

        yield update


def blobs(files: Sequence[Source], update: Update) -> Iterator[Blob]:
    """Each file or URL read (lazily, as it is needed), named by its path or URL, or why it can't
    be read; ``update`` counts them."""
    for i, f in enumerate(files):
        update(i, len(files))
        try:
            yield Blob(str(f), read_source(f), source=source_name(f))
        except ValueError as e:
            yield Blob(str(f), None, str(e))


# ---- adding images ----------------------------------------------------------------
@dataclass
class Outcome:  # pylint: disable=too-many-instance-attributes  # one count per kind of outcome
    """What adding images did, counted: ``added`` (new and moved), how many were ``moved`` from which
    classes, ``skipped`` (there already: an example of the same class, or for the inbox already
    labelled or waiting), ``failed`` (unreadable) and, for an import, the ``duplicates`` left out
    (copies of an image in another class folder), how many images were already examples but
    only ``copied`` (each copy left out, none of them added again), how many examples it ``left``
    where another process put them meanwhile, and how many files it left out as another process
    deleted their examples meanwhile (``gone``)."""

    added: int
    moved: Counter[str]
    skipped: int
    failed: int
    duplicates: int = 0
    copied: int = 0
    left: int = 0
    gone: int = 0


def report_failed(result: Added) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split the images an add left out into those already labelled (skipped) and those that
    failed, printing each failure; returns (skipped, failed)."""
    skipped = [(f, why) for f, why in result.errors if why.startswith(ALREADY_LABELLED)]
    failed = [(f, why) for f, why in result.errors if not why.startswith(ALREADY_LABELLED)]
    for f, why in failed:
        typer.secho(f"skip {f}: {why}", fg="yellow", err=True)
    return skipped, failed


def outcome(result: Added) -> Outcome:
    """Count what adding examples did (see ``Outcome``), printing each image that failed and each
    copy of an image left out and each example an import left as another process changed it."""
    skipped, failed = report_failed(result)
    for f, why in result.duplicates:
        typer.secho(f"left out {f}: {why}", fg="yellow", err=True)
    for ex, wanted, f in result.left:
        typer.secho(moved_meanwhile(f, ex.label, wanted), fg="yellow", err=True)
    for f, label in result.gone:
        typer.secho(deleted_meanwhile(f, label), fg="yellow", err=True)
    unchanged = {id(e) for e in result.unchanged} | {id(e) for e, _, _ in result.left}
    return Outcome(sum(id(e) not in unchanged for e in result.added), Counter(was for _, was in result.moved),
                   len(skipped) + len(result.unchanged), len(failed), len(result.duplicates), result.copied,
                   len(result.left), len(result.gone))


def moved_text(moved: Counter[str]) -> str:
    """``" (3 moved from Basset_Hound, 1 from Beagle)"``, or ``""`` if none moved."""
    if not moved:
        return ""
    if len(moved) == 1:
        (c, n), = moved.items()
        return f" ({n} moved from {c})"
    return f" ({moved.total()} moved: " + ", ".join(f"{n} from {c}" for c, n in sorted(moved.items())) + ")"


def things(media: str, n: int | None = None) -> str:
    """What a task of ``media`` holds, for messages: "images" or "audio files", or with ``n``
    counted ("1 image", "3 audio files")."""
    one = "image" if media == "image" else "audio file"
    return f"{one}s" if n is None else f"{n} {one}{'' if n == 1 else 's'}"


def as_copies(media: str, n: int) -> str:
    """ "1 image as a copy of one in another class" or "3 images as copies of ones in other
    classes" (or audio files), for what an import left out: each is the same image as a file
    imported into another class, or as an example of another class already."""
    if n == 1:
        return f"{things(media, n)} as a copy of one in another class"
    return f"{things(media, n)} as copies of ones in other classes"


def every(media: str, n: int) -> str:
    """ "the image is" or "all 3 images are" (or audio files), for "Nothing new" messages."""
    return f"the {things(media)[:-1]} is" if n == 1 else f"all {things(media, n)} are"


def finish_adding(o: Outcome, strict: bool, nothing: str, verb: str = "added", media: str = "image") -> None:
    """Exit as adding images should: 1 if any failed, or (with ``strict``) any were skipped or left
    out (as copies, or as another process changed them meanwhile); if nothing was added, 0 when
    all were there already (saying ``nothing``) and 1 otherwise. Copies of an image left out
    (reported as they were found) are no failure."""
    if o.added == 0 and o.failed == 0:
        say(nothing)
    if o.failed:
        fail(f"No {things(media)} were {verb}" if o.added == 0 else f"Not {verb}: {o.failed} of "
             f"{things(media, o.added + o.skipped + o.left + o.gone + o.failed)} (see above)")
    if strict and o.skipped:
        fail(f"Skipped {things(media, o.skipped)} that {'was' if o.skipped == 1 else 'were'} there already (--strict)")
    if strict and o.duplicates:
        fail(f"Left out {as_copies(media, o.duplicates)} (--strict)")
    if strict and o.left + o.gone:
        n = o.left + o.gone
        fail(f"Left {things(media, n)} as another process changed {'it' if n == 1 else 'them'} meanwhile (--strict)")


def add_files(task: Task, label: str, files: Sequence[Source]) -> Outcome:
    """Add ``files`` (paths or URLs) as examples of ``label``, skipping unreadable images and
    printing each; returns what was done."""
    undo = f"`fewshot undo {task.name}` takes them back"
    FLAGS.interrupt_note = f"{things(task.media)} stored before it are kept ({undo})"
    with progress(f"Adding to {label}") as update:
        result = services.add_examples(task, label, blobs(files, update), new_class=True)  # callers check the name
    return outcome(result)


# ---- output -----------------------------------------------------------------------
def echo_json(obj: Any) -> None:
    """Print ``obj`` as indented JSON. A write that fails (``> /dev/full``) is said to be of stdout:
    output this long fails while it is written, not when it is flushed at the end."""
    try:
        typer.echo(json.dumps(obj, indent=2))
    except OSError as e:
        if not isinstance(e, BrokenPipeError):  # a reader gone (`| head`) is quiet, as ever
            e.filename = e.filename or "stdout"
        raise


def one_format(**flags: bool) -> str:
    """The output format chosen among flags such as ``json=as_json, csv=as_csv`` (``"text"`` if
    none); giving more than one is a usage error."""
    chosen = [name for name, on in flags.items() if on]
    if len(chosen) > 1:
        names = [f"--{n}" for n in flags]
        usage(f"Give at most one of {', '.join(names[:-1])} and {names[-1]}")
    return chosen[0] if chosen else "text"


def on_off(v: bool | None) -> str:
    """A setting as shown to people: on, off or none."""
    return "none" if v is None else "on" if v else "off"


PLAIN_NUMBER = re.compile(r"-?\d+(\.\d+)?(e[-+]?\d+)?", re.IGNORECASE)  # read as that number


def csv_cell(v: Any) -> Any:
    """One CSV cell, by the rule the web UI's CSV export follows: booleans as ``true``/``false``,
    as in JSON, and text a spreadsheet would read as a formula (starting with = + - @, tab or
    carriage return, as a file or class name might) with a leading ' so it stays text; a plain
    negative number is left as it is, so it stays a number."""
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, str) and v[:1] in {"=", "+", "-", "@", "\t", "\r"} and not PLAIN_NUMBER.fullmatch(v):
        return "'" + v
    return v


def csv_line(cells: list[Any]) -> str:
    """One CSV line of ``cells`` (see ``csv_cell``), quoted as the web UI quotes them: a cell with
    a comma, quote, line break or ; (which a spreadsheet set to use ; as the separator would split,
    and whose part after it might start a formula) is quoted, its quotes doubled."""
    out = []
    for v in cells:
        s = "" if v is None else str(csv_cell(v))
        out.append(f'"{s.replace(chr(34), chr(34) * 2)}"' if any(c in s for c in '",;\n\r') else s)
    return ",".join(out)


def write_csv(header: list[str], rows: list[list[Any]], with_header: bool = True) -> None:
    """Print ``rows`` as CSV, after ``header`` unless ``with_header`` is False; see ``csv_line``
    for how cells are written. With stdout closed (``>&-``) they are dropped, as other output is."""
    if sys.stdout is None:
        return
    try:
        for row in [header] * with_header + rows:
            sys.stdout.write(csv_line(row) + "\n")
        sys.stdout.flush()  # rows printed a batch at a time reach a pipe as each batch finishes
    except OSError as e:  # as ``echo_json``: a write that fails is said to be of stdout
        if not isinstance(e, BrokenPipeError):
            e.filename = e.filename or "stdout"
        raise
