# fewshot

[![CI](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml) [![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/forrest-grover/fewshot/badges/coverage.json)](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml)

fewshot classifies images or sounds from a handful of labelled examples per class. Each file is embedded with a pretrained model and compared with your examples, so there is no training run: add, remove or relabel an example and the next prediction uses it.

The same engine and the same workspace are available as a Python library, a CLI, a REST API and a web UI.

With the default model, PE Core B/16, and only images and class names, it averages 75.6% accuracy over six image datasets at one example per class and 88.4% at sixteen ([names as text](#models-and-classifiers)). A one-line description per class raises that to 78.6% and 88.7% ([Accuracy](#accuracy)).

- [Install](#install)
- [Quickstart](#quickstart)
- [Interfaces](#interfaces): [CLI](#cli), [Python](#python), [REST API](#rest-api), [web UI](#web-ui)
- [Inbox](#inbox)
- [Models and classifiers](#models-and-classifiers)
- [Accuracy](#accuracy)
- [Audio](#audio)
- [Deploying](#deploying)
- [Reference](#reference)
- [Development](#development)

## Install

fewshot isn't on PyPI, so both ways of installing it start from a clone.

| Method | Gives you | Needs |
|---|---|---|
| Docker | the server and web UI, but no CLI on the host | Docker |
| From source | the CLI, the Python library, and the server | conda, Python 3.12 or later; Node 22 only for the web UI |

With Docker:

```bash
git clone https://github.com/forrest-grover/fewshot && cd fewshot
export FEWSHOT_TOKEN=$(openssl rand -hex 16)
docker compose up -d      # then open http://127.0.0.1:8000
echo $FEWSHOT_TOKEN       # the token the UI asks for
```

From source:

```bash
git clone https://github.com/forrest-grover/fewshot && cd fewshot
conda create -p ./.env python=3.12 nodejs=22 -c conda-forge
conda activate ./.env
# NVIDIA: cu128 as below. CPU only: https://download.pytorch.org/whl/cpu. macOS: leave out --index-url.
pip install --no-deps -c constraints.txt torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -c constraints.txt -e .
cd web && npm install && npm run build && cd ..    # only for the web UI
```

RTX 50xx cards need cu128 or later. On macOS the PyPI build of torch runs models on Apple's GPU (MPS). The commands in the rest of this README assume the environment is active.

Some models need an extra, installed the same way (`pip install -c constraints.txt -e ".[audio]"`):

| Extra | Installs | Needed for |
|---|---|---|
| `siglip` | `transformers` | the SigLIP 2 presets' tokenizer |
| `audio` | `transformers`, PyAV | the CLAP and Whisper presets, and decoding audio files |
| `dev` | pytest, ruff, mypy, pylint and others | running the checks ([Development](#development)) |

Tasks are stored in `$FEWSHOT_HOME`, which defaults to `./fewshot_data` (under Docker, the `fewshot-data` volume). Model weights download from Hugging Face the first time a model is used and are cached in `$HF_HOME` after that.

## Quickstart

The commands below need the source install. With Docker, do the same in the web UI: create a task on the home page, add a class per breed on the Examples tab and drop that breed's folder onto it, then drop the `new/` images on the Predict tab.

Any folder with one subfolder of images per class works. The run below used 5 images each of three breeds from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) in `photos/`, and three other images from it in `new/` to classify:

```console
$ ls photos new
photos:
Beagle  Persian  Pug

new:
cat1.jpg  dog1.jpg  dog2.jpg
$ fewshot create pets
Created task pets at /home/you/fewshot/fewshot_data/tasks/pets
$ fewshot import pets ./photos --shots 5
Created 3 classes in pets: Beagle, Persian, Pug
Imported 15 images into pets; pets now has 15 examples in 3 classes
$ fewshot predict pets new/
new/cat1.jpg: Persian  sim=0.942  Persian=1.00  Pug=0.00  Beagle=0.00
new/dog1.jpg: Beagle  sim=0.752  Beagle=1.00  Pug=0.00  Persian=0.00
new/dog2.jpg: Pug  sim=0.816  Pug=1.00  Beagle=0.00  Persian=0.00
```

Each line gives the predicted class, the image's similarity to that class (`sim`), and the confidence for the top classes. Status lines such as hints and model loading are left out, and the home directory is shortened.

Confidence is 1.00 here because the three breeds look nothing alike. `sim` is the number to set a threshold on ([reject_below](#models-and-classifiers)). `fewshot eval` measures accuracy by leave-one-out cross-validation on the examples and suggests that threshold:

```console
$ fewshot eval pets
leave-one-out: accuracy 1.000 on 15/15 examples, macro-F1 1.000
  top-2 1.000
Suggested --reject-below 0.729 (keeps 95% of correct predictions)
  Beagle   n=5    recall=1.00  precision=1.00   suggested threshold 0.729
  Persian  n=5    recall=1.00  precision=1.00   suggested threshold 0.772
  Pug      n=5    recall=1.00  precision=1.00   suggested threshold 0.81
```

To see the same task in the browser, run `fewshot serve` and go to http://127.0.0.1:8000. Without the web UI build, that address shows nothing and `/docs` has the API.

## Interfaces

| Interface | Start with | Reference |
|---|---|---|
| CLI | `fewshot -h` | every command takes `-h`, with examples; [CLI conventions](#cli-conventions) |
| Python | `from fewshot import Workspace, Pipeline` | [Python details](#python-details) |
| REST API | `fewshot serve`, then `/api` | `/docs` (interactive) and `/openapi.json` on the running server; [Routes](#routes), [Errors](#errors) |
| Web UI | `fewshot serve`, then http://127.0.0.1:8000 | press `?` in the UI for its keyboard shortcuts |

All four read and write the same workspace when they share `$FEWSHOT_HOME`, so a task made in the UI can be evaluated from the CLI while the server runs.

### CLI

`fewshot -h` lists the commands by topic. The ones used most:

```bash
fewshot create pets-l --embedder openclip:PE-Core-L-14-336@meta   # a new task; default: PE Core B/16
fewshot import pets ./photos --shots 5        # ./photos/<class>/<image>, at most 5 per class
fewshot add pets Beagle a.jpg b.jpg           # also folders and http(s) URLs
fewshot class describe pets "a photo of a {}, a type of pet"
fewshot eval pets --apply-class-thresholds    # cross-validate, then set per-class thresholds
fewshot predict pets new/ --jsonl             # also --json, --csv, --top, --evidence
fewshot config pets --classifier knn --param k=3 --reject-below 0.7
fewshot undo pets                             # and redo
```

`fewshot watch` sorts files into class folders as they arrive, and `fewshot export` and `import-task` move a task between machines. Output streams, exit codes and the other flags are under [CLI conventions](#cli-conventions).

### Python

```python
from fewshot import Workspace, Pipeline

ws = Workspace("./fewshot_data")
task = ws.create("pets")                                  # PE Core B/16, gda
task.add_examples_from_dir("./photos", shots=5)           # ./photos/<class>/<image>
for p in Pipeline(ws).predict(task, ["new/cat1.jpg", "new/dog1.jpg"]):
    print(p.label, round(p.confidence, 2))                # Persian 1.0 / Beagle 1.0
```

A prediction also has `.similarity` and `.scores`. To call a running server instead, `fewshot.client.Client` needs only the standard library. Both are covered under [Python details](#python-details), along with plugging in your own model.

### REST API

`fewshot serve` serves the API under `/api`, with interactive docs at `/docs` and the schema at `/openapi.json`.

```bash
B=http://127.0.0.1:8000/api   # with a token, add -H "Authorization: Bearer $FEWSHOT_TOKEN"
curl -s -X POST $B/tasks -H 'Content-Type: application/json' -d '{"name": "pets"}'
curl -s -X POST $B/tasks/pets/examples -F label=Beagle -F files=@beagle1.jpg -F files=@beagle2.jpg
curl -s -X POST $B/tasks/pets/examples -F label=Persian -F files=@persian1.jpg -F files=@persian2.jpg
curl -s -X POST "$B/tasks/pets/predict?top_k=2" -F files=@new.jpg
curl -s -i -X POST $B/tasks/pets/evaluate/jobs   # 202, Location: /api/jobs/JOB_ID
curl -s $B/jobs/JOB_ID                          # poll until status is done; result is the report
```

Uploads are deduplicated by content hash, so sending the same images twice is safe. Evaluation and model comparison run as background jobs. Every error is a JSON problem with a stable `code`, listed under [Errors](#errors).

### Web UI

The home page lists every task with its size, inbox, the accuracy of its last evaluation, and warnings such as classes with too few examples. Inside a task:

| Tab | What it does |
|---|---|
| Examples | drop or paste images onto a class, drag thumbnails between classes, tag, search and filter |
| Inbox | label unlabelled images from the model's suggestions ([Inbox](#inbox)) |
| Predict | drop, paste or (with `--allow-urls`) link images, and see the most similar examples behind each answer |
| Evaluate | accuracy, a confusion matrix, suggested thresholds, near-duplicate examples, and "Compare models" |
| Settings | model, classifier, thresholds, rename, duplicate, export |

Number keys 1–9 move selected examples to that class, Ctrl+Z undoes and Ctrl+Shift+Z redoes. Large drops upload in batches with a progress bar and a Cancel button.

## Inbox

Each task has an inbox for images that aren't labelled yet. The model suggests a class for each, and the inbox can be sorted four ways:

| Sort | First | Use it to |
|---|---|---|
| `uncertain` | the images the model is least sure about | label the ones that teach it the most |
| `confident` | the most confident suggestions | accept many at once |
| `novel` | images least like any example | find kinds of image the task doesn't cover yet |
| `added` | the order they were added | work through a batch |

```bash
fewshot inbox add pets ./unlabelled/
fewshot inbox ls pets --sort uncertain        # each item's id and suggestion
fewshot inbox accept pets 3f2a9c01 7be41d22 --label Beagle
fewshot inbox accept pets --min-confidence 0.9
fewshot inbox dismiss pets 5c0e11aa
```

On the Inbox tab, Enter accepts the highlighted suggestion, 1–9 label it as that class and Delete dismisses it. "Accept N suggestions" labels everything above a confidence. Accepted images become examples, so the suggestions for the rest update straight away. Every step can be undone, and the inbox is included in exports.

## Models and classifiers

A task has one embedder, set when it is created and changeable later. The presets:

| Preset | Spec | Text | Notes |
|---|---|---|---|
| PE Core B/16 | `openclip:PE-Core-B-16@meta` | yes | the default |
| PE Core L/14, 336 px | `openclip:PE-Core-L-14-336@meta` | yes | most accurate preset; about 4x slower than B/16 |
| SigLIP 2 B/16, 256 px | `openclip:ViT-B-16-SigLIP2-256@webli` | yes | close to PE Core B/16; reads descriptions in many languages; needs `siglip` |
| CLIP ViT-B/32 | `openclip:ViT-B-32@laion2b_s34b_b79k` | yes | smallest download |
| DINOv2 ViT-S/14 | `timm:vit_small_patch14_dinov2.lvd142m` | no | can suit images unlike web photos |
| DINOv2 ViT-L/14 | `timm:vit_large_patch14_dinov2.lvd142m` | no | |
| CLAP | `clap:laion/larger_clap_general` | yes | audio: sounds ([Audio](#audio)); needs `audio` |
| Whisper small | `whisper:openai/whisper-small` | no | audio: speech ([Audio](#audio)); needs `audio` |

A spec is `backend:model@pretrained`, and any `openclip:`, `timm:`, `clap:` or `whisper:` spec works, not only the presets. `fewshot models` prints the presets. Through the API, callers can only choose presets, registered embedders and ones a task already uses, unless the server runs with `--allow-any-model`.

To pick one for your own data, compare them on a task's labelled examples with "Compare models" on the Evaluate tab or `fewshot compare pets --presets`. Each model is cross-validated with the task's other settings. Nothing changes until you switch with "Use this model" or `fewshot config pets --embedder ...`.

The classifier turns the examples into predictions:

| Classifier | How it scores an image |
|---|---|
| `gda` (default) | class means with a shared covariance, shrunk towards a sphere when examples are few |
| `prototype` | cosine similarity to each class's mean embedding |
| `knn` | similarity-weighted vote of the k nearest examples |
| `logreg` | logistic regression trained on the examples |

A class can have examples, a text description, or both. With a model that reads text, the description adds a text score to each class, so a task with descriptions and no images is zero-shot classification. A class with examples but no description is described by its name ("a photo of a Beagle.") when the names classify the examples better than chance. Names that don't, such as `K-104`, usually fail that test and aren't used. On the six benchmark datasets with PE Core B/16, names take accuracy at one example per class from 56.1% to 75.6%, and at sixteen from 87.3% to 88.4%. Turn this off with `fewshot config TASK --no-names`.

`reject_below` answers "unknown" when an image's similarity to its predicted class is below a threshold. Use similarity for this, not confidence, which can be 1.00 for an image of a class the task doesn't contain. Evaluation suggests a threshold that a new image of a class reaches 95% of the time, for the task and for each class with at least 5 correct held-out predictions. With one class and a threshold, a task works as an in-or-out detector.

<details>
<summary>How <code>gda</code> uses descriptions and names, and calibrates confidence</summary>

`gda` shrinks its covariance by D/(D + dof), where D is the embedding size and dof is images minus classes. With one image per class it is a nearest-mean classifier, and with many it uses how each class spreads.

With descriptions, each class mean is pulled towards its description, as if the description were λ more images. λ is set per task by empirical Bayes, so it is large when images are few or scattered and fades as they accumulate. The pull is skipped when the descriptions don't pick out their own classes' images better than chance (p < 0.05). With shuffled descriptions, skipping it keeps held-out accuracy at 2 images per class at 28.6% where it would fall to 22.6% (PE Core B/16).

The test for using class names as text is a permutation test over the classes when 4 or more are named. With fewer it is a binomial test over the examples, which passes codes more often than 5% when a class's images look alike. This is deliberate: names that pass this way cost at most 0.1 points on Pets, DTD and EuroSAT, and a stricter test could never pass a 2-class task, which loses what real names add (2 classes at 4 examples each: DTD 94.7% to 97.6%).

The weight of the images against the text is chosen per task by leave-one-out cross-entropy on the examples. `text_weight` multiplies the text's share on top of that: 1 keeps the tuned balance and values near 0 fit almost as without text. Every fit also scales the scores so that confidence roughly matches accuracy on the examples.

On top of that, evaluation can suggest a temperature, fitted on held-out predictions, so that a confidence of 0.9 is right about 90% of the time. It is suggested only when it lowers the calibration error by more than 0.005, and applied from the Evaluate tab or with `fewshot config --temperature`. Predictions stay the same and only confidence changes. Changing the model clears the temperature and the reject thresholds, since they were fitted to the old model's scores.

`gda` was developed on Pets, DTD and Flowers, with Aircraft, EuroSAT and Food-101 held out, using CLIP ViT-B/32 and SigLIP 2. It beats `prototype` at every shot count on the six. On the held-out three with descriptions it raises 1/2/4/8/16-shot accuracy from 61.6/64.7/66.8/67.7/68.2% to 61.6/65.7/70.6/75.1/78.1%. Fitting 101 classes × 16 images takes about 0.4 s on a 20-thread CPU.

</details>

## Accuracy

The table gives mean accuracy over six datasets: Oxford Pets, DTD textures, Oxford Flowers, FGVC Aircraft, EuroSAT and Food-101, with 10 to 102 classes each. Each dataset is classified with all its classes at once, using k example images per class, up to 50 test images per class, the `gda` classifier and a description per class such as "a photo of a {}, a type of pet.". Results are averaged over 3 random draws.

| Embedder | 0 | 1 | 2 | 4 | 8 | 16 examples per class |
|---|---|---|---|---|---|---|
| PE Core L/14, 336 px (most accurate preset) | 80.3% | 83.5% | 86.7% | 88.9% | 91.1% | 92.4% |
| SigLIP 2 L/16, 256 px (not a preset) | 77.7% | 81.3% | 84.4% | 87.1% | 89.3% | 91.0% |
| PE Core B/16 (default) | 75.5% | 78.6% | 81.8% | 84.5% | 87.0% | 88.7% |
| SigLIP 2 B/16, 256 px | 73.0% | 76.8% | 80.4% | 83.7% | 86.8% | 88.6% |
| CLIP ViT-B/32 LAION-2B (baseline) | 60.5% | 66.9% | 69.9% | 74.4% | 77.5% | 79.8% |

SigLIP 2 L/16 isn't a preset, but its spec works anywhere a spec does: `openclip:ViT-L-16-SigLIP2-256@webli`, with the `siglip` extra.

With images alone, PE Core L/14 beats every DINO model at every shot count. The default B/16 trails DINOv2 ViT-L/14 at one example per class (56.1% against 60.0%) and leads it from two on. DINOv2 may still suit images unlike web photos; check with "Compare models" on your own examples.

<details>
<summary>Images only, without descriptions</summary>

| Embedder | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| PE Core L/14, 336 px | 64.3% | 78.9% | 85.6% | 89.5% | 91.7% |
| PE Core B/16 | 56.1% | 70.0% | 78.9% | 84.3% | 87.3% |
| DINOv2 ViT-L/14 | 60.0% | 67.9% | 74.8% | 80.7% | 85.2% |
| DINOv3 ViT-B/16 | 50.9% | 63.9% | 73.4% | 80.3% | 84.1% |
| DINOv2 ViT-S/14 | 54.6% | 65.3% | 72.5% | 79.2% | 83.5% |
| CLIP ViT-B/32 | 48.0% | 60.4% | 69.3% | 75.6% | 78.9% |

</details>

<details>
<summary>Other measurements on the same protocol</summary>

- Naming the kind of thing ("…, a type of flower") is worth about 2 points over "a photo of a {}" at 0–1 examples. Generic prompt ensembles didn't help.
- The `flip` setting, which averages each image with its mirror image, added under a point.
- Combining PE Core L and SigLIP 2 L predictions added about one point at twice the embedding cost.
- On an RTX 5070, the B/16 models embed about 300 images/s and PE Core L/14-336 about 70.

</details>

To run a similar protocol on your own folder of `<class>/<image>`, with a template that names the kind of thing as the table's descriptions did:

```bash
fewshot bench ./photos --way 0 --query 50 --episodes 3 --shots 1 --shots 16 --embedder openclip:PE-Core-B-16@meta --text-template "a photo of a {}, a type of pet"
```

`--way 0` uses every class with more images than `--shots` and names any it leaves out; the default is 5-way episodes. `--query` is the most test images per class. Add `--names` instead of a template for the names-as-text numbers.

## Audio

A task holds images or audio files, depending on its embedder. Create it with one of the two audio presets in the [preset table](#models-and-classifiers) and it takes audio wherever an image task takes images: uploads, `add`, `import`, the inbox, prediction, URLs, evaluation and exports. Both presets need the `audio` extra, which the Docker image includes.

```bash
fewshot create birds --embedder clap:laion/larger_clap_general
fewshot import birds ./recordings            # ./recordings/<class>/<clip>
```

CLAP is for sounds such as animals, machines, alarms, weather and music, and reads descriptions and names as text. Whisper small is for spoken words and voices, and reads no text. CLAP can't tell spoken words apart, and Whisper is weak at other sounds, so choose by what the classes differ in.

`add` and `import` read `.wav`, `.flac`, `.mp3`, `.ogg`/`.opus`, `.m4a`/`.aac`, `.webm` and `.aiff`. A clip is embedded in windows of the model's length (10 s for CLAP, 30 s for Whisper) and the vectors are averaged, up to the first 5 minutes. On an RTX 5070 that is about 23 clips/s for CLAP and 15 for Whisper, decoding included.

The table below uses the image protocol (every class at once, 3 random draws, up to 50 test clips per class, `gda`) on ESC-50, which has 50 kinds of environmental sound in 5 s clips, and on 35 words of Speech Commands, in 1 s clips with 60 per word:

| | 0 | 1 | 2 | 4 | 8 | 16 examples per class |
|---|---|---|---|---|---|---|
| ESC-50, CLAP, names as text | 93.4% | 95.3% | 96.7% | 97.2% | 97.8% | 98.1% |
| ESC-50, CLAP, audio only | | 86.7% | 94.3% | 96.2% | 97.8% | 98.3% |
| ESC-50, Whisper small | | 41.3% | 56.8% | 69.7% | 78.3% | 83.8% |
| Speech Commands, Whisper small | | 65.3% | 87.7% | 91.4% | 92.9% | 93.3% |
| Speech Commands, CLAP, names as text | 4.4% | 6.8% | 10.3% | 12.5% | 19.4% | 26.0% |

ESC-50's clips come from Freesound, which CLAP was also trained on, so the ESC-50 numbers are likely higher than you would see on new recordings.

<details>
<summary>Audio models measured and left out</summary>

- LAION's other CLAP models: 0.4 to 2.8 points below at 1 example on ESC-50.
- Whisper base: 8 points below small at 1 example on Speech Commands.
- AST, trained on AudioSet: 80.4% to 95.1% on ESC-50, below CLAP at every size, and 6% to 29% on Speech Commands.

</details>

To reproduce:

```bash
fewshot bench ./clips --embedder clap:laion/larger_clap_general --way 0 --query 50 --episodes 3 --shots 1 --shots 16 --names
```

## Deploying

The Dockerfile builds the web UI and a server image with CPU PyTorch, and `docker compose up -d` runs it as shown under [Install](#install). For an NVIDIA GPU, build with the CUDA wheel index and run with `--gpus all`:

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t fewshot:gpu .
docker run --gpus all -p 127.0.0.1:8000:8000 -e FEWSHOT_TOKEN -v fewshot-data:/data -v fewshot-models:/models fewshot:gpu
```

Tasks, images and the embedding cache live in the `/data` volume and model weights in `/models`, so both survive rebuilds. Without `FEWSHOT_TOKEN`, `docker compose up` refuses to start and says why, and a `docker run` container exits at once (`docker logs` says why).

`docker-compose.yml` publishes the port on 127.0.0.1 only, for a reverse proxy with HTTPS on the same machine. It runs the container read-only except for the volumes and a 2 GB `/tmp`, as an unprivileged user with all capabilities dropped.

Outside Docker, `fewshot serve` refuses to listen on anything but a loopback address without a token (unless `--no-token` or `FEWSHOT_ALLOW_NO_TOKEN`), because anyone who can reach the port could read and change every task. The token must be at least 16 characters with at least 5 different ones, and `openssl rand -hex 16` gives one that meets both rules. The UI asks for it once and gets a session cookie that lasts 30 days.

Server settings and reverse proxy configs are under [Server settings](#server-settings).

## Reference

The sections below are for scripting against the CLI or API, running a server, and maintaining a workspace.

### CLI conventions

Results go to stdout and everything else to stderr, so `fewshot dupes pets | wc -l` counts duplicate pairs. Most commands that list things take `--json`. These flags can go before or after the command name:

- `-q` hides everything but results and errors.
- `--debug` shows tracebacks.
- `--device cpu` (or `cuda:1`) picks the device.
- `--root` picks the workspace.

Commands exit with status 1 if they fail, or fail for some of their inputs, and 2 if they are called wrongly. Ctrl-C exits with 130. Commands that take many images carry on past an unreadable one and report it. Importing the same folder twice adds only what is new.

A new class whose name differs from an existing one only in case, or by up to two edits (one for names of 4 characters or fewer), is refused as a likely typo. Pass `--new-class` to create it anyway.

`fewshot predict` prints each batch of 256 as soon as it is classified, and `--from-file -` reads paths from stdin as they arrive:

```bash
find photos -name '*.jpg' | fewshot predict pets --from-file - --jsonl
```

`fewshot watch TASK FOLDER --out OUT` sorts files as they land in FOLDER. Each one moves to `OUT/<class>/`, to `OUT/_unknown/` when it is rejected or below `--min-confidence`, or to `OUT/_error/` when it can't be read. A JSON line per file goes to `OUT/predictions.jsonl`. The task is re-read for every file, so examples labelled while it runs improve the sorting. `--copy` leaves the originals and `--once` stops after what is there now.

```bash
fewshot compare pets --presets                # cross-validate the task with every preset model
fewshot watch pets ./incoming --out ./sorted  # move new images into ./sorted/<class>/
fewshot export pets pets.zip && fewshot import-task pets.zip --name pets-copy
```

### Python details

A `Task` has these methods besides `add_examples_from_dir`:

- `task.add_example(data, label)` adds one image from bytes.
- `task.add_examples(items)` takes `(bytes, label, source)` tuples. It saves once per 256 images, and the whole call is one undo step.
- `task.undo()`, `task.edit_examples(...)` and `task.edit_class(...)` do what the matching commands do. `ws.rename(old, new)` renames a task.

To call a running server, use `fewshot.client.Client`. It needs only the standard library and reads the address from `FEWSHOT_URL` (default `http://127.0.0.1:8000`) and the token from `FEWSHOT_TOKEN`:

```python
from fewshot.client import Client

fs = Client()                         # or Client("http://gpu-box:8000", token="...")
fs.create_task("pets")
fs.add_examples("pets", "Beagle", ["a.jpg", "b.jpg"])
for p in fs.predict("pets", ["new.jpg"], top_k=3):
    print(p["file"], p["label"], p["confidence"])
report = fs.evaluate("pets", timeout=600)   # runs as a background job and waits for it
```

The client splits large uploads below the server's limits, so any number of images works, and adding the same images twice is safe. Methods return `TypedDict`s that mirror the API's schemas. Errors raise subclasses of `fewshot.client.FewshotError` by status, such as `ConflictError` for 409 and `ValidationError` for 422, each with the stable `.code` from the [code table](#errors).

To use your own model, subclass `fewshot.embedders.Embedder`, implement `dim` and `_embed_image_batch` (returning L2-normalised float32 rows), and register it under a spec string:

```python
from fewshot import register_embedder, unregister_embedder
register_embedder("mine:v1", MyEmbedder())
task = ws.create("parts", embedder="mine:v1")
unregister_embedder("mine:v1")        # when it is no longer needed
```

### Routes

Each operation's id is its handler's name (`predict`, `add_examples`, `list_tasks`), so generated clients get readable method names. `...` is `/api/tasks/{name}`.

<details>
<summary>All routes by tag</summary>

| Tag | Routes |
| --- | --- |
| tasks | `GET/POST /api/tasks`; `GET/PATCH/DELETE /api/tasks/{name}`; `POST .../rename`, `.../duplicate`, `.../undo`, `.../redo`; `GET .../export` (zip); `POST /api/tasks/import` |
| classes | `POST .../classes`; `PATCH/DELETE .../classes/{label}`; `POST .../describe`; `PUT .../class-thresholds` |
| examples | `GET .../examples?offset=&limit=&label=&tag=`; `POST .../examples` (multipart); `POST .../examples/urls`; `PATCH/DELETE .../examples/{id}`; `PATCH .../examples`; `POST .../examples/delete`; `GET .../examples/{id}/image?size=` |
| inbox | `POST .../inbox`, `POST .../inbox/urls`; `GET .../inbox?sort=uncertain\|confident\|novel\|added`; `POST .../inbox/accept`, `.../inbox/accept-confident`, `.../inbox/dismiss` |
| predict | `POST .../predict` (`?top_k=`, `?evidence=`, `?revision=`), `POST .../predict/urls`; `GET .../duplicates` |
| evaluate | `POST .../evaluate/jobs?folds=`, `POST .../compare/jobs`; `GET .../jobs` (the task's recent jobs); `GET .../evaluation` (the last report); `POST .../evaluate` answers with the report itself, which can take minutes |
| jobs | `GET /api/jobs/{id}`; `DELETE /api/jobs/{id}` cancels |
| auth | `POST /api/login`, `POST /api/logout` |
| system | `GET /api/health` (also `/healthz`): version, `api_version`, loaded models, running jobs, size limits; `GET /api/models` |

</details>

An upload answers 201 if it stored anything new and 200 if every image was there already, listing `added`, `unchanged`, `moved` and `errors`. `PATCH /api/tasks/{name}` is a JSON Merge Patch: omitted fields are unchanged, and `null` clears `reject_below`, `reject_below_zero_shot` or `temperature`. Pages of examples and of the inbox hold 100 by default and at most 1000.

At most 4 background jobs run at once, and only the last 10 finished jobs keep their results. Jobs live in the server's memory, so run one server process; `uvicorn --workers N` and gunicorn aren't supported.

### Errors

Every error is an RFC 9457 problem, sent as `application/problem+json`:

```json
{"type": "urn:fewshot:problem:class-name-near-miss", "title": "Class name close to an existing class's",
 "status": 422, "code": "CLASS_NAME_NEAR_MISS", "instance": "/api/tasks/pets/examples",
 "detail": "No class 'beagle' in pets; did you mean 'Beagle'? Send new_class=true to create it",
 "task": "pets", "label": "beagle", "similar_to": ["Beagle"], "pointer": "/label"}
```

`code` is stable and meant for programs. `detail` is one line for people and may change. A 422 lists every problem in the request at once under `errors`, each with a JSON `pointer` or a `parameter`. Unknown body fields and unknown query parameters are 422s too, never ignored.

Each status covers one kind of failure:

| Status | When | Codes |
| --- | --- | --- |
| 400 | well-formed, but it can't be done | `INVALID_REQUEST`, `INVALID_EMBEDDER`, `UNKNOWN_CLASSIFIER`, `NO_IMAGES_ADDED`, `NO_EXAMPLES`, `UPLOAD_INTERRUPTED`, `UNKNOWN_HOST` |
| 401 | missing or wrong token | `NOT_SIGNED_IN`, `WRONG_TOKEN` |
| 403 | the server's settings refuse it | `EMBEDDER_NOT_ALLOWED`, `URL_FETCH_DISABLED`, `CROSS_SITE`, `NO_SERVER_TOKEN` |
| 404 | missing task, class, example, job or route | `TASK_NOT_FOUND`, `TASK_UNREADABLE`, `CLASS_NOT_FOUND`, `EXAMPLE_NOT_FOUND`, `REVISION_NOT_FOUND`, `JOB_NOT_FOUND`, `NOT_FOUND`, `ROUTE_NOT_FOUND` |
| 405 | method the route doesn't take | `METHOD_NOT_ALLOWED` |
| 409 | conflicts with the task as it is: a name taken, nothing to undo | `TASK_EXISTS`, `CLASS_EXISTS`, `NOTHING_TO_UNDO`, `NOTHING_TO_REDO` |
| 412 | `If-Match` names a revision the task has moved on from | `PRECONDITION_FAILED` |
| 413 | body over its limit | `PAYLOAD_TOO_LARGE` |
| 415 | an upload route sent something other than `multipart/form-data`, or a JSON route sent something other than `application/json` | `UNSUPPORTED_MEDIA_TYPE` |
| 422 | a field's type, range or choices are invalid | `VALIDATION_FAILED`, `CLASS_NAME_NEAR_MISS` |
| 429 | too many wrong tokens or jobs, with `Retry-After` | `TOO_MANY_WRONG_TOKENS`, `TOO_MANY_JOBS` |
| 500 | a bug, which is logged | `INTERNAL` |

`type` is `urn:fewshot:problem:` followed by the code in kebab case. It is a URN to dispatch on and does not resolve. Unknown routes, wrong methods and 500s use `about:blank`.

### Concurrent edits

Every response that carries a task sends `ETag: "<revision>"`. Send it back as `If-Match` on a change to make the change only if the task is still at that revision. Otherwise the answer is 412 with the current `revision` and nothing changes. The check runs under the task's write lock, so of several changes sent with the same `If-Match`, exactly one is made.

A weak tag (`W/"12"`) matches like its strong form. The revision names the task's content whatever the encoding, so `If-Match` still works behind a proxy that compresses responses and weakens their ETags.

### Versions and compatibility

`/api/health` reports the server's `version` and `api_version` (now `1`), and every response carries `X-Fewshot-Version`. Within an `api_version`, responses only gain fields, so clients must ignore fields they don't know; `fewshot.client` keeps them. A field or parameter to be removed is first marked deprecated in the OpenAPI schema, answered with a `Deprecation: true` header when a request uses it, and kept for at least one minor release. Changes that can break a client are listed in [CHANGELOG.md](CHANGELOG.md).

### Server settings

The main server settings each have an environment variable. `fewshot serve -h` lists them all.

| Variable | Default | Sets |
|---|---|---|
| `FEWSHOT_TOKEN` | none | the token the API and UI require |
| `FEWSHOT_ALLOWED_HOSTS` | localhost, plus this machine's names when not serving locally | other host names clients use; IP addresses always work |
| `FEWSHOT_FORWARDED_ALLOW_IPS` | 127.0.0.1 (compose: none) | proxies whose `X-Forwarded-For` is trusted |
| `FEWSHOT_MAX_UPLOAD_MB` | 50 | largest image per upload |
| `FEWSHOT_MAX_REQUEST_MB` | 1024 | largest upload request |
| `FEWSHOT_WORKERS` | 4 | threads for predicting, evaluating and uploads |
| `FEWSHOT_WARM` | on | load the models tasks use at startup |
| `FEWSHOT_ALLOW_URLS` | off | let API callers send image URLs for the server to fetch |
| `FEWSHOT_ALLOW_ANY_MODEL` | off | let API callers choose any embedder spec |
| `FEWSHOT_ALLOW_NO_TOKEN` | off | serve other machines without a token |

After 10 wrong tokens in a minute from one address, further wrong ones get 429, but the right token is always accepted.

A reverse proxy must pass on the browser's `Host` header (or send `X-Forwarded-Host`), or the server refuses writes whose `Origin` doesn't match. nginx's `proxy_pass` sends `Host: 127.0.0.1:8000` unless told otherwise. Add the public name to `FEWSHOT_ALLOWED_HOSTS` too.

```nginx
server {
    listen 443 ssl;
    server_name fewshot.example.com;
    # ssl_certificate ...; ssl_certificate_key ...;
    client_max_body_size 1024m;        # the server enforces its own limits (FEWSHOT_MAX_REQUEST_MB)
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_request_buffering off;   # stream uploads instead of spooling them first
        proxy_read_timeout 600s;       # a large upload or evaluation can take minutes
    }
}
```

Caddy passes these headers by default: `fewshot.example.com { reverse_proxy 127.0.0.1:8000 }`.

### Workspace and data

`$FEWSHOT_HOME` holds one folder per task, with its `task.json` and images, and a shared SQLite cache of embeddings. The server and the CLI can use the same workspace at once. Each change locks the task, starts from the latest saved `task.json` and replaces the file atomically. The lock needs Linux or macOS. The cache runs in WAL mode, so one process's writes don't fail another's.

Every change to a task can be undone with `fewshot undo`, Ctrl+Z in the UI or `POST .../undo`, and redone until the next change. The last 20 versions of `task.json` are kept in the task's `history/` folder. A whole upload or import is one undo step however large it is.

Images are stored once per workspace in `blobs/` and hard-linked into each task that uses them.

Models run on CUDA if available, then Apple's GPU, then the CPU, and `FEWSHOT_DEVICE` or `--device` overrides that. At most two built-in models stay loaded at once (`FEWSHOT_MAX_MODELS`). If the GPU runs out of memory, batches are split in half until they fit.

For upkeep and bug reports:

- `fewshot --version` prints the versions of fewshot, torch, open_clip and Python.
- `fewshot cache info` shows the cache file's size and how many vectors each model has cached.
- `fewshot cache prune` deletes cached vectors and stored images that no task uses. `--dry-run` only reports how many vectors would go, and `--vacuum` shrinks the file afterwards.
- `fewshot gc` removes what a crash leaves behind, such as half-made task folders.
- `HF_HUB_OFFLINE=1` refuses to download models that aren't cached yet.

## Development

Install with `-e ".[dev]"` and run `scripts/check.sh`, which runs the checks CI runs on Linux:

| Check | Requirement |
|---|---|
| `ruff check .` | no findings |
| `mypy` | `--strict` on `fewshot`; relaxed annotations for `tests` |
| `pylint fewshot tests` | 10.00/10 |
| `pytest --cov` | 100% line and branch coverage |
| `npm run typecheck` / `lint` / `build` in `web/` | `tsc`, ESLint and Stylelint with zero warnings |
| `npm test` / `npm run check:api` in `web/` | the UI's unit tests pass; `src/api-schema.ts` matches the server's OpenAPI schema |

The Python tests download no models. They use fake embedders registered with `register_embedder` and mock open_clip, timm and CUDA. Tests are grouped by topic in `tests/test_<topic>.py`, with shared fixtures in `tests/conftest.py`.

Opt-in tests load every preset and embed an image or clip and a text with each: `FEWSHOT_TEST_MODELS=1 pytest -m model`. They download every preset's weights.

CI also runs the tests marked `posix_fs` (locking, syncs, renames and hard links) on macOS, and builds the Docker image, starts it and checks that `/healthz` answers and `/` serves the UI. A weekly workflow runs the checks against the newest release of every dependency, and runs the model tests with the pinned and with the newest dependencies.

For UI work, run `fewshot serve` and `npm run dev` in `web/`; Vite proxies `/api` to port 8000. After changing the API, `npm run gen:api` regenerates the UI's types from the OpenAPI schema.

Changes between releases are in [CHANGELOG.md](CHANGELOG.md).

### Dependencies

`pyproject.toml` gives loose ranges, with lower bounds where the code needs them (open_clip 3.0 for the PE Core presets). `constraints.txt` pins the exact version of every dependency that the checks pass with. CI and the Dockerfile install with `-c constraints.txt`, so a new upstream release can't break them, and the weekly workflow shows when one would. torch is pinned without its local label, so `torch==2.11.0` matches `2.11.0+cpu` and `+cu128`.

To refresh the pins, in a fresh environment:

```bash
pip install --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,siglip,audio]"
scripts/check.sh
python scripts/freeze_constraints.py > constraints.txt
```
