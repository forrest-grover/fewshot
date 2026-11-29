# fewshot

[![CI](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml) [![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/forrest-grover/fewshot/badges/coverage.json)](https://github.com/forrest-grover/fewshot/actions/workflows/ci.yml)

fewshot classifies images or sounds from a handful of labelled examples per class. It embeds each file with a pretrained model and compares it with your examples. There is no training run: add, remove or relabel an example and the next prediction uses it. You can work from Python, the command line, a REST API or a web UI, and all four read and write the same tasks.

## Install

fewshot isn't on PyPI.

Docker gives you the server and the web UI:

```bash
git clone https://github.com/forrest-grover/fewshot && cd fewshot
export FEWSHOT_TOKEN=$(openssl rand -hex 16)
docker compose up -d      # then open http://127.0.0.1:8000
echo $FEWSHOT_TOKEN       # the token the UI asks for
```

After a `git pull`, run `docker compose up -d --build`, so compose rebuilds the image instead of running the old one.

A source install adds the CLI and the Python library. It needs conda and Python 3.12 or later, plus Node 22 if you want to build the web UI:

```bash
git clone https://github.com/forrest-grover/fewshot && cd fewshot
conda create -p ./.env python=3.12 nodejs=22 -c conda-forge
conda activate ./.env
# NVIDIA, including RTX 50xx: cu128 as below. CPU only: https://download.pytorch.org/whl/cpu. macOS on Apple silicon (PyPI has no Intel Mac build of this torch): leave out --index-url; that build runs on the GPU.
pip install --no-deps -c constraints.txt torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -c constraints.txt -e .
cd web && npm ci && npm run build && cd ..    # for the web UI
```

The editable install (`-e`) serves the UI from `web/dist`. A plain `pip install .` carries it only if you build the UI first, and `pip install git+https://...` never does; `fewshot serve` warns when it has no UI to serve.

The SigLIP 2 preset needs the `siglip` extra and the audio models need `audio`, installed the same way: `pip install -c constraints.txt -e ".[siglip,audio]"`. The Docker image has both.

Tasks are stored in `$FEWSHOT_HOME`, which defaults to `./fewshot_data`. Model weights download from Hugging Face the first time a model is used.

## Quickstart

Any folder with one subfolder of images per class will do. This run used five images each of three breeds from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) in `photos/`, and three more images from it in `new/`.

With Docker, do the same in the browser: create a task on the home page, add a class per breed on the Examples tab and drop that breed's folder onto it, then drop the `new/` images on the Predict tab. From a source install:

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

Each line gives the predicted class, the image's similarity to that class (`sim`) and the confidence for the top classes.

To reject images that belong to none of your classes, set a threshold on `sim`. `fewshot eval pets` cross-validates the task on its own examples and suggests one, which you set with `fewshot config pets --reject-below`.

Run `fewshot serve` and open http://127.0.0.1:8000 to see the same task in the browser.

## Interfaces

### CLI

`fewshot -h` lists the commands by topic, and each command's `-h` has examples. A few you will use early:

```bash
fewshot add pets Beagle a.jpg b.jpg                       # files, folders or http(s) URLs
fewshot predict pets new/ --jsonl                         # or --json, --csv
fewshot undo pets
```

### Python

```python
from fewshot import Workspace, Pipeline

ws = Workspace("./fewshot_data")
task = ws.create("pets")
task.add_examples_from_dir("./photos", shots=5)           # ./photos/<class>/<image>
for p in Pipeline(ws).predict(task, ["new/cat1.jpg", "new/dog1.jpg"]):
    print(p.label, round(p.confidence, 2))                # Persian 1.0 / Beagle 1.0
```

`fewshot.client.Client` calls a running server with nothing but the standard library.

### REST API

`fewshot serve` serves the API under `/api`, with interactive docs at `/docs`:

```bash
B=http://127.0.0.1:8000/api   # with a token, add -H "Authorization: Bearer $FEWSHOT_TOKEN"
curl -s -X POST $B/tasks -H 'Content-Type: application/json' -d '{"name": "pets"}'
curl -s -X POST $B/tasks/pets/examples -F label=Beagle -F files=@beagle1.jpg -F files=@beagle2.jpg
curl -s -X POST $B/tasks/pets/examples -F label=Persian -F files=@persian1.jpg -F files=@persian2.jpg
curl -s -X POST "$B/tasks/pets/predict?top_k=2" -F files=@new.jpg
```

### Web UI

The home page lists your tasks with their size and last evaluation. Inside a task, the Inbox tab suggests a class for each unlabelled image and puts the least certain first. Press `?` for the keyboard shortcuts.

## Choosing a model and classifier

A task has one embedder, set with `fewshot create pets -e SPEC` and changed with `fewshot config pets -e SPEC`. The default is PE Core B/16. `fewshot models` lists the presets:

| Spec | Text descriptions | Files |
|---|---|---|
| `openclip:PE-Core-B-16@meta` (default) | yes | images |
| `openclip:PE-Core-L-14-336@meta` | yes | images |
| `openclip:ViT-B-16-SigLIP2-256@webli` | yes | images |
| `openclip:ViT-B-32@laion2b_s34b_b79k` | yes | images |
| `timm:vit_small_patch14_dinov2.lvd142m` | no | images |
| `timm:vit_large_patch14_dinov2.lvd142m` | no | images |
| `clap:laion/larger_clap_general` | yes | sounds |
| `whisper:openai/whisper-small` | no | speech |

Other `openclip:`, `timm:`, `clap:` and `whisper:` specs work too. To find the model that suits your files, run `fewshot compare pets --presets` or "Compare models" on the Evaluate tab. Either one cross-validates the task with each preset and changes nothing until you switch. For sounds and speech, see [docs/audio.md](docs/audio.md).

A class can have a text description as well as examples, and `fewshot class describe pets "a photo of a {}"` fills empty descriptions from the class names. With a model marked yes under Text descriptions, files are scored against the descriptions as well as the examples, and a task with descriptions and no images classifies zero-shot.

The default classifier, `gda`, fits class means with a shared covariance. `prototype`, `knn` and `logreg` are the alternatives, set with `fewshot config pets --classifier knn`.

## Documentation

- [CLI](docs/cli.md)
- [Labelling and the web UI](docs/labelling.md)
- [Python library and client](docs/python.md)
- [REST API](docs/api.md)
- [Models, classifiers and benchmarks](docs/models.md)
- [Audio](docs/audio.md)
- [Deploying](docs/deploying.md)
- [Workspace and storage](docs/workspace.md)
- [Development](docs/development.md)
- [Changelog](CHANGELOG.md)

## Development

Install with `pip install -c constraints.txt -e ".[dev]"` and run `scripts/check.sh`. It runs the checks CI runs on Linux: ruff, mypy, pylint, pytest with a line and branch coverage gate, and the web UI's type checks, lint, tests and build. The Python tests download no models.

## License

MIT; see [LICENSE](LICENSE).
