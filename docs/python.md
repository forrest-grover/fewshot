# Python library and client

The library runs the models in your own process. The client calls a running server instead and needs nothing but the standard library.

## The library

```python
from fewshot import Workspace, Pipeline

ws = Workspace("./fewshot_data")
task = ws.create("pets")                                  # PE Core B/16, gda
task.add_examples_from_dir("./photos", shots=5)           # ./photos/<class>/<image>
for p in Pipeline(ws).predict(task, ["new/cat1.jpg", "new/dog1.jpg"]):
    print(p.label, round(p.confidence, 2))                # Persian 1.0 / Beagle 1.0
```

A `Prediction` has `label`, which is `None` when the image is rejected as unknown, along with `top_label`, `confidence`, `similarity` and `scores`, the probability of each class. `ws.create` takes the same settings as `fewshot create`, such as `embedder=` and `classifier=`.

`add_examples_from_dir` treats an image in several class folders as `fewshot import` does ([cli.md](cli.md#importing-a-folder)), warning of each copy it leaves out with a `UserWarning`. It reads the task again once it has looked for copies, so it sees examples another process added or moved meanwhile; one moved or added after that, while the files are added, is left where it was put, and one deleted then isn't added back, each with a `UserWarning` naming the file in the folder. It raises `ValueError` for a file it couldn't read or that changed while it was imported, after adding the rest. It returns how many images it added or moved from another class; images that were examples of their class already aren't counted.

A `Task` has these methods besides `add_examples_from_dir`:

- `task.add_example(data, label)` adds one image from bytes and creates the class if needed.
- `task.add_examples(items)` takes `(bytes, label, source)` tuples. It saves once per 256 images, and the whole call is one undo step. With `was=` (each example's class by id, as you read the task to choose the labels), an example whose class is something else by the time it is stored, because another process changed it, keeps that class.
- `task.undo()`, `task.edit_examples(...)` and `task.edit_class(...)` do what the matching commands do.

`ws.rename(old, new)` renames a task. The CLI, the server and your code can use the same workspace at the same time; [workspace.md](workspace.md) explains how changes are kept apart.

## Your own model

Subclass `fewshot.embedders.Embedder`. It needs a `dim` property, the length of each vector, and `_embed_image_batch`, which takes a list of RGB PIL images and returns one row per image as an `(n, dim)` array. Rows that aren't unit length are normalised for you. A subclass with its own `__init__` must call `super().__init__()`. Then register an instance under a spec string:

```python
import numpy as np
from fewshot import register_embedder, unregister_embedder
from fewshot.embedders import Embedder

class MyEmbedder(Embedder):
    batch_size = 32                   # images per call to _embed_image_batch

    @property
    def dim(self) -> int:
        return 3

    def _embed_image_batch(self, images):
        return np.stack([np.asarray(im.resize((1, 1)), np.float32).reshape(3) + 1 for im in images])

register_embedder("mine:v1", MyEmbedder())
task = ws.create("parts", embedder="mine:v1")
unregister_embedder("mine:v1")        # when it is no longer needed
```

## The client

`fewshot.client.Client` reads the server's address from `FEWSHOT_URL`, which defaults to `http://127.0.0.1:8000`, and the token from `FEWSHOT_TOKEN`:

```python
from fewshot.client import Client

fs = Client()                         # or Client("http://gpu-box:8000", token="...")
fs.create_task("pets")
fs.add_examples("pets", "Beagle", ["a.jpg", "b.jpg"])
for p in fs.predict("pets", ["new.jpg"], top_k=3):
    print(p["file"], p["label"], p["confidence"])
report = fs.evaluate("pets", timeout=600)   # starts a background job and waits for it
```

The client splits large uploads and predictions to fit the server's limits, and adding the same images twice changes nothing. A prediction's `file` is the path you gave, or the file name of a file object or `(name, bytes)` pair. The address must start with `http://` or `https://`. Methods return `TypedDict`s that mirror the API's schemas. `start_evaluate` and `start_compare` return a `Job` you can poll, wait on or cancel.

Errors raise subclasses of `fewshot.client.FewshotError`. Those from the server are `ApiError`s, with a subclass for most statuses, such as `NotFoundError` for 404, `ConflictError` for 409 and `ValidationError` for 422. Each has the server's stable `.code` from the [error codes](api.md#errors), its `.detail`, and the rest of the problem in `.fields`. A 503 `MODEL_LOADING`, answered while the model a request needs is still loading for another request (a first download can take minutes) or the task is being fitted for one, and the request has waited 5 seconds for it, raises `ModelLoadingError`, a `ServerError` whose `.retry_after` gives the seconds to wait. The client doesn't retry it; call the method again after that long. The 5-second limit is the server's: a `Pipeline` used in your own process, from any thread, waits for another thread's model load or fit of the same task as long as it takes, and never raises `ModelLoading`.
