# REST API

`fewshot serve` serves the API under `/api`. The running server has interactive docs at `/docs` and the OpenAPI schema at `/openapi.json`. Each operation's id is its handler's name, such as `predict`, `add_examples` or `list_tasks`, and generated clients get those as method names. Send the token as `Authorization: Bearer $FEWSHOT_TOKEN` when the server has one. The schema declares this as the `bearer` security scheme (the Authorize button in `/docs`), with the `fewshot_session` cookie that `POST /api/login` sets as the alternative; `/api/health` and `/api/login` need neither, and neither do `/docs` and `/openapi.json`, which describe the API but read no tasks.

## Routes

In this table, `...` stands for `/api/tasks/{name}`.

| Tag | Routes |
| --- | --- |
| tasks | `GET/POST /api/tasks`; `GET/PATCH/DELETE /api/tasks/{name}`; `POST .../rename`, `.../duplicate`, `.../undo`, `.../redo`; `GET .../export` (zip); `POST /api/tasks/import` |
| classes | `POST .../classes`; `PATCH/DELETE .../classes/{label}`; `POST .../describe`; `PUT .../class-thresholds` |
| examples | `GET .../examples?offset=&limit=&label=&tag=`; `POST .../examples` (multipart); `POST .../examples/urls`; `PATCH/DELETE .../examples/{id}`; `PATCH .../examples`; `POST .../examples/delete`; `GET .../examples/{id}/image?size=`; `PUT/DELETE .../examples/{id}/region` (highlight); `GET .../examples/{id}/spectrogram?size=` (audio, PNG) |
| inbox | `POST .../inbox`, `POST .../inbox/urls`; `GET .../inbox?sort=uncertain\|confident\|novel\|added`; `POST .../inbox/accept`, `.../inbox/accept-confident`, `.../inbox/dismiss` |
| predict | `POST .../predict` (`?top_k=`, `?evidence=`, `?revision=`), `POST .../predict/urls`; `GET .../duplicates` |
| evaluate | `POST .../evaluate/jobs?folds=`, `POST .../compare/jobs`; `GET .../jobs`; `GET .../evaluation` (the last report); `POST .../evaluate` (waits for the report) |
| jobs | `GET /api/jobs/{id}`; `DELETE /api/jobs/{id}` (cancels) |
| auth | `POST /api/login`, `POST /api/logout` |
| system | `GET /api/health` (also `/healthz`); `GET /api/models` |

`/api/health` reports the version, `api_version`, loaded models, running jobs and size limits.

## Uploads and edits

Uploads are deduplicated by content hash, and sending the same images twice is safe. An upload answers 201 when it stored anything new and 200 when every image was there already. The body lists what was `added`, `unchanged` and `moved`, and the `errors`.

`PATCH /api/tasks/{name}` takes a JSON Merge Patch. Fields you leave out stay as they are, and `null` clears `reject_below`, `reject_below_zero_shot` or `temperature`. Pages of examples and of the inbox hold 100 items by default and up to 1000 with `limit`.

The `.../urls` routes fetch files from public addresses, and the server refuses them unless it runs with `--allow-urls`. Callers can choose presets, embedders registered in the server process and embedders a task already uses. Any other spec needs `--allow-any-model`.

## Background jobs

Evaluation and model comparison run as jobs:

```bash
B=http://127.0.0.1:8000/api
curl -s -i -X POST $B/tasks/pets/evaluate/jobs   # 202, Location: /api/jobs/JOB_ID
curl -s $B/jobs/JOB_ID                          # poll until status is done; result is the report
```

The server runs four jobs at a time, and a fifth is refused with 429 and `Retry-After`. A job that needs a model another request is loading waits for the load, and stops waiting when it is cancelled. The last 10 finished jobs keep their results. A job follows its task through a rename made over this API, and keeps its report under the new name. A comparison then runs again only the models that failed. If the task is deleted while the job runs, or renamed by another process such as the CLI, the job fails with `TASK_NOT_FOUND`. A task deleted and made again under the same name doesn't receive the old task's report. Jobs live in the server's memory, and the server must [run as one process](deploying.md#one-process).

## Errors

Every error is an RFC 9457 problem, sent as `application/problem+json`:

```json
{"type": "urn:fewshot:problem:class-name-near-miss", "title": "Class name close to an existing class's",
 "status": 422, "code": "CLASS_NAME_NEAR_MISS", "instance": "/api/tasks/pets/examples",
 "detail": "No class 'beagle' in pets; did you mean 'Beagle'? Send new_class=true to create it",
 "task": "pets", "label": "beagle", "similar_to": ["Beagle"], "pointer": "/label"}
```

Programs should match on `code`, which doesn't change between releases, rather than on the wording of `detail`. `type` is `urn:fewshot:problem:` followed by the code in kebab case; it is a name and doesn't resolve. Unknown routes, wrong methods and 500s have the type `about:blank`.

A 422 lists every problem in the request at once under `errors`, each with a JSON `pointer` or a `parameter`. Unknown body fields and unknown query parameters get a 422 too.

| Status | Meaning | Codes |
| --- | --- | --- |
| 400 | well-formed, but it can't be done | `INVALID_REQUEST`, `INVALID_EMBEDDER`, `NO_IMAGES_ADDED`, `NO_EXAMPLES`, `UPLOAD_INTERRUPTED`, `UNKNOWN_HOST` |
| 401 | missing or wrong token | `NOT_SIGNED_IN`, `WRONG_TOKEN` |
| 403 | refused by the server's settings | `EMBEDDER_NOT_ALLOWED`, `URL_FETCH_DISABLED`, `CROSS_SITE`, `NO_SERVER_TOKEN` |
| 404 | no such task, class, example, revision, job or route | `TASK_NOT_FOUND`, `TASK_UNREADABLE`, `CLASS_NOT_FOUND`, `EXAMPLE_NOT_FOUND`, `REVISION_NOT_FOUND`, `JOB_NOT_FOUND`, `NOT_FOUND`, `ROUTE_NOT_FOUND` |
| 405 | the route doesn't take this method | `METHOD_NOT_ALLOWED` |
| 409 | conflicts with the task's current state, such as a name that is taken or nothing to undo | `TASK_EXISTS`, `CLASS_EXISTS`, `NOTHING_TO_UNDO`, `NOTHING_TO_REDO` |
| 412 | `If-Match` names a revision the task has moved on from | `PRECONDITION_FAILED` |
| 413 | body over its limit | `PAYLOAD_TOO_LARGE` |
| 415 | an upload route got something other than `multipart/form-data`, or a JSON route something other than `application/json` | `UNSUPPORTED_MEDIA_TYPE` |
| 422 | a field's type, range or choice is invalid | `VALIDATION_FAILED`, `CLASS_NAME_NEAR_MISS` |
| 429 | too many wrong tokens or jobs, with `Retry-After` | `TOO_MANY_WRONG_TOKENS`, `TOO_MANY_JOBS` |
| 500 | a bug, which the server logs | `INTERNAL` |
| 503 | the model the request needs is still loading for another request (a first download can take minutes), or the task is being fitted or its inbox suggestions computed for another request, and the request waited 5 s for it; with `Retry-After`: try again | `MODEL_LOADING` |

## Concurrent edits

Every response that carries a task sends `ETag: "<revision>"`. Send that value back as `If-Match` on a change, and the server makes the change only if the task is still at that revision. If it has moved on, the answer is 412 with the current `revision`, and nothing changes. The check runs under the task's write lock: of several changes sent with the same `If-Match`, exactly one is made.

Revisions start again in a task deleted and re-created under the same name. Each task's `uid`, in `GET /api/tasks` and every task response, tells such a task from the old one: a different `uid` is a different task, whatever its revision. A rename keeps the `uid`; a duplicate or an import gets a new one.

`If-Match` accepts a weak tag such as `W/"12"` as its strong form, which keeps it working behind a proxy that compresses responses and weakens their ETags.

## Versions and compatibility

`/api/health` reports the server's `version` and its `api_version`, which is `1`. Every response carries an `X-Fewshot-Version` header, errors such as 413 and 500 included.

Within one `api_version`, responses only gain fields, and clients must ignore fields they don't know. `fewshot.client` keeps unknown fields. A field or parameter that is going away is first marked deprecated in the OpenAPI schema. Requests that use it get a `Deprecation: true` header, and it stays for at least one minor release. [CHANGELOG.md](../CHANGELOG.md) lists every change that can break a client.
