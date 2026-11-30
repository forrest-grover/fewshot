# Deploying

## Docker

The Dockerfile builds the web UI and a server image with CPU PyTorch and the `siglip` and `audio` extras. `docker compose up -d` runs it, as the README's install section shows. For an NVIDIA GPU, build with the CUDA wheel index and run with `--gpus all`:

```bash
docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t fewshot:gpu .
docker run --gpus all -p 127.0.0.1:8000:8000 -e FEWSHOT_TOKEN -v fewshot_fewshot-data:/data -v fewshot_fewshot-models:/models \
  --read-only --tmpfs /tmp:size=2g,mode=1777 --cap-drop ALL --security-opt no-new-privileges:true fewshot:gpu
```

Compose names its volumes after the checkout's directory, so in a checkout named `fewshot` they are `fewshot_fewshot-data` and `fewshot_fewshot-models`, and the command above uses the tasks and weights that `docker compose up` stored. `docker volume ls` lists them under other names if the checkout is named differently.

Tasks, images and the embedding cache live in the `/data` volume and model weights in `/models`, and both survive rebuilds. After a `git pull`, `docker compose up -d --build` rebuilds the image; without `--build`, compose keeps running the image it built before.

Without `FEWSHOT_TOKEN`, `docker compose up` refuses to start and says why in the terminal. A `docker run` container without one exits at once, and `docker logs` says why. With a token too weak to pass (see [Tokens](#tokens)) or another unusable setting, the server exits as it starts, and compose's `restart: unless-stopped` starts it again and again; `docker compose logs fewshot` says why.

`docker-compose.yml` passes the [server settings](#server-settings) below, apart from `FEWSHOT_ALLOW_NO_TOKEN`, on from the shell that runs `docker compose`, or from a file of `NAME=value` lines given with `docker compose --env-file FILE up -d`. A setting that is unset or empty gets the server's default:

```bash
FEWSHOT_ALLOWED_HOSTS=fewshot.example.com FEWSHOT_ALLOW_URLS=1 docker compose up -d
```

`docker-compose.yml` publishes the port on 127.0.0.1 for a reverse proxy with HTTPS on the same machine. The container runs as an unprivileged user with all capabilities dropped and `no-new-privileges`, and its file system is read-only apart from the two volumes and a 2 GB `/tmp`. Uploads over 1 MB are spooled to `/tmp` while they are stored, so uploads that arrive at the same time share those 2 GB; one that doesn't fit fails. Raise the `tmpfs` size in `docker-compose.yml` if you raise `FEWSHOT_MAX_REQUEST_MB` or expect several large uploads at once. Other variables, such as `FEWSHOT_MAX_MODELS` or `FEWSHOT_DEVICE`, reach the container only if you add them to its `environment`.

## Tokens

Outside Docker, `fewshot serve` listens on 127.0.0.1. It refuses any address other than loopback without a token, because anyone who can reach the port could read and change every task. `--no-token` or `FEWSHOT_ALLOW_NO_TOKEN=1` overrides that.

A token must be at least 16 characters long, contain at least 5 different characters and use only printable ASCII ones (which an `Authorization` header can carry), and the server won't start with a weaker one. `openssl rand -hex 16` gives one that passes. Set it in `FEWSHOT_TOKEN` rather than with `--token`, which other users can see in the process list. The web UI asks for the token once and gets a session cookie that lasts 30 days.

After 10 wrong tokens in a minute from one address, the server answers further wrong ones with 429. The right token is always accepted.

## Server settings

Each of the main settings has an environment variable, and `fewshot serve -h` lists every option.

| Variable | Default | Sets |
|---|---|---|
| `FEWSHOT_TOKEN` | none | the token the API and UI require |
| `FEWSHOT_ALLOWED_HOSTS` | localhost, plus this machine's names when not serving locally | other host names clients use; IP addresses always work |
| `FEWSHOT_FORWARDED_ALLOW_IPS` | 127.0.0.1 (in a container, that is the container itself, so no proxy) | proxies whose `X-Forwarded-For` is trusted |
| `FEWSHOT_MAX_UPLOAD_MB` | 50 | largest image per upload |
| `FEWSHOT_MAX_REQUEST_MB` | 1024 | largest upload request |
| `FEWSHOT_WORKERS` | 4 | threads for predicting, evaluating and uploads |
| `FEWSHOT_WARM` | on | load the models tasks use at startup |
| `FEWSHOT_ALLOW_URLS` | off | let API callers send URLs for the server to fetch |
| `FEWSHOT_ALLOW_ANY_MODEL` | off | let API callers choose any embedder spec |
| `FEWSHOT_ALLOW_NO_TOKEN` | off | serve other machines without a token |

Request bodies other than uploads are limited to 1 MB, or 16 MB for those that list ids, such as a bulk edit or an inbox accept.

While a model loads, or downloads on first use, requests for other models go on. A request that needs the loading model waits up to 5 seconds and is then answered 503 `MODEL_LOADING` with `Retry-After`, so a slow download doesn't occupy every worker thread. The same goes for a request waiting for another to fit the task or compute its inbox suggestions: 5 seconds of waiting in all, for the fit and the model together. The limit applies to the server's requests only; the CLI, `fewshot watch` and the Python library wait as long as the load or fit takes. A failed load is remembered for 30 seconds, and requests for that model fail at once with the same error. On SIGTERM or Ctrl-C, `fewshot serve` waits up to 30 seconds for requests in progress, then exits even if work such as a stalled download is still running.

## Behind a reverse proxy

The proxy must pass on the browser's `Host` header, port included, or send `X-Forwarded-Host`. Otherwise the server refuses writes whose `Origin` doesn't match. nginx's `proxy_pass` sends `Host: 127.0.0.1:8000` unless told otherwise, and its `$host` leaves out a port other than the default, so the sample sends `$http_host`, the browser's own header. Add the public name to `FEWSHOT_ALLOWED_HOSTS` as well.

```nginx
server {
    listen 443 ssl;
    server_name fewshot.example.com;
    # ssl_certificate ...; ssl_certificate_key ...;
    client_max_body_size 1024m;        # the server enforces its own limits (FEWSHOT_MAX_REQUEST_MB)
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $http_host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_http_version 1.1;        # needed to stream a chunked upload
        proxy_request_buffering off;   # stream uploads instead of spooling them first
        proxy_read_timeout 600s;       # a large upload or evaluation can take minutes
    }
}
```

Caddy passes these headers by default: `fewshot.example.com { reverse_proxy 127.0.0.1:8000 }`.

## One process

Run one server process. Background jobs live in its memory, and `uvicorn --workers N` and multi-worker gunicorn aren't supported.
