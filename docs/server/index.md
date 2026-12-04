---
title: HTTP API
nav_order: 5
has_children: true
permalink: /server/
---

`bellows serve` runs an OpenAI-compatible HTTP server shaped like vLLM's: the same routes, request fields, response shapes, error bodies, metric names and startup lines, so forge's clients (Sage, Switchboard, Welder) talk to it as they talk to vLLM. The server is the [bellows-server](../crates/bellows-server/index.md) crate on `quench-http`; the engine runs on its own thread.

## Facts

* One model per process. Port `8000` by default (`--port`), bound on `0.0.0.0` (`--host`).
* No authentication and no TLS: run it behind a gateway or on a private network.
* Request bodies: JSON objects, at most 64 MiB (a larger body gets 413).
* The routes that answer depend on the **task** the server was started for (see [Commands](../cli/bellows/commands.md#task-selection)):

| Route | Generate | Embed | Classify |
|---|---|---|---|
| `GET /health`, `GET /ping`, `GET /version`, `GET /v1/models`, `GET /metrics` | yes | yes | yes |
| `POST /v1/chat/completions`, `POST /v1/completions` | yes | 400 | 400 |
| `POST /tokenize`, `POST /detokenize` | yes | yes | yes |
| `POST /v1/embeddings` | 400 | yes | 400 |
| `POST /rerank`, `/v1/rerank`, `/v2/rerank`, `POST /score`, `/v1/score` | 400 | 400 | yes |

* Unknown paths answer `404` with the plain-text body `not found`; a known path with another method answers `405`.

## Pages

| Page | Content |
|---|---|
| [API](api.md) | Every route: parameters, request and response bodies, examples, errors. |
| [openapi.yaml](openapi.yaml) | The OpenAPI 3.1 document the API page follows. |
| [Operations](operations.md) | Startup, readiness, shutdown, metrics, limits and failure modes. |
