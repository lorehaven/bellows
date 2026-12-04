---
title: Guides
nav_order: 2
has_children: true
permalink: /guides/
---

How to use bellows and how it fits together.

| Guide | Content |
|---|---|
| [Getting started](getting-started.md) | Build, check the GPU, run and serve a model. |
| [Architecture](architecture.md) | The crates, the path of a request, the threads. |
| [Supported models](models.md) | Architectures, weight formats, GGUF, what has been checked against reference implementations. |
| [GPU memory and resource guards](gpu-memory.md) | How memory is budgeted, how bellows shares a GPU with a desktop or other models, and how it fails. |
| [Deployment](deployment.md) | The container image, devices and permissions, Kubernetes, use from forge. |
| [Performance](performance.md) | Measured throughput and what limits it. |
| [Testing](testing.md) | How bellows is tested, and the reference implementations used. |
