---
title: Configuration
parent: bellows
grand_parent: Command-line tool
nav_order: 2
---

`bellows` reads no configuration file. Everything is a flag (see [Commands](commands.md)), plus the environment variables below and the files of the model itself.

## Environment variables

| Variable | Read by | Meaning |
|---|---|---|
| `HF_HUB_CACHE` | model resolution (`bellows_model::resolve`) | The Hugging Face hub cache directory to look up Hub ids in. |
| `HF_HOME` | model resolution | Used as `$HF_HOME/hub` when `HF_HUB_CACHE` is not set. |
| `HOME` | model resolution | Used as `$HOME/.cache/huggingface/hub` when neither of the above is set. |
| `BELLOWS_DEVICE` | device selection (`bellows-vk`) | A Vulkan device index used when no `--device` index is given. An index past the device count is an error; a value that is not a number is ignored. |
| `BELLOWS_VULKAN_LIBRARY` | `bellows-vk` | A Vulkan loader library to `dlopen` before trying `libvulkan.so.1` and `libvulkan.so`. |

The Vulkan loader's own variables (`VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_LOADER_DEBUG`, ...) and Mesa's (`RADV_DEBUG`, `MESA_SHADER_CACHE_DIR`, ...) apply as for any Vulkan program; bellows does not read them itself.

## Model resolution

The model argument is resolved in this order:

1. An existing file whose extension is `.gguf`: used as is.
2. A directory containing `config.json`: used as is.
3. Otherwise a Hub id: `<cache>/models--<owner>--<name>/` (the `/` of the id becomes `--`). The snapshot named by `refs/main` is used when it has a `config.json`; otherwise the first snapshot directory that has one.

When nothing matches the error is `<model> is neither a model directory nor in <cache>`. Bellows never downloads: fetch models with `hf download` first.

## Files read from a model directory

| File | Required | Use |
|---|---|---|
| `config.json` | yes | Architecture and sizes; `quantization_config` for FP8 / int4 checkpoints. |
| `*.safetensors`, `model.safetensors.index.json` | yes | Weights (single file or sharded). |
| `tokenizer.json` | yes | The tokenizer. |
| `chat_template.jinja`, `tokenizer_config.json` | for chat | The template is `chat_template.jinja` when present, else `tokenizer_config.json`'s `chat_template` (a string, or a list of named templates of which `default` is taken); the BOS/EOS strings come from `tokenizer_config.json`. Without a template, `/v1/chat/completions` refuses requests and `generate --chat` fails. |
| `generation_config.json` | no | Sampling defaults and extra end tokens (`serve --generation-config auto`, `generate`). |
| `preprocessor_config.json` | no | Image preprocessing sizes of a vision-language checkpoint (the vision tower itself is described by `config.json`'s `vision_config`); defaults apply when it is missing. |

A GGUF file carries all of this in its metadata (`tokenizer.ggml.*`, `tokenizer.chat_template`); `generation_config.json` does not exist for it, so the built-in sampling defaults apply. Exactly which keys and tensors are read: [bellows-model formats](../../crates/bellows-model/formats.md).
