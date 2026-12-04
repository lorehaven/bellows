---
title: Errors
parent: bellows-model
nav_order: 12
---

Every fallible function returns [`bellows_model::Result<T>`](api.md#result) with the one [`Error`](api.md#error) type. Messages are plain text meant for a person (the `bellows` binary and server print them); match on the variant, not on the text. `Unsupported(m)` displays as `not supported yet: {m}`; the other variants display their message as is (`Gpu(e)` as `gpu: {e}`).

Placeholders: `{path}` a file path, `{name}` a tensor name, `{k}` a config key, `{e}` an underlying error.

## When each variant occurs

| Variant | Occurs |
|---|---|
| `Io` | a file cannot be opened or read (`{path}: {e}`); `resolve` finds no model |
| `Format` | malformed or inconsistent input; a batch that breaks a rule; a memory check that fails |
| `Unsupported` | a model, dtype, tensor type or layout bellows does not handle yet |
| `Gpu` | any `bellows_vk::Error`: allocation failure, `Context` creation, submission failure, lost device |

## Finding a model (`resolve`)

| Variant | Message |
|---|---|
| `Io` | `no HF cache directory` |
| `Io` | `{model} is neither a model directory nor in {hub}` |

## `config.json` (`ModelConfig`, `EncoderConfig`, `VisionConfig`)

| Variant | Message | Source |
|---|---|---|
| `Io` | `{path}: {e}` | `ModelConfig::from_dir`, `EncoderConfig::from_dir` |
| `Format` | `config.json: {e}` | not JSON |
| `Format` | `config.json has no {k}` | missing required key |
| `Unsupported` | `layer type {other:?}` | unknown `layer_types` entry |
| `Format` | `{n} layer_types for {layers} layers` | |
| `Unsupported` | `multimodal rotary sections that are not interleaved` | `mrope_section` without `mrope_interleaved: true` |
| `Format` | `mrope_section {list:?}: three integers expected` | an `mrope_section` that is not three non-negative integers |
| `Format` | `rope_scaling {kind} without factor` | `linear` or `llama3` |
| `Unsupported` | `rope_scaling {other}` | not `default`, `linear`, `yarn`, `llama3` |
| `Unsupported` | `model type {model_type} ({architecture})` | `check_dense` |
| `Unsupported` | `encoder {architecture} ({model_type}): only RoBERTa/XLM-RoBERTa sequence classifiers (rerankers) for now` | `EncoderConfig` |
| `Unsupported` | `hidden_act {act}` | `EncoderConfig`: not `gelu` |
| `Unsupported` | `relative position embeddings` | `EncoderConfig` |
| `Format` | `pad_token_id {p} leaves no positions of {n}` | `EncoderConfig`: the position offset reaches `max_position_embeddings` |
| `Io` | `{path}: {e}` | `VisionConfig`: `config.json` or `preprocessor_config.json` exists but cannot be read (a missing file means "no vision tower") |
| `Format` | `{file}: {e}` | `VisionConfig`: `config.json` or `preprocessor_config.json` not JSON |
| `Format` | `vision_config has no {k}` / `config.json has no {k}` | `VisionConfig` |
| `Unsupported` | `vision activation {act}` | not `gelu_pytorch_tanh` |
| `Unsupported` | `deepstack vision features` | non-empty `deepstack_visual_indexes` |

## Checkpoints (`Checkpoint`, `Linear`)

| Variant | Message |
|---|---|
| `Io` | `{path}: {e}` (index, shard or tensor read) |
| `Format` | `{index}: {e}` (index not JSON), `index without weight_map` |
| `Format` | `{path}: bad header length {len}` (over 100 MiB or past the end), `{path}: {e}` (header not JSON), `header is not an object`, `{path}: bad entry {name}` |
| `Unsupported` | `{name}: dtype {dtype}` (safetensors dtype other than F32, F16, BF16, F8_E4M3, I32, I64, U8, I8) |
| `Format` | `checkpoint has no tensor {name}` |
| `Unsupported` | `{name}: {dtype:?} weights (supported: bf16, f16, f32, FP8 with scales, int4 pack-quantized or AWQ)` (`bf16` of an integer or float8 tensor) |
| `Unsupported` | `{name}: {dtype:?} to f32` |
| `Format` | `{name}: GGUF linear of shape {shape:?}`, `{name}: {k} columns are not whole {ty:?} blocks` |
| `Format` | `{name}: float8 tensor of shape {shape:?}`, `{name}: float8 weight without a scale tensor`, `{scale}: scale shape {shape:?} for {n} x {k}`, `{scale}: a {gn} x {gk} scale grid does not fit {n} x {k} in the configured {bn} x {bk} blocks` |
| `Unsupported` | `{scale}: a {gn} x {gk} scale grid for {n} x {k} and no quantization_config.weight_block_size` (a grid that 128 x 128 blocks do not explain) |
| `Unsupported` | `{prefix}: GPTQ weights are not supported (AWQ and compressed-tensors int4 are)` (a `qweight` with a `g_idx` next to it) |
| `Unsupported` | `{scale}: {dtype:?} scales`, `{name}: float8 blocks {bn} x {bk} for {n} x {k}` |
| `Unsupported` | `{name}: activation-ordered groups (g_idx)`, `{name}: int4 group {group}`, `{prefix}: int4 group {group}` |
| `Format` | `{name}: {dtype:?}, expected packed int32`, `{name}_packed: shape {shape:?}`, `{name}_scale: shape {shape:?} for {n} x {k}`, `{name}_zero_point: shape {shape:?}` |
| `Format` | `{prefix}.qweight: shape {shape:?}`, `{prefix}: AWQ shapes {qweight:?} {qzeros:?} {scales:?}` |
| `Format` | `stack of no weights`, `stacked weights differ in input size`, `linear of shape {shape:?}`, `rows {start}..{end} of {n}` |
| `Unsupported` | `stacked GGUF weights of different types (see stack_runs)`, `stacking quantized with bf16 weights`, `stacked quantized weights with different blocks`, `rows {start}..{end} cut float8 blocks of {bn}` |
| `Format` | `{name} is not a GGUF tensor` (internal; not reachable through the public API) |

## GGUF files (`Gguf`, `GgmlType`, `gguf_model`)

| Variant | Message |
|---|---|
| `Io` | `{path}: {e}` |
| `Format` | `{path}: not a GGUF file` |
| `Unsupported` | `{path}: GGUF version {v}` (not 2 or 3) |
| `Format` | `{path}: {n} tensors, {m} keys`, `{path}: string of {n} bytes`, `{path}: array of {n} values`, `{path}: metadata type {t}`, `{path}: metadata arrays nested more than 4 deep` |
| `Format` | `{nextn} prediction layers out of {blocks} blocks` (`nextn_predict_layers` not below `block_count`) |
| `Format` | `{name}: {n} dims`, `{name}: data past the end of {path}` (also for an overflowing size or offset), `{elems} {ty:?} weights overflow`, `{name}: {elems} weights are not whole {ty:?} blocks` |
| `Unsupported` | `{name}: not supported yet: GGUF tensor type {type} (id {id})` (the wrapped error's display is inside the message) |
| `Unsupported` | `GGUF tensor type {type} (id {id})` (`GgmlType::from_id` called directly) |
| `Format` | `{n} bytes are not whole {ty:?} blocks` (`dequantize`) |
| `Format` | `GGUF has no tensor {name}` (`Gguf::raw`) |
| `Unsupported` | `GGUF architecture {arch}` |
| `Unsupported` | `GGUF rope_freqs that are not llama3 rope scaling` |
| `Unsupported` | `GGUF rope scaling {type}` |
| `Format` | `GGUF has no {arch}.{key}`, `GGUF has no vocabulary size` |
| `Format` | `GGUF tokenizer: {message}` (from bellows-tokenizer, e.g. a non-`gpt2` vocabulary) |

## Loading on the GPU (`DenseModel::load`, `EncoderModel::load`, `VisionTower::load`)

| Variant | Message |
|---|---|
| `Format` | `bad options {options:?}` (`DenseModel::load` and `EncoderModel::load`) |
| `Unsupported` | `sliding-window attention: the model sees {w} tokens back; set --max-model-len to at most {w}` |
| `Format` | `{n} KV blocks exceed the device's largest buffer ({m} blocks of {b} bytes)`, `{n} KV blocks need X GiB, more than the Y GiB left` (an explicit `kv_blocks`) |
| `Format` | `{n} KV blocks exceed the device's largest buffer`, `the encoder needs about X GiB (weights and {n} KV blocks), more than the Y GiB left` (`EncoderModel::load`) |
| `Format` | `the checkpoint is {X} GiB but only {Y} GiB of device memory may be used (--gpu-memory-utilization, --gpu-memory-reserve and other processes' use)` |
| `Format` | `the workspace for --max-num-batched-tokens {rows} and --max-num-seqs {seqs} does not fit after the weights ({detail}); lower them` (a buffer larger than the room left, or the driver out of memory) |
| `Format` | `{what} takes {X} GiB, more than the {Y} GiB budget (--gpu-memory-utilization)` (`what`: `loading`, `the weights and workspace`, `the encoder`) |
| `Format` | `{what}: only {X} GiB of device memory is free ({Y} GiB held by other processes, {Z} GiB by bellows), less than the {R} GiB reserve (--gpu-memory-reserve)` |
| `Format` | `the recurrent state of {seqs} sequences takes {X} GiB ({Y} MiB each) but {Z} GiB is left after the weights; use --max-num-seqs {n} or less` (or `; lower --max-model-len or raise --gpu-memory-utilization`) |
| `Format` | `{n} KV blocks cannot hold one sequence of max_model_len {len}; lower --max-model-len or raise --gpu-memory-utilization` |
| `Unsupported` | `linear attention of shape {LinearAttention:?}` |
| `Unsupported` | `rotary dim {r} of head dim {d}` |
| `Unsupported` | `{name}: bias with a gated attention output` |
| `Format` | `gated attention shapes {q:?} {k:?} {v:?}` |
| `Format` | `{name}: shape {got:?}, expected {shape:?}`, `{name}: {n} values, expected {len}`, `{name}: bias does not match {shape:?}` |
| `Format` | `vision output {out_hidden} for hidden size {h}` |
| `Format` | `{name}: {n} values, expected at least {hidden}` (`EncoderModel::load`: a token-type table shorter than one row) |
| `Unsupported` | `an fp8 KV cache for encoders`, `encoder attention needs cooperative matrices (head dim {d})` |
| `Format` | `{name}: no bias`, `word embeddings {shape:?}, expected [{vocab}, {h}]` |
| `Format` | `{name}: shape {shape:?}, expected {n} x {k}`, `{name}: bias of the wrong size`, `{name}: norm of the wrong size`, `pos_embed of the wrong size` (vision tower) |
| `Format` | `a weight of no parts`, `linear layer without sizes`, `state count` (internal consistency; not expected) |
| `Gpu` | allocation or upload failures |

The memory messages are explained in [Memory](memory.md).

## Running (`forward`, `prepare_images`, `encode`)

The batch rules and their messages are tabled under [`DenseModel::forward`](api-dense.md#densemodelforward) and [`EncoderModel::forward`](api-encoder.md#encodermodelforward). Also:

| Variant | Message |
|---|---|
| `Format` | `workspace lock poisoned` (a previous `forward` panicked while holding the lock) |
| `Format` | `weight parts of {col} rows for {n} outputs` (a multi-part weight that does not add up; internal) |
| `Unsupported` | `this model takes no images` |
| `Format` | `an image of {rows} patches needs X GiB of scratch, only Y GiB is free` (`VisionTower::encode`, where the driver reports a live budget) |
| `Format` | `a block table of {n} blocks (max {m})` (`EncoderModel::forward`) |
| `Format` | `more images than placeholders in the prompt`, `an image needs {n} placeholder tokens in the prompt`, `more placeholders than images in the prompt` |
| `Format` | `more images in the prompt than given`, `an image needs {n} placeholder tokens`, `fewer images in the prompt than given` (`mrope_positions`) |
| `Format` | `image of {w}x{h}: aspect ratio over 200`, `{n} bytes for a {w}x{h} RGBA image`; `Unsupported`: `{n} image channels` |
| `Format` | `image input of grid {grid:?} and {n} values`; `Unsupported`: `vision head dim {d}` |
| `Format` | `no tokens` (`ReferenceModel`), `{n} tokens (1..={max} allowed)` (`ReferenceEncoder`), `no vision tower` (`ReferenceVision::load`) |
| `Gpu` | a submission failed or the device was lost; check [`device_lost`](api-dense.md#densemodeldevice_lost) |

After a `Gpu` error that lost the device, every later call fails; the engine stops and the server exits (code 70, see the server and CLI pages).

## Panics

The crate panics, rather than returning an error, in these cases found in the code: `ReferenceModel::forward_with` with an out-of-vocabulary token or embeddings past the input; `ReferenceEncoder::forward` with an out-of-vocabulary token; `ReferenceVision::encode` with a malformed input. `DenseModel::forward` checks its inputs and does not panic on a bad batch. See the gap report for the line numbers.
