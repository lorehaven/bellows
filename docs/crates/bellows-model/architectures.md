---
title: Architectures
parent: bellows-model
nav_order: 14
---

What `bellows-model` runs, which `config.json` keys each architecture reads, the tensor names it loads, and what it refuses. GGUF files are first turned into the same `config.json` keys and tensor names (see [Formats: GGUF](formats.md#gguf)), so everything here applies to them too.

## Summary

| `model_type` | Typical `architectures[0]` | Runs on | Status in the code and tests |
|---|---|---|---|
| `qwen3` | `Qwen3ForCausalLM`, `Qwen3Model` (embedding) | `DenseModel` | GPU vs CPU reference tested (`tests/qwen3.rs`, Qwen3-Embedding-0.6B) |
| `qwen2` | `Qwen2ForCausalLM` | `DenseModel` | accepted; q/k/v biases used. Project notes: Qwen2.5-0.5B matches the CPU reference (not in the tests) |
| `llama` | `LlamaForCausalLM` | `DenseModel` | accepted; `attention_bias` / `mlp_bias` tensors used, `llama3` rope scaling. Project notes: Bielik-4.5B-v3.0 matches the CPU reference (not in the tests) |
| `mistral` | `MistralForCausalLM` | `DenseModel` | accepted, same code path as `llama`; a `sliding_window` caps `max_model_len` (see below). Untested (project notes) |
| `qwen3_moe` | `Qwen3MoeForCausalLM` | `DenseModel` | CPU reference vs HF and GPU vs reference tested (`tests/moe.rs`, a tiny random model) |
| `qwen3_5`, `qwen3_5_text` | `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | `DenseModel` (+ `VisionTower`) | CPU reference vs HF and GPU vs reference tested (`tests/qwen35.rs`, `tests/vision.rs`, Qwen3.5-0.8B) |
| `qwen3_5_moe`, `qwen3_5_moe_text` | `Qwen3_5MoeForConditionalGeneration`, `Qwen3_5MoeForCausalLM` | `DenseModel` | CPU reference and GPU vs HF on a tiny model of Qwen3.5-35B-A3B's config (`tests/families.rs`); the GGUF shared expert against its twin (`tests/tiny.rs`) |
| `xlm-roberta`, `roberta` | `*ForSequenceClassification` | `EncoderModel` | GPU vs CPU reference tested (`tests/encoder.rs`, bge-reranker-v2-m3) |

The families and what each does beyond its config are [`FAMILIES`](api-config.md#families). Every family was also checked on a tiny random model of a real config against transformers (`tests/families.rs`, see [Testing](testing.md)). Everything else is refused by `ModelConfig::check_dense` with `Unsupported("model type {model_type} ({architecture}); known families: ...")`, for example `qwen2_moe`, `qwen3_next`, `gemma*`, `phi*`, `deepseek*`, `qwen2_vl`, `qwen2_5_vl`. A known family is refused too when its config has a key bellows does not implement ([Config keys](api-config.md#config-keys)) or its checkpoint a tensor the load did not read ([`Checkpoint::unread`](api-safetensors.md#checkpointunread)). Encoders other than RoBERTa sequence classifiers are refused by `EncoderConfig::from_json` (`bert`, `XLMRobertaModel`, ...).

`check_dense` decides by `model_type` and the config keys; `architectures[0]` is kept for messages. `lm_head.weight` is always loaded unless `tie_word_embeddings` is true, even for a model used only for `Hidden` outputs: an untied checkpoint without `lm_head.weight` fails with `checkpoint has no tensor lm_head.weight`. Qwen3-Embedding-0.6B (`Qwen3ForCausalLM`, tensors without a prefix, no `lm_head.weight`) sets `tie_word_embeddings: true`, which is why it loads.

## Decoder configuration keys

`ModelConfig::from_json` reads the keys below from `text_config` when the file has that object (multimodal checkpoints), else from the top level. `architectures` and `model_type` always come from the top level.

| Key | Required | Default | Used for |
|---|---|---|---|
| `hidden_size` | yes | | |
| `intermediate_size` | yes, unless every layer is sparse | 0 | dense MLP width |
| `num_hidden_layers` | yes | | |
| `num_attention_heads` | yes | | |
| `num_key_value_heads` | | `num_attention_heads` | grouped-query attention |
| `head_dim` | | `hidden_size / num_attention_heads` | |
| `vocab_size` | yes | | |
| `rms_norm_eps` | | `1e-6` | every RMS norm |
| `rope_theta` | | `rope_parameters.rope_theta`, else `10000` | |
| `rope_scaling` | | `rope_parameters` | see below |
| `partial_rotary_factor` | | `rope_parameters.partial_rotary_factor`, else 1.0 | `rotary_dim = head_dim * factor` |
| `max_position_embeddings` | | 4096 | `ModelConfig::max_positions` (the binary uses it as the default `--max-model-len`) |
| `tie_word_embeddings` | | `false` | `lm_head` = token embedding; also read at the top level |
| `eos_token_id` | | `[]` | a number or an array |
| `attn_output_gate` | | `false` | Qwen3.5 gated attention |
| `layer_types` | | all attention | `"full_attention"` / `"attention"` / `"linear_attention"` |
| `linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim` | when a layer is linear | | gated `DeltaNet` sizes |
| `linear_conv_kernel_dim` | | 4 | |
| `rope_parameters.mrope_section`, `rope_parameters.mrope_interleaved` | | | Qwen3.5 M-RoPE |
| `num_experts` | | 0 (dense) | MoE when > 0 |
| `num_experts_per_tok`, `moe_intermediate_size` | when `num_experts` > 0 | | |
| `norm_topk_prob` | | `false` | renormalise top-k weights |
| `mlp_only_layers` | | `[]` | layers that keep a dense MLP |
| `decoder_sparse_step` | | 1 (0 counts as 1) | layer `l` is sparse when `(l + 1) % step == 0` and not in `mlp_only_layers` |
| `bellows_v_heads_tiled` | | `false` | written only by the GGUF reader |

Keys not read (so they have no effect): `hidden_act` (SiLU is assumed for every decoder MLP), `max_window_layers`, `attention_dropout`, `quantization_config`, `torch_dtype`, `bos_token_id`, `pad_token_id`, `shared_expert_*`, `output_router_logits`.

### `rope_scaling`

Read from `rope_scaling` (unless `null`), else from the `rope_parameters` object; the type is `rope_type`, else the older `type`, else `default`. HF's defaults:

| Type | Fields read | Defaults |
|---|---|---|
| `default` | | no scaling |
| `linear` | `factor` (required) | |
| `yarn` | `factor`, `original_max_position_embeddings`, `beta_fast`, `beta_slow`, `attention_factor`, `mscale`, `mscale_all_dim`, `truncate` | `factor`: `max_position_embeddings / original_max` (DeepSeek-style configs give none); `original_max`: `max_position_embeddings`; `beta_fast` 32; `beta_slow` 1; `attention_factor` from `mscale`/`mscale_all_dim` (HF `get_mscale`); `truncate` `true` |
| `llama3` | `factor` (required), `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings` | 1.0, 4.0, 8192 |

Other types (`dynamic`, `longrope`, `mrope`, ...) are `Unsupported("rope_scaling {type}")`. Scaling applies to the text rotary table; the multimodal table built for `Batch::rope3` does not apply it.

## Decoder tensor names

The prefix `p` is `model.language_model.` when the checkpoint has `model.language_model.embed_tokens.weight` (multimodal Qwen3.5), else `model.` when it has `model.embed_tokens.weight`, else empty. `lm_head.weight` never takes the prefix.

| Tensor | Shape | Notes |
|---|---|---|
| `{p}embed_tokens.weight` | `[vocab, hidden]` | uploaded as bf16 |
| `{p}norm.weight` | `[hidden]` | final RMS norm |
| `lm_head.weight` | `[vocab, hidden]` | only when not tied; in its stored format |
| `{p}layers.{l}.input_layernorm.weight`, `post_attention_layernorm.weight` | `[hidden]` | |
| `{p}layers.{l}.self_attn.{q,k,v,o}_proj.weight` | q `[heads * head_dim, hidden]` (gated: twice that), k/v `[kv_heads * head_dim, hidden]`, o `[hidden, heads * head_dim]` | attention layers |
| `{p}layers.{l}.self_attn.{q,k}_norm.weight` | `[head_dim]` | when `qk_norm` |
| `{p}layers.{l}.mlp.{gate,up,down}_proj.weight` | gate/up `[intermediate, hidden]`, down `[hidden, intermediate]` | dense layers |
| `{p}layers.{l}.mlp.gate.weight` | `[experts, hidden]` | MoE router |
| `{p}layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.weight` | gate/up `[moe_intermediate, hidden]`, down `[hidden, moe_intermediate]` | MoE experts |
| `{p}layers.{l}.linear_attn.in_proj_qkv.weight` | `[conv_dim, hidden]` | `DeltaNet` layers |
| `{p}layers.{l}.linear_attn.in_proj_z.weight` | `[v_heads * v_dim, hidden]` | |
| `{p}layers.{l}.linear_attn.in_proj_b.weight`, `in_proj_a.weight` | `[v_heads, hidden]` | |
| `{p}layers.{l}.linear_attn.conv1d.weight` | `conv_dim * conv_kernel` values | f32 |
| `{p}layers.{l}.linear_attn.A_log`, `dt_bias` | `[v_heads]` | f32 |
| `{p}layers.{l}.linear_attn.norm.weight` | `[v_dim]` | f32, gated RMS norm |
| `{p}layers.{l}.linear_attn.out_proj.weight` | `[hidden, v_heads * v_dim]` | |

Any `<name>.bias` next to a linear weight is read and added in the matmul (q/k/v of Qwen2, `attention_bias` / `mlp_bias` of Llama-family checkpoints, `lm_head`, `DeltaNet` projections). When only some parts of a fused projection have biases, the others add zeros. Gated attention (`attn_output_gate`) refuses q/k/v biases.

## Qwen2, Qwen2.5

`model_type` `qwen2`. Attention layers with q/k/v biases, no q/k norm, plain RMS norms, SwiGLU MLP. Every layer attends over the full context: Qwen2/2.5 configs ship with `use_sliding_window: false`, which bellows reads as "no window" (`max_window_layers` is not read).

## Qwen3

`model_type` `qwen3`. As Qwen2 without biases (if the checkpoint has none) and with a per-head RMS norm on q and k before RoPE (`qk_norm`).

## Llama, Mistral, Bielik

`model_type` `llama` or `mistral`: Llama-family attention with optional biases (any `.bias` tensor), plain RMS norms, SwiGLU MLP, `rope_scaling` including `llama3`. Sliding windows: bellows attends over the full context, which equals windowed attention while a sequence fits the window. So `ModelConfig::sliding_window` (`sliding_window`, unless `use_sliding_window` is `false`) caps `max_model_len`: `DenseModel::load` refuses a longer one (`sliding-window attention: the model sees {w} tokens back; set --max-model-len to at most {w}`). The project's notes name Bielik (a Polish Mistral/Llama-family model with biases) as the reason biases were added; Bielik-4.5B-v3.0 is reported to match the CPU reference. *Unverified:* the `model_type` of the Bielik checkpoints was not read for this page.

## Qwen3-MoE

`model_type` `qwen3_moe`. Qwen3 attention (q/k norm) with a sparse MLP on the layers `moe_layers` selects: the router `mlp.gate.weight` gives `num_experts` logits per token; softmax; the `num_experts_per_tok` largest (ties to the lower index, as `torch.topk`); optionally renormalised (`norm_topk_prob`); each chosen expert's SwiGLU output weighted and summed into the residual. Layers in `mlp_only_layers`, or not on the `decoder_sparse_step` grid, use the dense `intermediate_size` MLP. A shared expert when the config has `shared_expert_intermediate_size` (see [Qwen3.5-MoE](#qwen35-moe)). On the GPU every expert's gate and up weights are stacked into one matrix `[experts * 2 * moe_intermediate, hidden]` (expert `e`'s gate then its up) and the downs into `[experts * hidden, moe_intermediate]`.

## Qwen3.5 hybrid

`model_type` `qwen3_5` (the multimodal checkpoint, text under `text_config`, tensors under `model.language_model.`) or `qwen3_5_text`. Differences from Qwen3:

* **Layer kinds** from `layer_types`: `linear_attention` layers are gated `DeltaNet`, `full_attention` layers softmax attention (in Qwen3.5-0.8B every fourth layer).
* **Norms** scale by `1 + w` (`norm_plus_one`): applied in the kernel as an offset of 1 on the stored `w`, in f32, so the bf16 weights are not rounded after adding 1. This covers the input, post-attention, final and q/k norms; the `DeltaNet` gated norm uses plain `w`.
* **Gated attention** (`attn_output_gate: true`): `q_proj` has `2 * heads * head_dim` rows, per head the query then its gate. At load the rows are reordered so the fused projection is `[queries | k | v | gates]`; after attention the output is multiplied by `sigmoid(gate)`. Biases on q/k/v are refused.
* **Partial rotary**: only the first `rotary_dim = head_dim * partial_rotary_factor` dims of each head rotate (64 of 256 in Qwen3.5-0.8B).
* **M-RoPE**: `rope_parameters.mrope_section` (e.g. `[11, 11, 10]`) with `mrope_interleaved: true`; non-interleaved sections are refused. Text-only positions are plain RoPE; batches with images carry (t, h, w) positions (`Batch::rope3`).
* **Gated `DeltaNet`**: one fused projection `[qkv | z | b | a]`, a causal depthwise conv (width `linear_conv_kernel_dim`) with SiLU continuing from a per-sequence conv state, the gated delta rule with state `[v_heads, k_dim, v_dim]` per sequence, a gated RMS norm (`norm.weight`, `silu(z)`), `out_proj`. The GPU kernels require `k_dim = v_dim = 128`, `conv_kernel = 4` and `v_heads` a multiple of `k_heads` (`Unsupported("linear attention of shape {...}")` otherwise).
* **Recurrent state**: each running sequence holds one of `max_seqs` state slots (`Batch::states`); see [Memory](memory.md#recurrent-state).
* **Vision**: the ViT under `model.visual.` (below).

## Qwen3.5-MoE

`model_type` `qwen3_5_moe` (multimodal checkpoint) or `qwen3_5_moe_text`: the Qwen3.5 hybrid above with the Qwen3-MoE layer in every layer, two differences:

* The top-k weights are always renormalised (the family's `norm_topk_default`; the config has no `norm_topk_prob`), and there is no `intermediate_size`: every layer is sparse.
* **Shared expert** (`shared_expert_intermediate_size`): a SwiGLU MLP (`mlp.shared_expert.{gate,up,down}_proj.weight`) every token goes through, scaled by `sigmoid(mlp.shared_expert_gate.weight · x)` (one value per token) and added to the routed experts' output. On the GPU it runs after the routed experts: gate|up stacked into one matmul, `silu_mul`, the gate logit (a one-column matmul), `row_gate_mul` scaling the activation by the sigmoid, and the down projection accumulating into the residual.

The Hub checkpoints store each layer's experts fused (`experts.gate_up_proj`, `experts.down_proj`); [`Checkpoint`](api-safetensors.md#checkpointopen) reads them as per-expert tensors. The multi-token-prediction head of a MoE model is refused (`ModelOptions::mtp`).

## XLM-RoBERTa / RoBERTa cross-encoders

`EncoderModel` and `ReferenceEncoder`. Accepted when `model_type` is `xlm-roberta` or `roberta` and `architectures[0]` ends in `ForSequenceClassification`. Keys: `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `vocab_size`, `max_position_embeddings` (all required), `pad_token_id` (default 1; positions start at `pad_token_id + 1`), `layer_norm_eps` (default 1e-5), `id2label` (its size is the label count) or `num_labels` (default 2), `hidden_act` (must be `gelu` if present), `position_embedding_type` (must be `absolute` if present). Post-norm layers with biases everywhere, GELU (erf form, `bellows_core::ops::gelu`), bidirectional attention, the classification head `dense -> tanh -> out_proj` on the first token. Only the token type 0 embedding is used. The KV cache must be f16, and the device must have a cooperative-matrix flash-attention build for the head dim. `is_encoder` also says `true` for `bert`, which `EncoderConfig` then refuses.

## Qwen3.5 vision tower

Loaded by `DenseModel::load` when `options.vision` is set, the model is a directory (not GGUF), `config.json` has a `vision_config` object and the checkpoint has `model.visual.patch_embed.proj.weight`; its `out_hidden_size` must equal the text `hidden_size`. Keys and defaults are under [`VisionConfig`](api-vision.md#visionconfig). Refused: `hidden_act` other than `gelu_pytorch_tanh`, non-empty `deepstack_visual_indexes` (Qwen3-VL deepstack), `in_channels` other than 3 (at preprocessing), inputs with more than one temporal frame (videos), head dims without a flash-attention build. GGUF vision projectors (`mmproj` files) are not read.
