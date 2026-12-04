//! Turning chat requests into prompts and generated tokens back into responses:
//!
//! * [`template::ChatTemplate`]: the model's Jinja chat template (`tokenizer_config.json` or
//!   `chat_template.jinja`), rendered with `quench-template` the way HF `transformers` does
//!   (`trim_blocks`, `lstrip_blocks`, Python-style `tojson`, `raise_exception`).
//! * [`detok::Detokenizer`]: token ids to text as they stream, never splitting a character.
//! * [`stop::StopMatcher`]: `OpenAI` `stop` strings, holding back text that might start one.
//! * [`tools`]: tool calls in the hermes format (`<tool_call>{json}</tool_call>`, Qwen and others).
//! * [`reasoning`]: `<think>...</think>` split into `reasoning_content` (Qwen3).

pub mod detok;
pub mod json;
pub mod reasoning;
pub mod stop;
pub mod template;
pub mod tools;
