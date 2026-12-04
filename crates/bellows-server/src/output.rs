//! Engine tokens to response text: detokenise, apply stop strings, split reasoning, hold back
//! tool-call markup.

use bellows_chat::detok::Detokenizer;
use bellows_chat::reasoning::ReasoningStream;
use bellows_chat::stop::StopMatcher;
use bellows_chat::tools::{ToolCall, ToolStream};
use bellows_tokenizer::Tokenizer;
use quench_serde::Value;

/// New output after a token.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty()
    }
}

/// One choice's text pipeline.
#[derive(Debug)]
pub struct TextPipeline {
    detok: Detokenizer,
    stop: StopMatcher,
    reasoning: Option<ReasoningStream>,
    tools: Option<ToolStream>,
    /// Stop strings are not looked for until this many tokens are out (vLLM's `min_tokens`).
    min_tokens: usize,
    tokens: usize,
}

impl TextPipeline {
    /// `tools`: parse tool calls, typing XML-form parameters by these tool definitions.
    pub fn new(
        stops: Vec<String>,
        skip_special: bool,
        reasoning: Option<bool>,
        tools: Option<Vec<Value>>,
    ) -> Self {
        Self {
            detok: Detokenizer::new(skip_special),
            stop: StopMatcher::new(stops),
            reasoning: reasoning.map(ReasoningStream::new),
            tools: tools.map(ToolStream::new),
            min_tokens: 0,
            tokens: 0,
        }
    }

    /// Ignores stop strings in the first `n` tokens.
    pub fn with_min_tokens(mut self, n: usize) -> Self {
        self.min_tokens = n;
        self
    }

    /// True once a stop string matched: the request should be aborted.
    pub fn stopped(&self) -> bool {
        self.stop.stopped()
    }

    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> Delta {
        let text = self.detok.push(tokenizer, token);
        self.tokens += 1;
        let text = if self.tokens <= self.min_tokens {
            text
        } else {
            self.stop.push(&text)
        };
        self.route(&text)
    }

    fn route(&mut self, text: &str) -> Delta {
        let mut delta = match &mut self.reasoning {
            Some(r) => {
                let d = r.push(text);
                Delta {
                    reasoning: d.reasoning,
                    content: d.content,
                }
            }
            None => Delta {
                reasoning: String::new(),
                content: text.to_string(),
            },
        };
        if let Some(t) = &mut self.tools {
            delta.content = t.push(&delta.content);
        }
        delta
    }

    /// The rest of the text, and the tool calls found.
    pub fn finish(&mut self) -> (Delta, Vec<ToolCall>) {
        let tail = self.detok.finish();
        let mut text = self.stop.push(&tail);
        text.push_str(&self.stop.finish());
        let mut delta = self.route(&text);
        if let Some(r) = &mut self.reasoning {
            let d = r.finish();
            delta.reasoning.push_str(&d.reasoning);
            let content = match &mut self.tools {
                Some(t) => t.push(&d.content),
                None => d.content,
            };
            delta.content.push_str(&content);
        }
        let mut calls = Vec::new();
        if let Some(t) = &mut self.tools {
            let (rest, found) = t.finish();
            delta.content.push_str(&rest);
            calls = found;
        }
        (delta, calls)
    }
}
