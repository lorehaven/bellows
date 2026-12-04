//! `<think>...</think>` reasoning, as vLLM's `--reasoning-parser qwen3` / `deepseek_r1`.
//!
//! Qwen3 writes `<think>` itself, and with `enable_thinking=false` writes no reasoning at all,
//! so output that does not open with `<think>` is plain content. Models whose template opens the
//! block in the prompt (DeepSeek-R1, Qwen3 "thinking" releases) start inside it: there only
//! `</think>` appears in the output.

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Splits a finished completion into (reasoning, content). `starts_inside`: the prompt opened
/// the block already.
pub fn split(text: &str, starts_inside: bool) -> (Option<String>, String) {
    let trimmed = text.trim_start();
    let body = if let Some(rest) = trimmed.strip_prefix(OPEN) {
        rest
    } else if starts_inside {
        text
    } else {
        return (None, text.to_string());
    };
    match body.find(CLOSE) {
        Some(end) => (
            Some(body[..end].trim_matches('\n').to_string()),
            body[end + CLOSE.len()..]
                .trim_start_matches('\n')
                .to_string(),
        ),
        // Cut off while still thinking.
        None => (
            Some(body.trim_start_matches('\n').to_string()),
            String::new(),
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Not yet known whether the output opens with `<think>`.
    Start,
    Reasoning,
    Content,
}

/// Streaming state: text inside the block is reasoning, after it (or without it) content.
#[derive(Debug, Clone)]
pub struct ReasoningStream {
    held: String,
    state: State,
    /// Drop newlines right after `</think>` (the template's separator).
    after_close: bool,
    /// Drop newlines right after `<think>`.
    after_open: bool,
    /// The prompt opened the block; a leading `<think>` in the output is dropped all the same.
    starts_inside: bool,
}

impl Default for ReasoningStream {
    fn default() -> Self {
        Self::new(false)
    }
}

/// A piece of streamed output.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
}

impl ReasoningStream {
    pub fn new(starts_inside: bool) -> Self {
        Self {
            held: String::new(),
            state: State::Start,
            after_close: false,
            after_open: false,
            starts_inside,
        }
    }

    pub fn push(&mut self, text: &str) -> Delta {
        self.held.push_str(text);
        let mut out = Delta::default();
        loop {
            match self.state {
                State::Start => {
                    let t = self.held.trim_start();
                    if let Some(rest) = t.strip_prefix(OPEN) {
                        self.held = rest.to_string();
                        self.state = State::Reasoning;
                        self.after_open = true;
                    } else if OPEN.starts_with(t) {
                        return out; // could still become `<think>`
                    } else if self.starts_inside {
                        self.state = State::Reasoning;
                        self.after_open = true;
                    } else {
                        self.state = State::Content;
                    }
                }
                State::Reasoning => {
                    if self.after_open {
                        let rest = self.held.trim_start_matches('\n');
                        if rest.is_empty() {
                            self.held.clear();
                            return out;
                        }
                        self.held = rest.to_string();
                        self.after_open = false;
                    }
                    if let Some(end) = self.held.find(CLOSE) {
                        // Newlines before `</think>` are the template's, as in `split`.
                        out.reasoning
                            .push_str(self.held[..end].trim_end_matches('\n'));
                        self.held.drain(..end + CLOSE.len());
                        self.state = State::Content;
                        self.after_close = true;
                        continue;
                    }
                    // Hold a possible start of `</think>`, and the newlines before it.
                    let keep = (1..CLOSE.len())
                        .rev()
                        .find(|&n| self.held.ends_with(&CLOSE[..n]))
                        .unwrap_or(0);
                    let cut = self.held[..self.held.len() - keep]
                        .trim_end_matches('\n')
                        .len();
                    out.reasoning.push_str(&self.held[..cut]);
                    self.held.drain(..cut);
                    return out;
                }
                State::Content => {
                    if self.after_close {
                        let rest = self.held.trim_start_matches('\n');
                        if rest.is_empty() {
                            self.held.clear();
                            return out;
                        }
                        self.held = rest.to_string();
                        self.after_close = false;
                    }
                    out.content.push_str(&self.held);
                    self.held.clear();
                    return out;
                }
            }
        }
    }

    pub fn finish(&mut self) -> Delta {
        let rest = std::mem::take(&mut self.held);
        match self.state {
            State::Reasoning => Delta {
                reasoning: rest,
                content: String::new(),
            },
            // Cut off while still thinking (as `split`: leading newlines dropped).
            State::Start if self.starts_inside => Delta {
                reasoning: rest
                    .trim_start()
                    .trim_start_matches(OPEN)
                    .trim_start_matches('\n')
                    .to_string(),
                content: String::new(),
            },
            State::Start | State::Content => Delta {
                reasoning: String::new(),
                content: rest,
            },
        }
    }
}
