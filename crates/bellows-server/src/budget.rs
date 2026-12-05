//! A cap on reasoning, as llama-server's `--reasoning-budget N` with `--reasoning-budget-message`.
//!
//! While the model is inside its `<think>` block, generated tokens are counted; at the budget the
//! message and `</think>` are written for it, one forced token per step, and the answer follows.
//! A block the model closes itself ends the count. Any other constraint (structured output after
//! the block) is wrapped: it sees every token, forced ones included.

use std::sync::Arc;

use bellows_engine::Constraint;
use bellows_tokenizer::Tokenizer;

/// The server's budget, resolved against the tokenizer at start-up.
#[derive(Debug, Clone)]
pub struct Budget {
    /// Tokens of reasoning before the block is closed for the model.
    pub tokens: usize,
    /// `<think>`, to see the block open in the output; `None` if the tokenizer has no such token.
    pub open: Option<u32>,
    /// What is written at the budget: the message's tokens, then `</think>`.
    pub forced: Arc<[u32]>,
}

impl Budget {
    /// llama-server's default `--reasoning-budget-message`: none, the block is just closed.
    pub const NO_MESSAGE: &str = "";

    /// `tokens` of reasoning, then `message` (if any) and `</think>`. `None` when the tokenizer
    /// has no `</think>` token (the model does not reason in blocks).
    pub fn new(tokens: usize, message: &str, tokenizer: &Tokenizer) -> Option<Self> {
        let close = tokenizer.added_token("</think>")?;
        let mut forced = if message.is_empty() {
            Vec::new()
        } else {
            tokenizer.encode(&format!("\n{message}\n"), false)
        };
        forced.push(close);
        Some(Self {
            tokens,
            open: tokenizer.added_token("<think>"),
            forced: forced.into(),
        })
    }
}

/// Where the reasoning block stands when generation starts, from the rendered prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// The prompt opened the block (Qwen3 templates with thinking on): reasoning comes first.
    Inside,
    /// No open block: reasoning only if the output opens one.
    Outside,
}

impl Start {
    /// From the prompt text: inside when its last `<think>` comes after its last `</think>`.
    pub fn of(prompt: &str) -> Self {
        match (prompt.rfind("<think>"), prompt.rfind("</think>")) {
            (Some(open), close) if close.is_none_or(|c| c < open) => Self::Inside,
            _ => Self::Outside,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// The first token decides whether a block opens.
    Before,
    /// Inside the block, this many tokens in.
    Thinking(usize),
    /// Writing the forced tokens; the next is `forced[i]`.
    Forcing(usize),
    /// The block is closed (or never opened): nothing more to do.
    Done,
}

/// [`Budget`] for one sequence, wrapping the request's own constraint if it has one.
#[derive(Debug)]
pub struct Limited {
    budget: Budget,
    state: State,
    inner: Option<Box<dyn Constraint>>,
}

impl Limited {
    pub fn new(budget: Budget, start: Start, inner: Option<Box<dyn Constraint>>) -> Self {
        let state = match start {
            Start::Inside if budget.tokens == 0 => State::Forcing(0),
            Start::Inside => State::Thinking(0),
            Start::Outside if budget.open.is_some() => State::Before,
            Start::Outside => State::Done,
        };
        Self {
            budget,
            state,
            inner,
        }
    }

    fn close(&self) -> u32 {
        *self
            .budget
            .forced
            .last()
            .expect("the forced tokens end with </think>")
    }

    fn step(&mut self, token: u32) {
        self.state = match self.state {
            State::Before if Some(token) == self.budget.open => {
                if self.budget.tokens == 0 {
                    State::Forcing(0)
                } else {
                    State::Thinking(0)
                }
            }
            State::Before | State::Done => State::Done,
            State::Thinking(_) if token == self.close() => State::Done,
            State::Thinking(n) if n + 1 >= self.budget.tokens => State::Forcing(0),
            State::Thinking(n) => State::Thinking(n + 1),
            State::Forcing(i) if i + 1 >= self.budget.forced.len() => State::Done,
            State::Forcing(i) => State::Forcing(i + 1),
        };
    }
}

impl Constraint for Limited {
    fn allows(&self, token: u32) -> bool {
        match self.state {
            State::Forcing(i) => self.budget.forced[i] == token,
            _ => self.inner.as_ref().is_none_or(|c| c.allows(token)),
        }
    }

    fn advance(&mut self, token: u32) {
        self.step(token);
        if let Some(c) = &mut self.inner {
            c.advance(token);
        }
    }

    fn only(&self) -> Option<&[u32]> {
        match self.state {
            State::Forcing(_) => None,
            _ => self.inner.as_ref().and_then(|c| c.only()),
        }
    }

    fn forced(&self) -> Option<u32> {
        match self.state {
            State::Forcing(i) => Some(self.budget.forced[i]),
            _ => self.inner.as_ref().and_then(|c| c.forced()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: u32 = 1;
    const CLOSE: u32 = 2;
    const MSG: [u32; 2] = [10, 11];

    fn budget(tokens: usize) -> Budget {
        Budget {
            tokens,
            open: Some(OPEN),
            forced: [MSG[0], MSG[1], CLOSE].into(),
        }
    }

    /// Feeds `tokens` as the model's choices, taking a forced token instead whenever there is one.
    fn run(c: &mut Limited, tokens: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut it = tokens.iter();
        while out.len() < 16 {
            let t = match c.forced() {
                Some(t) => t,
                None => match it.next() {
                    Some(&t) => t,
                    None => break,
                },
            };
            assert!(c.allows(t));
            c.advance(t);
            out.push(t);
        }
        out
    }

    #[test]
    fn start_is_read_from_the_prompt() {
        assert_eq!(Start::of("<|im_start|>assistant\n<think>\n"), Start::Inside);
        assert_eq!(
            Start::of("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            Start::Outside
        );
        assert_eq!(Start::of("<think>a</think> b <think>\n"), Start::Inside);
        assert_eq!(Start::of("<|im_start|>assistant\n"), Start::Outside);
    }

    #[test]
    fn reasoning_is_closed_at_the_budget() {
        let mut c = Limited::new(budget(3), Start::Inside, None);
        assert_eq!(
            run(&mut c, &[5, 6, 7, 8, 9, 20]),
            [5, 6, 7, 10, 11, 2, 8, 9, 20]
        );
    }

    #[test]
    fn a_block_closed_in_time_is_left_alone() {
        let mut c = Limited::new(budget(3), Start::Inside, None);
        assert_eq!(run(&mut c, &[5, CLOSE, 7, 8, 9]), [5, CLOSE, 7, 8, 9]);
    }

    #[test]
    fn a_block_the_output_opens_is_counted_from_there() {
        let mut c = Limited::new(budget(2), Start::Outside, None);
        assert_eq!(run(&mut c, &[OPEN, 5, 6, 7]), [OPEN, 5, 6, 10, 11, 2, 7]);
        let mut plain = Limited::new(budget(2), Start::Outside, None);
        assert_eq!(run(&mut plain, &[5, 6, 7, 8]), [5, 6, 7, 8]);
    }

    #[test]
    fn a_zero_budget_closes_at_once() {
        let mut c = Limited::new(budget(0), Start::Inside, None);
        assert_eq!(run(&mut c, &[5, 6]), [10, 11, 2, 5, 6]);
    }

    /// Allows only even tokens and records what it saw.
    #[derive(Debug, Default)]
    struct Even(Vec<u32>);

    impl Constraint for Even {
        fn allows(&self, token: u32) -> bool {
            token.is_multiple_of(2)
        }
        fn advance(&mut self, token: u32) {
            self.0.push(token);
        }
    }

    #[test]
    fn the_inner_constraint_sees_every_token_and_rules_outside_forcing() {
        let mut c = Limited::new(budget(1), Start::Inside, Some(Box::new(Even::default())));
        assert!(!c.allows(5));
        assert!(c.allows(6));
        c.advance(6);
        // Forcing: the forced token is allowed even where the inner constraint would refuse it.
        assert_eq!(c.forced(), Some(10));
        assert!(c.allows(10) && !c.allows(12));
        for t in [10, 11, 2] {
            c.advance(t);
        }
        assert_eq!(c.forced(), None);
        assert!(!c.allows(5));
        let inner = format!("{:?}", c.inner);
        assert!(inner.contains("[6, 10, 11, 2]"), "{inner}");
    }
}
