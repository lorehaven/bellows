//! Speculative decoding: tokens guessed for a sequence's next positions. The engine puts them
//! after the sequence's last token in one forward pass, samples every row in order and keeps the
//! drafts as long as they are what was sampled. The output is the same as without drafts (each
//! token is still sampled from the model given the tokens before it); a good guess only saves
//! passes.

/// Proposes draft tokens.
pub trait Drafter: Send + std::fmt::Debug {
    /// Up to `max` tokens guessed to follow `tokens`; fewer or none without a good guess.
    fn draft(&self, tokens: &[u32], max: usize) -> Vec<u32>;
}

/// Prompt lookup (vLLM's `ngram` method): finds the longest suffix of the sequence, of `min` to
/// `max` tokens, that occurred before, and proposes what followed its latest occurrence. Output
/// that repeats its input (code edits, quotes, structured data) drafts well; new text does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ngram {
    pub min: usize,
    pub max: usize,
}

impl Drafter for Ngram {
    fn draft(&self, tokens: &[u32], max: usize) -> Vec<u32> {
        if max == 0 {
            return Vec::new();
        }
        let len = tokens.len();
        for size in (self.min.max(1)..=self.max).rev() {
            if len <= size {
                continue;
            }
            let suffix = &tokens[len - size..];
            // Latest earlier occurrence; it must be followed by at least one token.
            let found = (0..len - size).rev().find(|&i| {
                tokens[i + size - 1] == suffix[size - 1] && tokens[i..i + size] == *suffix
            });
            if let Some(i) = found {
                let from = i + size;
                return tokens[from..(from + max).min(len)].to_vec();
            }
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_latest_match_is_continued() {
        let ngram = Ngram { min: 1, max: 3 };
        // "1 2 3" occurs twice before the end; the later one (followed by 7) wins.
        let tokens = [1, 2, 3, 4, 5, 9, 1, 2, 3, 7, 8, 0, 1, 2, 3];
        assert_eq!(ngram.draft(&tokens, 2), [7, 8]);
        assert_eq!(ngram.draft(&tokens, 10), [7, 8, 0, 1, 2, 3]);
        assert_eq!(ngram.draft(&tokens, 0), Vec::<u32>::new());
    }

    #[test]
    fn shorter_suffixes_are_tried_down_to_min() {
        // Only the last token (5) occurred before.
        let tokens = [5, 6, 7, 1, 5];
        assert_eq!(Ngram { min: 1, max: 3 }.draft(&tokens, 2), [6, 7]);
        assert_eq!(
            Ngram { min: 2, max: 3 }.draft(&tokens, 2),
            Vec::<u32>::new()
        );
        assert_eq!(Ngram { min: 1, max: 3 }.draft(&[4], 2), Vec::<u32>::new());
    }
}
