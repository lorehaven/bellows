//! Streaming detokenisation.

use bellows_tokenizer::Tokenizer;

/// Turns token ids into text as they arrive. Byte-level BPE tokens decode independently, so
/// each token's bytes are appended and only complete UTF-8 is released.
#[derive(Debug, Default)]
pub struct Detokenizer {
    pending: Vec<u8>,
    skip_special: bool,
}

impl Detokenizer {
    pub fn new(skip_special: bool) -> Self {
        Self {
            pending: Vec::new(),
            skip_special,
        }
    }

    /// The new text after `token` (possibly empty while a character is incomplete).
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32) -> String {
        self.pending
            .extend(tokenizer.decode_bytes(&[token], self.skip_special));
        self.release()
    }

    /// The complete text in `pending`: each invalid sequence becomes one U+FFFD; an incomplete
    /// character at the end stays pending.
    fn release(&mut self) -> String {
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    text.push_str(s);
                    self.pending.clear();
                    return text;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    text.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or_default());
                    match e.error_len() {
                        None => {
                            self.pending.drain(..valid);
                            return text;
                        }
                        Some(n) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid + n);
                        }
                    }
                }
            }
        }
    }

    /// Pushes raw bytes (for tests and for callers that decode themselves).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        self.release()
    }

    /// Whatever is left at the end (an incomplete character becomes U+FFFD).
    pub fn finish(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}
