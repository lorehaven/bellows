//! The serving engine: requests in, tokens out.
//!
//! * [`blocks::BlockAllocator`]: the free list of KV blocks.
//! * [`engine::Engine`]: continuous batching. Each [`Engine::step`] schedules running sequences
//!   (decodes and unfinished prefills) and then waiting ones under a token budget, splits long
//!   prompts into chunks, preempts the newest sequence (recompute) when blocks run out, runs
//!   one forward pass and samples.
//! * [`handle::EngineHandle`]: the engine on its own thread, fed through a channel.
//! * [`sampler::Sampler`]: OpenAI/vLLM sampling parameters, O(vocab) per token.
//! * [`draft::Drafter`]: draft tokens for speculative decoding ([`Engine::speculate`]).
//!
//! The engine runs any [`Model`]: [`DenseModel`](bellows_model::dense::DenseModel) and the encoder
//! on the GPU, [`CpuModel`](bellows_model::cpu::CpuModel) and the CPU encoder; tests use a fake.

pub mod blocks;
pub mod draft;
pub mod engine;
pub mod handle;
pub mod sampler;

pub use draft::{Drafter, Ngram};
pub use engine::{
    Constraint, Engine, EngineStats, ErrorKind, Event, FinishReason, Request, RequestKind, Sink,
};
pub use handle::{EngineHandle, FatalHook, HandleOptions};
pub use sampler::{Logprob, Sampler, SamplingParams, logprobs};

use bellows_model::cpu::{CpuEncoder, CpuModel};
use bellows_model::dense::{Batch, BatchOutput, DenseModel, MtpSeq, Rewind};
use bellows_model::encoder::EncoderModel;
use bellows_model::vision::{ImagePrompt, VisionInput};

/// What the engine needs from a model.
pub trait Model: Send {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String>;
    fn num_blocks(&self) -> u32;
    fn block_size(&self) -> u32;
    fn max_model_len(&self) -> u32;
    fn max_batch_tokens(&self) -> u32;
    fn max_seqs(&self) -> u32;
    fn vocab_size(&self) -> usize;
    fn hidden_size(&self) -> usize;
    /// Whether a token only sees the ones before it. A model that is not (an encoder) gets
    /// every prompt whole in one pass and no prefix caching: its K/V depend on later tokens.
    fn causal(&self) -> bool {
        true
    }
    /// Whether the model keeps per-sequence recurrent state (gated `DeltaNet` layers): each
    /// running sequence then holds one of `max_seqs` state slots, and prefix caching is off (the
    /// state of a cached prefix is not kept).
    fn recurrent(&self) -> bool {
        false
    }
    /// Runs the vision encoder over a prompt's images and places them (see
    /// [`DenseModel::prepare_images`]).
    fn prepare_images(
        &self,
        _prompt: &[u32],
        _images: &[VisionInput],
    ) -> Result<ImagePrompt, String> {
        Err("this model takes no images".into())
    }
    /// Whether the device is gone (hung or lost): the engine then fails every request and stops.
    fn device_lost(&self) -> bool {
        false
    }
    /// Draft rows one sequence may add to a pass, and sequences per pass that may have them
    /// ([`Batch::drafts`]); `(0, 0)` when the model takes no drafts.
    fn draft_limits(&self) -> (u32, u32) {
        (0, 0)
    }
    /// Rolls recurrent state back after rejected drafts (see [`DenseModel::rewind`]).
    fn rewind(&self, _rewinds: &[Rewind]) -> Result<(), String> {
        Ok(())
    }
    /// Whether the model drafts for itself (a multi-token-prediction head): forward passes
    /// then keep their hidden states ([`Batch::keep_hidden`]) and [`mtp_draft`](Self::mtp_draft)
    /// follows each.
    fn has_mtp(&self) -> bool {
        false
    }
    /// Feeds the head the rows of the last pass and drafts (see [`DenseModel::mtp_draft`]).
    fn mtp_draft(&self, _seqs: &[MtpSeq], _min_prob: f32) -> Result<Vec<Vec<u32>>, String> {
        Err("the model has no MTP head".into())
    }
}

impl Model for EncoderModel {
    fn device_lost(&self) -> bool {
        Self::device_lost(self)
    }
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        Self::forward(self, batch).map_err(|e| e.to_string())
    }
    fn num_blocks(&self) -> u32 {
        Self::num_blocks(self)
    }
    fn block_size(&self) -> u32 {
        Self::block_size(self)
    }
    fn max_model_len(&self) -> u32 {
        self.options.max_model_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.options.max_batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.options.max_seqs
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab
    }
    /// The classifier logits are the "hidden" output.
    fn hidden_size(&self) -> usize {
        self.labels()
    }
    fn causal(&self) -> bool {
        false
    }
}

impl Model for DenseModel {
    fn device_lost(&self) -> bool {
        Self::device_lost(self)
    }
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        Self::forward(self, batch).map_err(|e| e.to_string())
    }
    fn num_blocks(&self) -> u32 {
        Self::num_blocks(self)
    }
    fn block_size(&self) -> u32 {
        Self::block_size(self)
    }
    fn max_model_len(&self) -> u32 {
        self.options.max_model_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.options.max_batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.options.max_seqs
    }
    fn vocab_size(&self) -> usize {
        Self::vocab_size(self)
    }
    fn recurrent(&self) -> bool {
        Self::recurrent(self)
    }
    fn draft_limits(&self) -> (u32, u32) {
        let o = &self.options;
        (o.draft_rows, o.draft_seqs.min(o.max_seqs))
    }
    fn rewind(&self, rewinds: &[Rewind]) -> Result<(), String> {
        Self::rewind(self, rewinds).map_err(|e| e.to_string())
    }
    fn has_mtp(&self) -> bool {
        Self::has_mtp(self)
    }
    fn mtp_draft(&self, seqs: &[MtpSeq], min_prob: f32) -> Result<Vec<Vec<u32>>, String> {
        Self::mtp_draft(self, seqs, min_prob).map_err(|e| e.to_string())
    }
    fn prepare_images(
        &self,
        prompt: &[u32],
        images: &[VisionInput],
    ) -> Result<ImagePrompt, String> {
        Self::prepare_images(self, prompt, images).map_err(|e| e.to_string())
    }
    fn hidden_size(&self) -> usize {
        Self::hidden_size(self)
    }
}

impl Model for CpuModel {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        Self::forward(self, batch).map_err(|e| e.to_string())
    }
    fn num_blocks(&self) -> u32 {
        Self::num_blocks(self)
    }
    fn block_size(&self) -> u32 {
        Self::block_size(self)
    }
    fn max_model_len(&self) -> u32 {
        self.options.max_model_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.options.max_batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.options.max_seqs
    }
    fn vocab_size(&self) -> usize {
        Self::vocab_size(self)
    }
    fn hidden_size(&self) -> usize {
        Self::hidden_size(self)
    }
}

impl Model for CpuEncoder {
    fn forward(&self, batch: &Batch) -> Result<BatchOutput, String> {
        Self::forward(self, batch).map_err(|e| e.to_string())
    }
    fn num_blocks(&self) -> u32 {
        Self::num_blocks(self)
    }
    fn block_size(&self) -> u32 {
        Self::block_size(self)
    }
    fn max_model_len(&self) -> u32 {
        self.options.max_model_len
    }
    fn max_batch_tokens(&self) -> u32 {
        self.options.max_batch_tokens
    }
    fn max_seqs(&self) -> u32 {
        self.options.max_seqs
    }
    fn vocab_size(&self) -> usize {
        self.config.vocab
    }
    /// The classifier logits are the "hidden" output.
    fn hidden_size(&self) -> usize {
        self.labels()
    }
    fn causal(&self) -> bool {
        false
    }
}
