//! KV blocks: a reference-counted pool with an automatic prefix cache.
//!
//! A full block whose K/V are computed can be registered under the hash of its whole prefix
//! ([`block_hash`] chains the hash of the parent block with the block's tokens). When the last
//! sequence lets go of a registered block it is not wiped: it waits in an LRU list, still
//! findable by hash, and is only reused (evicted) when no plain free block is left. A new
//! sequence whose prompt starts with the same tokens takes those blocks instead of recomputing
//! them. Shared blocks are full, so nobody writes into them again.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};

/// Hash of a full block: its tokens and the hash of everything before it (128 bits, two
/// differently seeded `SipHash` runs, so a collision is not a practical concern).
pub fn block_hash(parent: Option<u128>, tokens: &[u32]) -> u128 {
    let half = |seed: u64| {
        let mut h = std::hash::DefaultHasher::new();
        seed.hash(&mut h);
        parent.hash(&mut h);
        tokens.hash(&mut h);
        h.finish()
    };
    (u128::from(half(0x5eed_0001)) << 64) | u128::from(half(0x5eed_0002))
}

#[derive(Debug, Clone)]
pub struct BlockAllocator {
    total: u32,
    /// Blocks with no content worth keeping.
    free: Vec<u32>,
    refs: Vec<u32>,
    /// The hash a block is registered under.
    hash_of: Vec<Option<u128>>,
    cached: HashMap<u128, u32>,
    /// Registered blocks nobody uses, oldest first: (tick, block).
    idle: BTreeMap<u64, u32>,
    idle_tick: Vec<u64>,
    tick: u64,
    caching: bool,
}

impl BlockAllocator {
    /// A pool of blocks `0..total`; `caching` turns the prefix cache on.
    pub fn new(total: u32, caching: bool) -> Self {
        let n = total as usize;
        Self {
            total,
            // Reversed so low ids go first (nicer to read in tests and logs).
            free: (0..total).rev().collect(),
            refs: vec![0; n],
            hash_of: vec![None; n],
            cached: HashMap::new(),
            idle: BTreeMap::new(),
            idle_tick: vec![0; n],
            tick: 0,
            caching,
        }
    }

    pub fn total(&self) -> u32 {
        self.total
    }

    /// Blocks that [`take`](Self::take) can hand out (cached idle blocks included).
    pub fn free(&self) -> u32 {
        (self.free.len() + self.idle.len()) as u32
    }

    pub fn used(&self) -> u32 {
        self.total - self.free()
    }

    pub fn caching(&self) -> bool {
        self.caching
    }

    /// `n` blocks for new content, or none if fewer are free. Plain free blocks go first, then
    /// the least recently used cached ones (which leave the cache).
    pub fn take(&mut self, n: usize) -> Option<Vec<u32>> {
        if n > self.free() as usize {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let b = if let Some(b) = self.free.pop() {
                b
            } else {
                let (_, b) = self.idle.pop_first()?;
                if let Some(h) = self.hash_of[b as usize].take() {
                    self.cached.remove(&h);
                }
                b
            };
            self.refs[b as usize] = 1;
            out.push(b);
        }
        Some(out)
    }

    /// The cached block holding the prefix with this hash, now referenced once more.
    pub fn lookup(&mut self, hash: u128) -> Option<u32> {
        let b = *self.cached.get(&hash)?;
        let i = b as usize;
        if self.refs[i] == 0 {
            self.idle.remove(&self.idle_tick[i]);
        }
        self.refs[i] += 1;
        Some(b)
    }

    /// Records that `block` (full, computed) holds the prefix with `hash`. A block already
    /// registered, or a hash some other block already holds, is left alone.
    pub fn register(&mut self, block: u32, hash: u128) {
        if !self.caching
            || self.hash_of[block as usize].is_some()
            || self.cached.contains_key(&hash)
        {
            return;
        }
        self.cached.insert(hash, block);
        self.hash_of[block as usize] = Some(hash);
    }

    /// Drops one reference to each block. Give a sequence's blocks back last-first, so that
    /// its tail is evicted before its (more shareable) head.
    pub fn give_back(&mut self, blocks: impl IntoIterator<Item = u32>) {
        for b in blocks {
            let i = b as usize;
            debug_assert!(self.refs[i] > 0, "block {b} returned twice");
            self.refs[i] = self.refs[i].saturating_sub(1);
            if self.refs[i] > 0 {
                continue;
            }
            if self.hash_of[i].is_some() {
                self.tick += 1;
                self.idle_tick[i] = self.tick;
                self.idle.insert(self.tick, b);
            } else {
                self.free.push(b);
            }
        }
    }
}
