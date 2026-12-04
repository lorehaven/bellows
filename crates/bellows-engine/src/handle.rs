//! The engine on its own thread.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::engine::{Engine, EngineStats, Event, Request};

/// Fatal-error hook of the engine thread (gets the reason; e.g. exits the process).
pub type FatalHook = Box<dyn FnOnce(&str) + Send>;

/// Limits of an [`EngineHandle`].
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct HandleOptions {
    /// Most requests submitted and unfinished at once; 0 for no limit.
    pub max_pending: usize,
    /// Called on the engine thread when the GPU is lost or hangs, before it stops.
    pub on_fatal: Option<FatalHook>,
}
use crate::Model;

/// Submits requests to an engine running on a dedicated thread. Dropping the handle lets the
/// thread finish the queued work and exit.
pub struct EngineHandle {
    tx: Sender<Request>,
    stats: Arc<Mutex<EngineStats>>,
    /// Requests sent but not yet finished or failed (capped by `max_pending` at `has_room`).
    pending: Arc<AtomicUsize>,
    max_pending: usize,
    thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    pub fn spawn<M: Model + 'static>(engine: Engine<M>) -> Self {
        Self::spawn_with(engine, HandleOptions::default())
    }

    /// As [`EngineHandle::spawn`], with a request cap and a hook for a dead GPU.
    pub fn spawn_with<M: Model + 'static>(mut engine: Engine<M>, options: HandleOptions) -> Self {
        let HandleOptions {
            max_pending,
            on_fatal,
        } = options;
        let pending = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel::<Request>();
        let stats = Arc::new(Mutex::new(engine.stats()));
        let shared = stats.clone();
        let thread = std::thread::Builder::new()
            .name("bellows-engine".into())
            .spawn(move || {
                loop {
                    if !engine.has_work() {
                        match rx.recv() {
                            Ok(r) => engine.add(r),
                            Err(_) => break,
                        }
                    }
                    while let Ok(r) = rx.try_recv() {
                        engine.add(r);
                    }
                    let computed = engine.step();
                    if let Ok(mut s) = shared.lock() {
                        *s = engine.stats();
                    }
                    if let Some(why) = engine.fatal().map(str::to_string) {
                        eprintln!("bellows: engine stopped: {why}");
                        // Requests already queued get the same Unavailable error (`add` answers
                        // them from the fatal state) instead of a silently closed channel.
                        while let Ok(r) = rx.try_recv() {
                            engine.add(r);
                        }
                        if let Some(hook) = on_fatal {
                            hook(&why);
                        }
                        break;
                    }
                    if computed == 0 && engine.has_work() {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            })
            .ok();
        Self {
            tx,
            stats,
            pending,
            max_pending,
            thread,
        }
    }

    /// Queues a request; fails if the engine thread is gone.
    pub fn submit(&self, mut request: Request) -> Result<(), String> {
        self.pending.fetch_add(1, Ordering::Relaxed);
        let mut slot = PendingSlot(Some(self.pending.clone()));
        let mut sink = request.sink;
        request.sink = Box::new(move |e| {
            let last = matches!(e, Event::Finished(_) | Event::Error(..));
            let keep = sink(e);
            if last || !keep {
                slot.release();
            }
            keep
        });
        // A request that is never run (the send fails, or the engine stops with it queued) is
        // dropped with its sink, which releases the slot.
        self.tx
            .send(request)
            .map_err(|_| "the engine has stopped".to_string())
    }

    /// Whether `n` more requests fit under the cap (`max_pending`, 0 for none). Callers refuse
    /// the whole HTTP request (503) when not, rather than queue without bound.
    pub fn has_room(&self, n: usize) -> bool {
        self.max_pending == 0 || self.pending.load(Ordering::Relaxed) + n <= self.max_pending
    }

    /// Requests submitted and not yet finished.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }

    /// Whether the engine thread has stopped (a dead GPU).
    pub fn stopped(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Stats as of the last step.
    pub fn stats(&self) -> EngineStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Waits for the queued work to finish and the thread to exit.
    pub fn shutdown(mut self) {
        let (dead_tx, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.tx, dead_tx));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// One request's place in the pending count: released once, at its last event or when the
/// request is dropped unfinished.
struct PendingSlot(Option<Arc<AtomicUsize>>);

impl PendingSlot {
    fn release(&mut self) {
        if let Some(p) = self.0.take() {
            p.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for PendingSlot {
    fn drop(&mut self) {
        self.release();
    }
}
