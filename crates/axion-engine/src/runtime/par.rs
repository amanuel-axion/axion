//! Persistent zero-allocation thread pool with an atomic spin-first barrier.
//!
//! Workers spin briefly on an atomic generation counter so back-to-back matmuls
//! wake in ~100 ns with zero mutex/syscall overhead, then park on a `Condvar`
//! when idle so resting CPU usage stays at 0%.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

type TaskFn<'a> = dyn Fn(usize) + Sync + 'a;

const WORKER_SPIN_LIMIT: usize = 4_000;
const MAIN_SPIN_LIMIT: usize = 2_000;

struct Shared {
    gen: AtomicUsize,
    task_ptr: AtomicUsize,
    task_vtable: AtomicUsize,
    n_threads: AtomicUsize,
    shutdown: AtomicBool,
    remaining: AtomicUsize,
    parked: AtomicUsize,
    park_lock: Mutex<()>,
    cvar: Condvar,
}

/// Persistent worker pool reusing OS threads across matrix-vector calls.
pub struct ParPool {
    n_threads: usize,
    shared: Arc<Shared>,
    dispatch_lock: Mutex<()>,
}

impl ParPool {
    fn new(n_threads: usize) -> Self {
        let count = n_threads.max(1);
        let shared = Arc::new(Shared {
            gen: AtomicUsize::new(0),
            task_ptr: AtomicUsize::new(0),
            task_vtable: AtomicUsize::new(0),
            n_threads: AtomicUsize::new(count),
            shutdown: AtomicBool::new(false),
            remaining: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            cvar: Condvar::new(),
        });

        for tid in 1..count {
            let s = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name(format!("axion-par-{tid}"))
                .spawn(move || worker_loop(tid, &s));
        }

        Self {
            n_threads: count,
            shared,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Run `f(tid)` for every `tid` in `0..n_threads`, blocking until all finish.
    pub fn parallel_for<F>(&self, n_threads: usize, f: &F)
    where
        F: Fn(usize) + Sync,
    {
        let use_threads = n_threads.clamp(1, self.n_threads);
        if use_threads <= 1 {
            f(0);
            return;
        }

        let Ok(_guard) = self.dispatch_lock.lock() else {
            for tid in 0..use_threads {
                f(tid);
            }
            return;
        };

        let dyn_ref: &TaskFn<'_> = f;
        // SAFETY: decompose fat pointer into (data, vtable); reconstructed inside
        // worker_loop strictly while this call blocks until `remaining == 0`.
        let (task_ptr, task_vtable): (usize, usize) = unsafe { std::mem::transmute(dyn_ref) };

        self.shared.task_ptr.store(task_ptr, Ordering::Relaxed);
        self.shared.task_vtable.store(task_vtable, Ordering::Relaxed);
        self.shared.n_threads.store(use_threads, Ordering::Relaxed);
        self.shared.remaining.store(use_threads - 1, Ordering::Release);
        // SeqCst pairs with `parked.fetch_add(1, SeqCst)` + `gen.load(SeqCst)` in worker_loop.
        self.shared.gen.fetch_add(1, Ordering::SeqCst);

        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            if let Ok(_pg) = self.shared.park_lock.lock() {
                self.shared.cvar.notify_all();
            }
        }

        f(0);

        let mut spins = 0usize;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < MAIN_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

impl Drop for ParPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.gen.fetch_add(1, Ordering::SeqCst);
        if let Ok(_pg) = self.shared.park_lock.lock() {
            self.shared.cvar.notify_all();
        }
    }
}

fn worker_loop(tid: usize, shared: &Shared) {
    let mut seen_gen = 0usize;
    loop {
        let mut spins = 0usize;
        while shared.gen.load(Ordering::Acquire) == seen_gen {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < WORKER_SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let Ok(mut guard) = shared.park_lock.lock() else {
                    return;
                };
                shared.parked.fetch_add(1, Ordering::SeqCst);
                while shared.gen.load(Ordering::SeqCst) == seen_gen
                    && !shared.shutdown.load(Ordering::SeqCst)
                {
                    let Ok(next) = shared.cvar.wait(guard) else {
                        shared.parked.fetch_sub(1, Ordering::SeqCst);
                        return;
                    };
                    guard = next;
                }
                shared.parked.fetch_sub(1, Ordering::SeqCst);
                break;
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        seen_gen = shared.gen.load(Ordering::Acquire);
        let n_threads = shared.n_threads.load(Ordering::Relaxed);

        if tid < n_threads {
            let ptr = shared.task_ptr.load(Ordering::Relaxed);
            let vtable = shared.task_vtable.load(Ordering::Relaxed);
            // SAFETY: caller holds `dispatch_lock` and blocks until `remaining == 0`,
            // guaranteeing the referenced closure outlives this invocation.
            let task: &TaskFn<'_> = unsafe { std::mem::transmute((ptr, vtable)) };
            task(tid);
            shared.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Detect physical CPU core count (avoiding 2x SMT contention on AVX2/DRAM matmuls).
///
/// Respects `AXION_THREADS` when explicitly set.
#[must_use]
pub fn default_threads() -> usize {
    if let Ok(val) = std::env::var("AXION_THREADS") {
        if let Ok(n) = val.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut siblings = std::collections::BTreeSet::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if let Some(rest) = s.strip_prefix("cpu") {
                    if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                        let topo = entry.path().join("topology/thread_siblings_list");
                        if let Ok(line) = std::fs::read_to_string(topo) {
                            let trimmed = line.trim().to_string();
                            if !trimmed.is_empty() {
                                siblings.insert(trimmed);
                            }
                        }
                    }
                }
            }
            if !siblings.is_empty() {
                return siblings.len();
            }
        }
    }
    thread::available_parallelism().map_or(1, NonZeroUsize::get)
}

/// Access the process-wide persistent parallel pool.
#[must_use]
pub fn global_par_pool() -> &'static ParPool {
    static POOL: OnceLock<ParPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = default_threads();
        ParPool::new(n)
    })
}
