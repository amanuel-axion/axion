//! Persistent zero-allocation thread pool for generic parallel row matmuls.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

type TaskFn<'a> = dyn Fn(usize) + Sync + 'a;

struct DispatchState {
    gen: usize,
    task_ptr: usize,
    task_vtable: usize,
    n_threads: usize,
    shutdown: bool,
}

struct Shared {
    state: Mutex<DispatchState>,
    cvar: Condvar,
    remaining: AtomicUsize,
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
            state: Mutex::new(DispatchState {
                gen: 0,
                task_ptr: 0,
                task_vtable: 0,
                n_threads: count,
                shutdown: false,
            }),
            cvar: Condvar::new(),
            remaining: AtomicUsize::new(0),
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

        self.shared.remaining.store(use_threads - 1, Ordering::Release);
        {
            if let Ok(mut st) = self.shared.state.lock() {
                st.task_ptr = task_ptr;
                st.task_vtable = task_vtable;
                st.n_threads = use_threads;
                st.gen = st.gen.wrapping_add(1);
                self.shared.cvar.notify_all();
            } else {
                self.shared.remaining.store(0, Ordering::Release);
                for tid in 0..use_threads {
                    f(tid);
                }
                return;
            }
        }

        f(0);

        let mut spins = 0usize;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < 256 {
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
        if let Ok(mut st) = self.shared.state.lock() {
            st.shutdown = true;
            st.gen = st.gen.wrapping_add(1);
            self.shared.cvar.notify_all();
        }
    }
}

fn worker_loop(tid: usize, shared: &Shared) {
    let mut seen_gen = 0usize;
    loop {
        let (ptr, vtable, n_threads) = {
            let Ok(mut st) = shared.state.lock() else {
                return;
            };
            while st.gen == seen_gen && !st.shutdown {
                let Ok(next) = shared.cvar.wait(st) else {
                    return;
                };
                st = next;
            }
            if st.shutdown {
                return;
            }
            seen_gen = st.gen;
            (st.task_ptr, st.task_vtable, st.n_threads)
        };

        if tid < n_threads {
            // SAFETY: caller holds `dispatch_lock` and blocks until `remaining == 0`,
            // guaranteeing the referenced closure outlives this invocation.
            let task: &TaskFn<'_> = unsafe { std::mem::transmute((ptr, vtable)) };
            task(tid);
            shared.remaining.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Access the process-wide persistent parallel pool.
#[must_use]
pub fn global_par_pool() -> &'static ParPool {
    static POOL: OnceLock<ParPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        ParPool::new(n)
    })
}
