use std::ops::Range;
use std::sync::Arc;

use memmap2::Mmap;

use crate::kernels::q8_0::{dot_q8_0, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

/// Zero-allocation, safe parallel `Q8_0` matmul dispatcher.
///
/// Uses `std::thread::scope` gated by matrix size to avoid channel/Vec allocation overhead
/// while keeping strictly zero `unsafe` code outside `Mmap::map` and `dot_q8_0_avx2`.
pub struct ThreadPool {
    mmap: Arc<Mmap>,
    n_threads: usize,
}

impl ThreadPool {
    pub const fn new(mmap: Arc<Mmap>, n_threads: usize) -> Self {
        Self { mmap, n_threads }
    }

    pub fn matmul_q8(&self, weight_range: &Range<usize>, x: &[f32], out: &mut [f32]) {
        let bytes = &self.mmap[weight_range.clone()];
        let row_bytes = (x.len() / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
        let total_ops = out.len() * x.len();

        let threads = if self.n_threads <= 1 || total_ops < 4_000_000 {
            1
        } else if total_ops < 16_000_000 {
            self.n_threads.min(4)
        } else {
            self.n_threads
        };

        if threads == 1 {
            for (i, dst) in out.iter_mut().enumerate() {
                let row = &bytes[i * row_bytes..(i + 1) * row_bytes];
                *dst = dot_q8_0(row, x);
            }
            return;
        }

        let chunk_rows = out.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for (t_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                let row_start = t_idx * chunk_rows;
                let byte_start = row_start * row_bytes;
                let byte_end = byte_start + out_chunk.len() * row_bytes;
                let weight_chunk = &bytes[byte_start..byte_end];
                scope.spawn(move || {
                    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
                        let row = &weight_chunk[local_i * row_bytes..(local_i + 1) * row_bytes];
                        *dst = dot_q8_0(row, x);
                    }
                });
            }
        });
    }
}
