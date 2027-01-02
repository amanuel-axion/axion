//! Zero-allocation power-of-2 circular `f32` audio buffer.

/// Fixed-capacity `f32` circular buffer with `O(1)` push/pop and zero hot-path allocations.
#[derive(Debug, Clone)]
pub struct AudioRing {
    buf: Vec<f32>,
    mask: usize,
    head: usize,
    tail: usize,
}

impl AudioRing {
    /// Creates a ring buffer whose capacity is rounded up to a power of two (minimum `16`).
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity.max(16).next_power_of_two();
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            head: 0,
            tail: 0,
        }
    }

    /// Returns the number of queued samples.
    pub const fn len(&self) -> usize {
        self.head.wrapping_sub(self.tail)
    }

    /// Returns `true` if no samples are queued.
    pub const fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    /// Returns the maximum usable sample capacity.
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Pushes one sample, returning `false` if the buffer is full.
    pub fn push(&mut self, sample: f32) -> bool {
        if self.len() == self.buf.len() {
            return false;
        }
        let idx = self.head & self.mask;
        self.buf[idx] = sample;
        self.head = self.head.wrapping_add(1);
        true
    }

    /// Pops one sample, returning `None` if the buffer is empty.
    pub fn pop(&mut self) -> Option<f32> {
        if self.is_empty() {
            return None;
        }
        let idx = self.tail & self.mask;
        let v = self.buf[idx];
        self.tail = self.tail.wrapping_add(1);
        Some(v)
    }

    /// Pops up to `dst.len()` samples into `dst`, returning the count read.
    pub fn pop_slice(&mut self, dst: &mut [f32]) -> usize {
        let mut n = 0usize;
        for slot in dst.iter_mut() {
            let Some(v) = self.pop() else {
                break;
            };
            *slot = v;
            n += 1;
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_preserves_fifo_order_and_full_bound() {
        let mut ring = AudioRing::with_capacity(16);
        for i in 0..16 {
            assert!(ring.push(i as f32));
        }
        assert!(!ring.push(99.0));
        assert_eq!(ring.len(), 16);

        let mut out = [0.0; 4];
        assert_eq!(ring.pop_slice(&mut out), 4);
        assert_eq!(out, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(ring.len(), 12);
    }
}
