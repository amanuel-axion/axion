//! Pillar 3B: Zero-copy binary parsing, checksums, timing-safe comparison, and byte entropy.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free).

use std::fmt;

/// Error returned on truncated buffers or invalid magic headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinaryError {
    /// Not enough bytes remaining in the slice.
    UnexpectedEof { needed: usize, remaining: usize },
    /// Header magic bytes did not match the expected signature.
    BadMagic,
}

impl fmt::Display for BinaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof { needed, remaining } => {
                write!(f, "unexpected EOF: needed {needed} bytes, {remaining} left")
            }
            Self::BadMagic => write!(f, "invalid header magic bytes"),
        }
    }
}

impl std::error::Error for BinaryError {}

/// Bounds-checked, zero-copy reader over a borrowed byte slice.
#[derive(Debug, Clone, Copy)]
pub struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Borrow the next `len` bytes without allocating.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than `len` bytes remain.
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], BinaryError> {
        let remaining = self.remaining();
        let end = self
            .pos
            .checked_add(len)
            .ok_or(BinaryError::UnexpectedEof {
                needed: len,
                remaining,
            })?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(BinaryError::UnexpectedEof {
                needed: len,
                remaining,
            })?;
        self.pos = end;
        Ok(slice)
    }

    /// Read a single byte.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] at end of input.
    pub fn read_u8(&mut self) -> Result<u8, BinaryError> {
        self.read_bytes(1)?
            .first()
            .copied()
            .ok_or(BinaryError::UnexpectedEof {
                needed: 1,
                remaining: 0,
            })
    }

    /// Read a little-endian `u16`.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than 2 bytes remain.
    pub fn read_u16_le(&mut self) -> Result<u16, BinaryError> {
        let bytes: [u8; 2] = self
            .read_bytes(2)?
            .try_into()
            .map_err(|_| BinaryError::UnexpectedEof {
                needed: 2,
                remaining: self.remaining(),
            })?;
        Ok(u16::from_le_bytes(bytes))
    }

    /// Read a little-endian `u32`.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than 4 bytes remain.
    pub fn read_u32_le(&mut self) -> Result<u32, BinaryError> {
        let bytes: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| BinaryError::UnexpectedEof {
                needed: 4,
                remaining: self.remaining(),
            })?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Read a big-endian `u32` (network byte order).
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than 4 bytes remain.
    pub fn read_u32_be(&mut self) -> Result<u32, BinaryError> {
        let bytes: [u8; 4] = self
            .read_bytes(4)?
            .try_into()
            .map_err(|_| BinaryError::UnexpectedEof {
                needed: 4,
                remaining: self.remaining(),
            })?;
        Ok(u32::from_be_bytes(bytes))
    }

    /// Read a little-endian `u64`.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than 8 bytes remain.
    pub fn read_u64_le(&mut self) -> Result<u64, BinaryError> {
        let bytes: [u8; 8] = self
            .read_bytes(8)?
            .try_into()
            .map_err(|_| BinaryError::UnexpectedEof {
                needed: 8,
                remaining: self.remaining(),
            })?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Read a little-endian IEEE 754 `f32`.
    ///
    /// # Errors
    /// Returns [`BinaryError::UnexpectedEof`] if fewer than 4 bytes remain.
    pub fn read_f32_le(&mut self) -> Result<f32, BinaryError> {
        Ok(f32::from_bits(self.read_u32_le()?))
    }
}

/// Verify that `data` starts with the exact `expected` magic header.
///
/// # Errors
/// Returns [`BinaryError::UnexpectedEof`] if shorter than `expected`, or [`BinaryError::BadMagic`].
pub fn verify_magic(data: &[u8], expected: &[u8]) -> Result<(), BinaryError> {
    let prefix = data.get(..expected.len()).ok_or(BinaryError::UnexpectedEof {
        needed: expected.len(),
        remaining: data.len(),
    })?;
    if prefix == expected {
        Ok(())
    } else {
        Err(BinaryError::BadMagic)
    }
}

/// Standard IEEE 802.3 `CRC-32` checksum (polynomial `0xEDB8_8320`).
#[must_use]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Fast deterministic 64-bit `FNV-1a` non-cryptographic hash.
#[must_use]
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325_u64;
    for &byte in data {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01B3);
    }
    hash
}

/// Constant-time equality check to reduce timing side-channel leaks for equal-length secrets.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Shannon entropy of a byte slice in bits per byte (`0.0` to `8.0`).
#[must_use]
pub fn shannon_entropy_bytes(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in data {
        if let Some(slot) = counts.get_mut(usize::from(b)) {
            *slot += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let total = data.len() as f64;
    let mut entropy = 0.0;
    for c in counts {
        if c == 0 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let p = (c as f64) / total;
        entropy = (-p).mul_add(p.log2(), entropy);
    }
    entropy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_copy_reader_and_magic_check() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0x0102_0304_u32.to_be_bytes());
        buf.extend_from_slice(&1.5_f32.to_le_bytes());

        assert_eq!(verify_magic(&buf, b"GGUF"), Ok(()));
        assert_eq!(verify_magic(&buf, b"AXM2"), Err(BinaryError::BadMagic));

        let mut r = ByteReader::new(&buf);
        assert_eq!(r.read_bytes(4), Ok(&b"GGUF"[..]));
        assert_eq!(r.read_u32_le(), Ok(3));
        assert_eq!(r.read_u32_be(), Ok(0x0102_0304));
        assert!(matches!(r.read_f32_le(), Ok(v) if (v - 1.5).abs() < 1e-6));
        assert_eq!(r.remaining(), 0);
        assert!(matches!(r.read_u8(), Err(BinaryError::UnexpectedEof { .. })));
    }

    #[test]
    fn crc32_fnv_constant_time_and_entropy() {
        // Canonical IEEE 802.3 check value for "123456789".
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
        assert_ne!(fnv1a_64(b"axion"), fnv1a_64(b"axion2"));

        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secres"));
        assert!(!constant_time_eq(b"short", b"longer"));

        assert!((shannon_entropy_bytes(&[0x41; 64]) - 0.0).abs() < 1e-12);
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        assert!((shannon_entropy_bytes(&all_bytes) - 8.0).abs() < 1e-12);
    }
}
