//! Pure-Rust, zero-dependency RFC 1950 (zlib) / RFC 1951 (DEFLATE) inflater.
//!
//! Zero `unsafe`, zero `unwrap`/`expect`, and strict output-size cap to defend
//! against malformed or bomb-compressed PDF streams.

const MAX_CODE_BITS: usize = 15;
const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
    13, 13,
];
const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn fill(&mut self, need: u8) {
        while self.bits < need {
            if let Some(&b) = self.data.get(self.pos) {
                self.buf |= u64::from(b) << self.bits;
                self.pos += 1;
                self.bits += 8;
            } else {
                break;
            }
        }
    }

    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        self.fill(n);
        if self.bits < n {
            return None;
        }
        let mask = (1u64 << n) - 1;
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.bits -= n;
        Some(val)
    }

    const fn align_byte(&mut self) {
        let drop_bits = self.bits & 7;
        self.buf >>= drop_bits;
        self.bits -= drop_bits;
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        self.align_byte();
        let buffered = usize::from(self.bits / 8);
        if buffered > self.pos {
            return None;
        }
        let start = self.pos - buffered;
        self.buf = 0;
        self.bits = 0;
        let end = start.checked_add(len)?;
        let slice = self.data.get(start..end)?;
        self.pos = end;
        Some(slice)
    }
}

struct HuffTable {
    counts: [usize; MAX_CODE_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0usize; MAX_CODE_BITS + 1];
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_CODE_BITS {
                return None;
            }
            if l > 0 {
                counts[l] += 1;
            }
        }
        let mut left = 1i32;
        for &c in &counts[1..] {
            left <<= 1;
            left -= i32::try_from(c).ok()?;
            if left < 0 {
                return None;
            }
        }
        let mut offsets = [0usize; MAX_CODE_BITS + 1];
        for l in 1..MAX_CODE_BITS {
            offsets[l + 1] = offsets[l] + counts[l];
        }
        let total = offsets[MAX_CODE_BITS] + counts[MAX_CODE_BITS];
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                let slot = offsets.get_mut(l)?;
                let dst = symbols.get_mut(*slot)?;
                *dst = u16::try_from(sym).ok()?;
                *slot += 1;
            }
        }
        Some(Self { counts, symbols })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Option<u16> {
        let mut code = 0usize;
        let mut first = 0usize;
        let mut index = 0usize;
        for &count in &self.counts[1..] {
            let bit = reader.read_bits(1)? as usize;
            code |= bit;
            if code < first + count {
                return self.symbols.get(index + (code - first)).copied();
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

fn fixed_tables() -> Option<(HuffTable, HuffTable)> {
    let mut litlen = [0u8; 288];
    for (i, slot) in litlen.iter_mut().enumerate() {
        *slot = if i <= 143 {
            8
        } else if i <= 255 {
            9
        } else if i <= 279 {
            7
        } else {
            8
        };
    }
    let dist = [5u8; 32];
    Some((HuffTable::build(&litlen)?, HuffTable::build(&dist)?))
}

fn decode_dynamic_tables(reader: &mut BitReader<'_>) -> Option<(HuffTable, HuffTable)> {
    let hlit = reader.read_bits(5)? as usize + 257;
    let hdist = reader.read_bits(5)? as usize + 1;
    let hclen = reader.read_bits(4)? as usize + 4;
    if hlit > 286 || hdist > 30 {
        return None;
    }

    let mut cl_lens = [0u8; 19];
    for &idx in CODE_LEN_ORDER.iter().take(hclen) {
        let slot = cl_lens.get_mut(idx)?;
        *slot = reader.read_bits(3)? as u8;
    }
    let cl_table = HuffTable::build(&cl_lens)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = cl_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let prev = *lengths.last()?;
                let repeat = reader.read_bits(2)? as usize + 3;
                for _ in 0..repeat {
                    if lengths.len() >= total {
                        return None;
                    }
                    lengths.push(prev);
                }
            }
            17 => {
                let repeat = reader.read_bits(3)? as usize + 3;
                for _ in 0..repeat {
                    if lengths.len() >= total {
                        return None;
                    }
                    lengths.push(0);
                }
            }
            18 => {
                let repeat = reader.read_bits(7)? as usize + 11;
                for _ in 0..repeat {
                    if lengths.len() >= total {
                        return None;
                    }
                    lengths.push(0);
                }
            }
            _ => return None,
        }
    }

    let lit_table = HuffTable::build(lengths.get(..hlit)?)?;
    let dist_table = HuffTable::build(lengths.get(hlit..)?)?;
    Some((lit_table, dist_table))
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    lit_table: &HuffTable,
    dist_table: &HuffTable,
    out: &mut Vec<u8>,
    max_output: usize,
) -> Option<()> {
    loop {
        let sym = lit_table.decode(reader)?;
        match sym {
            0..=255 => {
                if out.len() >= max_output {
                    return None;
                }
                out.push(sym as u8);
            }
            256 => return Some(()),
            257..=285 => {
                let len_idx = usize::from(sym - 257);
                let base_len = *LEN_BASE.get(len_idx)?;
                let extra_bits = *LEN_EXTRA.get(len_idx)?;
                let length = base_len + reader.read_bits(extra_bits)? as usize;

                let dist_sym = usize::from(dist_table.decode(reader)?);
                let base_dist = *DIST_BASE.get(dist_sym)?;
                let dist_extra = *DIST_EXTRA.get(dist_sym)?;
                let distance = base_dist + reader.read_bits(dist_extra)? as usize;

                if distance == 0 || distance > out.len() || out.len().saturating_add(length) > max_output {
                    return None;
                }
                for _ in 0..length {
                    let b = *out.get(out.len() - distance)?;
                    out.push(b);
                }
            }
            _ => return None,
        }
    }
}

/// Decompresses a raw RFC 1951 DEFLATE bitstream with a strict `max_output` cap.
pub fn inflate_deflate(data: &[u8], max_output: usize) -> Option<Vec<u8>> {
    let mut reader = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let header = reader.read_aligned_bytes(4)?;
                let len = usize::from(u16::from_le_bytes([header[0], header[1]]));
                let nlen = usize::from(u16::from_le_bytes([header[2], header[3]]));
                if (len ^ nlen) != 0xFFFF {
                    return None;
                }
                if out.len().saturating_add(len) > max_output {
                    return None;
                }
                let raw = reader.read_aligned_bytes(len)?;
                out.extend_from_slice(raw);
            }
            1 => {
                let (lit, dist) = fixed_tables()?;
                decode_huffman_block(&mut reader, &lit, &dist, &mut out, max_output)?;
            }
            2 => {
                let (lit, dist) = decode_dynamic_tables(&mut reader)?;
                decode_huffman_block(&mut reader, &lit, &dist, &mut out, max_output)?;
            }
            _ => return None,
        }
        if bfinal == 1 {
            return Some(out);
        }
    }
}

/// Decompresses an RFC 1950 zlib-wrapped stream (as used by PDF `/FlateDecode`).
pub fn inflate_zlib(data: &[u8], max_output: usize) -> Option<Vec<u8>> {
    if data.len() < 6 {
        return None;
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 {
        return None;
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return None;
    }
    if (flg & 0x20) != 0 {
        return None;
    }
    inflate_deflate(&data[2..data.len() - 4], max_output)
}

#[cfg(test)]
mod tests {
    use super::inflate_zlib;

    #[test]
    fn inflates_stored_zlib_stream() {
        // zlib.compress(b"Hello Axion PDF!", level=0)
        let z: [u8; 27] = [
            0x78, 0x01, 0x01, 0x10, 0x00, 0xef, 0xff, b'H', b'e', b'l', b'l', b'o', b' ', b'A',
            b'x', b'i', b'o', b'n', b' ', b'P', b'D', b'F', b'!', 0x2f, 0x9b, 0x05, 0x9a,
        ];
        let out = inflate_zlib(&z, 1024);
        assert_eq!(out.as_deref(), Some(b"Hello Axion PDF!".as_slice()));
    }

    #[test]
    fn rejects_corrupt_header_and_enforces_cap() {
        assert_eq!(inflate_zlib(&[0x78, 0x9c], 1024), None);
        assert_eq!(inflate_zlib(&[0x79, 0x9c, 0, 0, 0, 0], 1024), None);
        let z: [u8; 27] = [
            0x78, 0x01, 0x01, 0x10, 0x00, 0xef, 0xff, b'H', b'e', b'l', b'l', b'o', b' ', b'A',
            b'x', b'i', b'o', b'n', b' ', b'P', b'D', b'F', b'!', 0x2f, 0x9b, 0x05, 0x9a,
        ];
        assert_eq!(inflate_zlib(&z, 4), None);
    }

    #[test]
    fn inflates_compressed_flate_pdf_stream() {
        let z: &[u8] = &[0x78, 0x9c, 0x73, 0x0a, 0x51, 0xd0, 0xf0, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x70, 0xcb, 0x49, 0x2c, 0x49, 0x75, 0x49, 0x4d, 0xce, 0x4f, 0x49, 0x55, 0x70, 0xac, 0xc8, 0xcc, 0xcf, 0x53, 0x08, 0x72, 0x74, 0xd7, 0x54, 0x08, 0xc9, 0x52, 0xd0, 0x88, 0x4a, 0x2d, 0xca, 0x57, 0x48, 0x49, 0x2d, 0x28, 0x56, 0x04, 0xf3, 0x5d, 0x43, 0x00, 0xda, 0xa3, 0x10, 0xd8];
        let out = inflate_zlib(z, 4096);
        assert_eq!(out.as_deref(), Some(b"BT (Hello FlateDecode Axion RAG) Tj (Zero deps!) Tj ET".as_slice()));
    }
}
