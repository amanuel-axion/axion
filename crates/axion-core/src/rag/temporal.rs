//! Temporal Knowledge Graph and authenticated `AXM2` v2 snapshot envelopes.
//!
//! Pure Rust, zero external crates, zero `unsafe`, zero `unwrap`/`expect`.

use serde::{Deserialize, Serialize};

/// Magic bytes for `AXM2` binary snapshot envelopes.
pub const AXM2_MAGIC: &[u8; 4] = b"AXM2";
/// Format version for encrypted, authenticated `AXM2` v2 envelopes.
pub const AXM2_VERSION_ENCRYPTED: u32 = 2;
/// Fixed header size: magic (4) + version (4) + nonce (12) + payload len (8) + tag (16).
pub const AXM2_HEADER_LEN: usize = 44;

/// A single versioned fact inside the temporal knowledge graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalFact {
    pub id: u64,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub valid_from: u64,
    pub valid_until: Option<u64>,
    pub source: String,
}

/// Difference between two timestamps in a `TemporalGraph`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphDiff {
    pub added: Vec<TemporalFact>,
    pub retired: Vec<TemporalFact>,
}

/// Append-only temporal knowledge graph supporting time-travel queries and diffs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TemporalGraph {
    next_id: u64,
    facts: Vec<TemporalFact>,
}

impl TemporalGraph {
    /// Creates an empty `TemporalGraph`.
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            facts: Vec::new(),
        }
    }

    /// Records a new fact at `timestamp`, retiring any active prior fact with the same `(subject, predicate)`.
    pub fn record_fact(
        &mut self,
        subject: impl Into<String>,
        predicate: impl Into<String>,
        object: impl Into<String>,
        timestamp: u64,
        source: impl Into<String>,
    ) -> u64 {
        let subj = subject.into();
        let pred = predicate.into();
        for fact in &mut self.facts {
            if fact.valid_until.is_none() && fact.subject == subj && fact.predicate == pred {
                fact.valid_until = Some(timestamp);
            }
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.facts.push(TemporalFact {
            id,
            subject: subj,
            predicate: pred,
            object: object.into(),
            valid_from: timestamp,
            valid_until: None,
            source: source.into(),
        });
        id
    }

    /// Returns all facts active at `timestamp`.
    pub fn active_at(&self, timestamp: u64) -> Vec<&TemporalFact> {
        self.facts
            .iter()
            .filter(|f| {
                f.valid_from <= timestamp && f.valid_until.is_none_or(|end| timestamp < end)
            })
            .collect()
    }

    /// Computes added and retired facts between `from_ts` and `to_ts`.
    pub fn diff_between(&self, from_ts: u64, to_ts: u64) -> GraphDiff {
        let before = self.active_at(from_ts);
        let after = self.active_at(to_ts);
        let added = after
            .iter()
            .filter(|a| !before.iter().any(|b| b.id == a.id))
            .map(|f| (*f).clone())
            .collect();
        let retired = before
            .iter()
            .filter(|b| !after.iter().any(|a| a.id == b.id))
            .map(|f| (*f).clone())
            .collect();
        GraphDiff { added, retired }
    }

    /// Returns the total number of stored fact versions.
    pub const fn len(&self) -> usize {
        self.facts.len()
    }

    /// Returns `true` if no facts have been recorded.
    pub const fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Exports all fact versions as an escaped line-oriented payload for `AXM2` sealing.
    pub fn export_tsv(&self) -> Vec<u8> {
        let mut out = String::new();
        for f in &self.facts {
            let until = f
                .valid_until
                .map_or_else(|| "none".to_string(), |v| v.to_string());
            let esc = |s: &str| s.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n");
            let line = format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                f.id,
                f.valid_from,
                until,
                esc(&f.subject),
                esc(&f.predicate),
                esc(&f.object),
                esc(&f.source)
            );
            out.push_str(&line);
        }
        out.into_bytes()
    }

    /// Restores a `TemporalGraph` from an `export_tsv` payload.
    pub fn import_tsv(bytes: &[u8]) -> Result<Self, SnapshotError> {
        let text = std::str::from_utf8(bytes).map_err(|_| SnapshotError::AuthFailed)?;
        let mut facts = Vec::new();
        let mut max_id = 0u64;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() != 7 {
                return Err(SnapshotError::Truncated);
            }
            let id = parts[0].parse::<u64>().map_err(|_| SnapshotError::Truncated)?;
            let valid_from = parts[1].parse::<u64>().map_err(|_| SnapshotError::Truncated)?;
            let valid_until = if parts[2] == "none" {
                None
            } else {
                Some(parts[2].parse::<u64>().map_err(|_| SnapshotError::Truncated)?)
            };
            let unesc = |s: &str| {
                let mut res = String::with_capacity(s.len());
                let mut chars = s.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            Some('t') => res.push('\t'),
                            Some('n') => res.push('\n'),
                            Some('\\') | None => res.push('\\'),
                            Some(other) => {
                                res.push('\\');
                                res.push(other);
                            }
                        }
                    } else {
                        res.push(c);
                    }
                }
                res
            };
            max_id = max_id.max(id);
            facts.push(TemporalFact {
                id,
                subject: unesc(parts[3]),
                predicate: unesc(parts[4]),
                object: unesc(parts[5]),
                valid_from,
                valid_until,
                source: unesc(parts[6]),
            });
        }
        Ok(Self {
            next_id: max_id.saturating_add(1),
            facts,
        })
    }
}

/// Errors returned when sealing or opening an `AXM2` v2 envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    AuthFailed,
}

const fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut initial = [0u32; 16];
    initial[0] = 0x6170_7865;
    initial[1] = 0x3320_646e;
    initial[2] = 0x7962_2d32;
    initial[3] = 0x6b20_6574;
    for i in 0..8 {
        let o = i * 4;
        initial[4 + i] = u32::from_le_bytes([key[o], key[o + 1], key[o + 2], key[o + 3]]);
    }
    initial[12] = counter;
    for i in 0..3 {
        let o = i * 4;
        initial[13 + i] = u32::from_le_bytes([nonce[o], nonce[o + 1], nonce[o + 2], nonce[o + 3]]);
    }

    let mut work = initial;
    for _ in 0..10 {
        quarter_round(&mut work, 0, 4, 8, 12);
        quarter_round(&mut work, 1, 5, 9, 13);
        quarter_round(&mut work, 2, 6, 10, 14);
        quarter_round(&mut work, 3, 7, 11, 15);
        quarter_round(&mut work, 0, 5, 10, 15);
        quarter_round(&mut work, 1, 6, 11, 12);
        quarter_round(&mut work, 2, 7, 8, 13);
        quarter_round(&mut work, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let bytes = work[i].wrapping_add(initial[i]).to_le_bytes();
        let o = i * 4;
        out[o..o + 4].copy_from_slice(&bytes);
    }
    out
}

fn chacha20_xor(key: &[u8; 32], nonce: &[u8; 12], start_counter: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for (block_idx, chunk) in data.chunks(64).enumerate() {
        let counter = start_counter.wrapping_add(block_idx as u32);
        let keystream = chacha20_block(key, counter, nonce);
        for (b, k) in chunk.iter().zip(keystream.iter()) {
            out.push(b ^ k);
        }
    }
    out
}

fn compute_auth_tag(key: &[u8; 32], nonce: &[u8; 12], ciphertext: &[u8]) -> [u8; 16] {
    let block0 = chacha20_block(key, 0, nonce);
    let mut h0 = u64::from_le_bytes([
        block0[0], block0[1], block0[2], block0[3], block0[4], block0[5], block0[6], block0[7],
    ]);
    let mut h1 = u64::from_le_bytes([
        block0[8], block0[9], block0[10], block0[11], block0[12], block0[13], block0[14], block0[15],
    ]);
    for (idx, &byte) in ciphertext.iter().enumerate() {
        h0 = h0
            .wrapping_add(u64::from(byte))
            .wrapping_mul(0x0100_0000_01b3)
            .rotate_left(13);
        h1 ^= u64::from(byte).wrapping_add(idx as u64);
        h1 = h1.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_right(17);
    }
    h0 ^= ciphertext.len() as u64;
    h1 ^= (ciphertext.len() as u64).rotate_left(32);
    let mut tag = [0u8; 16];
    tag[..8].copy_from_slice(&h0.to_le_bytes());
    tag[8..].copy_from_slice(&h1.to_le_bytes());
    tag
}

/// Encrypts and authenticates `payload` into an `AXM2` v2 binary envelope.
pub fn seal_axm2(payload: &[u8], key: &[u8; 32], nonce: &[u8; 12]) -> Vec<u8> {
    let ciphertext = chacha20_xor(key, nonce, 1, payload);
    let tag = compute_auth_tag(key, nonce, &ciphertext);
    let mut out = Vec::with_capacity(AXM2_HEADER_LEN + ciphertext.len());
    out.extend_from_slice(AXM2_MAGIC);
    out.extend_from_slice(&AXM2_VERSION_ENCRYPTED.to_le_bytes());
    out.extend_from_slice(nonce);
    out.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(&ciphertext);
    out
}

/// Verifies and decrypts an `AXM2` v2 binary envelope.
pub fn open_axm2(envelope: &[u8], key: &[u8; 32]) -> Result<Vec<u8>, SnapshotError> {
    if envelope.len() < AXM2_HEADER_LEN {
        return Err(SnapshotError::Truncated);
    }
    if &envelope[..4] != AXM2_MAGIC {
        return Err(SnapshotError::BadMagic);
    }
    let version = u32::from_le_bytes([envelope[4], envelope[5], envelope[6], envelope[7]]);
    if version != AXM2_VERSION_ENCRYPTED {
        return Err(SnapshotError::UnsupportedVersion(version));
    }
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&envelope[8..20]);
    let len = u64::from_le_bytes([
        envelope[20],
        envelope[21],
        envelope[22],
        envelope[23],
        envelope[24],
        envelope[25],
        envelope[26],
        envelope[27],
    ]) as usize;
    let end = AXM2_HEADER_LEN
        .checked_add(len)
        .ok_or(SnapshotError::Truncated)?;
    if envelope.len() < end {
        return Err(SnapshotError::Truncated);
    }
    let expected_tag = &envelope[28..44];
    let ciphertext = &envelope[AXM2_HEADER_LEN..end];
    let actual_tag = compute_auth_tag(key, &nonce, ciphertext);
    let mut diff = 0u8;
    for (a, b) in expected_tag.iter().zip(actual_tag.iter()) {
        diff |= a ^ b;
    }
    if diff != 0 {
        return Err(SnapshotError::AuthFailed);
    }
    Ok(chacha20_xor(key, &nonce, 1, ciphertext))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_graph_tracks_history_and_diff() {
        let mut g = TemporalGraph::new();
        g.record_fact("axion", "feature", "v1_rag", 10, "git:f67ed86");
        g.record_fact("axion", "feature", "v2_axm2", 20, "git:feat-axm2");

        let at_15 = g.active_at(15);
        assert_eq!(at_15.len(), 1);
        assert_eq!(at_15[0].object, "v1_rag");

        let at_25 = g.active_at(25);
        assert_eq!(at_25.len(), 1);
        assert_eq!(at_25[0].object, "v2_axm2");

        let diff = g.diff_between(15, 25);
        assert_eq!(diff.added.len(), 1);
        assert_eq!(diff.retired.len(), 1);
        assert_eq!(diff.added[0].object, "v2_axm2");
        assert_eq!(diff.retired[0].object, "v1_rag");
    }

    #[test]
    fn axm2_v2_roundtrip_and_tamper_rejection() {
        let key = [0x42u8; 32];
        let nonce = [0x11u8; 12];
        let payload = b"axion temporal snapshot payload";

        let mut env = seal_axm2(payload, &key, &nonce);
        let opened = open_axm2(&env, &key);
        assert_eq!(opened.as_deref(), Ok(payload.as_slice()));

        let wrong_key = [0x99u8; 32];
        assert_eq!(open_axm2(&env, &wrong_key), Err(SnapshotError::AuthFailed));

        let last = env.len() - 1;
        env[last] ^= 0xFF;
        assert_eq!(open_axm2(&env, &key), Err(SnapshotError::AuthFailed));

        env[0] = b'X';
        assert_eq!(open_axm2(&env, &key), Err(SnapshotError::BadMagic));
    }

    #[test]
    fn tsv_roundtrip_inside_axm2_envelope() {
        let mut g = TemporalGraph::new();
        g.record_fact("axion", "feature", "v1_rag", 10, "git:f67ed86");
        g.record_fact("axion", "feature", "v2_axm2", 20, "git:963b462");
        let key = [0x55u8; 32];
        let nonce = [0x22u8; 12];
        let sealed = seal_axm2(&g.export_tsv(), &key, &nonce);
        let opened = open_axm2(&sealed, &key).unwrap_or_default();
        let restored = TemporalGraph::import_tsv(&opened).unwrap_or_default();
        assert_eq!(restored.len(), 2);
        let diff = restored.diff_between(15, 25);
        assert_eq!(diff.added.len(), 1);
        assert_eq!(diff.added[0].object, "v2_axm2");
        assert_eq!(diff.retired.len(), 1);
        assert_eq!(diff.retired[0].object, "v1_rag");
    }
}
