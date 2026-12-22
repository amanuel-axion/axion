pub mod byte_map;

use std::collections::HashMap;

use crate::tokenizer::byte_map::{byte_to_gpt2_char, unicode_to_gpt2_byte};

const SPECIALS: &[&str] = &[
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|im_start|>",
    "<|im_end|>",
];

pub struct Tokenizer {
    pub tokens: Vec<String>,
    token_to_id: HashMap<String, usize>,
    bpe_ranks: HashMap<(String, String), usize>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
}

impl Tokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(id);
        }

        let mut bpe_ranks = HashMap::with_capacity(merges.len());
        for (rank, line) in merges.into_iter().enumerate() {
            if let Some((left, right)) = line.split_once(' ') {
                bpe_ranks.insert((left.to_string(), right.to_string()), rank);
            }
        }

        Self {
            tokens,
            token_to_id,
            bpe_ranks,
            bos_token_id,
            eos_token_id,
        }
    }

    pub fn is_stop_token(&self, token_id: usize) -> bool {
        if u32::try_from(token_id).ok() == self.eos_token_id {
            return true;
        }
        matches!(
            self.tokens.get(token_id).map(String::as_str),
            Some("<|eot_id|>" | "<|im_end|>" | "<|end_of_text|>")
        )
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::new();
        if let Some(bos) = self.bos_token_id {
            if !text.starts_with("<|begin_of_text|>") {
                ids.push(bos as usize);
            }
        }

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for &sp in SPECIALS {
                if let Some(idx) = rest.find(sp) {
                    if earliest.is_none_or(|(best, _)| idx < best) {
                        earliest = Some((idx, sp));
                    }
                }
            }
            match earliest {
                Some((0, sp)) => {
                    if let Some(&id) = self.token_to_id.get(sp) {
                        ids.push(id);
                    }
                    rest = &rest[sp.len()..];
                }
                Some((idx, _)) => {
                    self.encode_plain(&rest[..idx], &mut ids);
                    rest = &rest[idx..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<usize>) {
        if !self.bpe_ranks.is_empty() {
            self.encode_bpe(text, ids);
            return;
        }
        self.encode_longest_match(text, ids);
    }

    fn encode_bpe(&self, text: &str, ids: &mut Vec<usize>) {
        // Split on whitespace boundaries while attaching leading space to the next word (GPT-2 style).
        let mut start = 0;
        let bytes = text.as_bytes();
        while start < bytes.len() {
            let mut end = start;
            while end < bytes.len() && bytes[end] == b' ' {
                end += 1;
            }
            while end < bytes.len() && bytes[end] != b' ' {
                end += 1;
            }
            let piece = &text[start..end];
            start = end;
            if piece.is_empty() {
                continue;
            }

            let mut symbols: Vec<String> = piece
                .bytes()
                .map(|b| byte_to_gpt2_char(b).to_string())
                .collect();

            while symbols.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..(symbols.len() - 1) {
                    if let Some(&rank) = self
                        .bpe_ranks
                        .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let right = symbols.remove(idx + 1);
                symbols[idx].push_str(&right);
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    ids.push(id);
                }
            }
        }
    }

    fn encode_longest_match(&self, text: &str, ids: &mut Vec<usize>) {
        let encoded: String = text.bytes().map(byte_to_gpt2_char).collect();
        let chars: Vec<char> = encoded.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let max_len = (chars.len() - i).min(24);
            let mut matched = None;
            for len in (1..=max_len).rev() {
                let cand: String = chars[i..i + len].iter().collect();
                if let Some(&id) = self.token_to_id.get(&cand) {
                    matched = Some((id, len));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                ids.push(id);
                i += len;
            } else {
                i += 1;
            }
        }
    }

    pub fn decode_token_bytes(&self, token_id: usize) -> Vec<u8> {
        let Some(raw) = self.tokens.get(token_id) else {
            return Vec::new();
        };
        if raw.contains('▁') {
            return raw.replace('▁', " ").into_bytes();
        }
        let mut bytes = Vec::with_capacity(raw.len());
        for ch in raw.chars() {
            if let Some(byte) = unicode_to_gpt2_byte(ch) {
                bytes.push(byte);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        bytes
    }

    pub fn decode_token(&self, token_id: usize) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(token_id)).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_merges_by_priority_rank() {
        let tokens = vec![
            "a".into(),
            "b".into(),
            "c".into(),
            "ab".into(),
            "bc".into(),
            "abc".into(),
        ];
        // Rank 0 merges b+c -> bc, rank 1 merges a+bc -> abc
        let merges = vec!["b c".into(), "a bc".into()];
        let tok = Tokenizer::new(tokens, merges, None, None);
        assert_eq!(tok.encode("abc"), vec![5]);
    }
}
