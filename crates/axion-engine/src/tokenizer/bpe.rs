use std::collections::HashMap;
use std::hash::BuildHasher;

use crate::tokenizer::byte_map::byte_to_gpt2_char;

/// Splits plain text into GPT-2 / Llama-style pre-tokenization chunks.
///
/// Separates whitespace/newline runs, optional leading-space word runs,
/// digit runs, and punctuation/symbol runs so BPE merges match vocabulary training.
#[must_use]
pub fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut iter = text.char_indices().peekable();

    while let Some((start, ch)) = iter.next() {
        let mut end = start + ch.len_utf8();

        if ch == ' ' {
            if let Some(&(_, next)) = iter.peek() {
                if next.is_alphabetic() {
                    while let Some(&(_, c)) = iter.peek() {
                        if c.is_alphabetic() {
                            end += c.len_utf8();
                            let _ = iter.next();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                    continue;
                }
                if next.is_ascii_digit() {
                    while let Some(&(_, c)) = iter.peek() {
                        if c.is_ascii_digit() {
                            end += c.len_utf8();
                            let _ = iter.next();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..end]);
                    continue;
                }
            }
            while let Some(&(_, c)) = iter.peek() {
                if c == ' ' {
                    end += c.len_utf8();
                    let _ = iter.next();
                } else {
                    break;
                }
            }
        } else if ch.is_alphabetic() {
            while let Some(&(_, c)) = iter.peek() {
                if c.is_alphabetic() {
                    end += c.len_utf8();
                    let _ = iter.next();
                } else {
                    break;
                }
            }
        } else if ch.is_ascii_digit() {
            while let Some(&(_, c)) = iter.peek() {
                if c.is_ascii_digit() {
                    end += c.len_utf8();
                    let _ = iter.next();
                } else {
                    break;
                }
            }
        } else if ch.is_whitespace() {
            while let Some(&(_, c)) = iter.peek() {
                if c.is_whitespace() && c != ' ' {
                    end += c.len_utf8();
                    let _ = iter.next();
                } else {
                    break;
                }
            }
        }

        chunks.push(&text[start..end]);
    }

    chunks
}

/// Encodes plain text using rank-priority BPE merges loaded from `GGUF`.
pub fn encode_bpe<S: BuildHasher>(
    text: &str,
    token_to_id: &HashMap<String, usize, S>,
    bpe_ranks: &HashMap<(String, String), usize, S>,
    ids: &mut Vec<usize>,
) {
    for piece in pre_tokenize(text) {
        let mut symbols: Vec<String> = piece
            .bytes()
            .map(|b| byte_to_gpt2_char(b).to_string())
            .collect();

        while symbols.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..(symbols.len() - 1) {
                if let Some(&rank) = bpe_ranks.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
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
            if let Some(&id) = token_to_id.get(&sym) {
                ids.push(id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_tokenize_splits_punctuation_and_newlines() {
        let chunks = pre_tokenize("Hello, world!\n42");
        assert_eq!(chunks, vec!["Hello", ",", " world", "!", "\n", "42"]);
    }
}
