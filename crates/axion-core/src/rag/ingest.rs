//! Multi-format zero-dependency document & code ingestion with FNV-1a incremental hashing.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::binary::fnv1a_64;

/// Maximum raw file size ingested per file (16 MiB) to bound RAM usage.
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Fallback max lines per chunk when a single block/file has no inner boundaries.
const MAX_CHUNK_LINES: usize = 64;
/// Overlap lines for plain text / JSON / CSV chunk windows.
const TEXT_OVERLAP_LINES: usize = 8;

/// Format category of an ingested chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkKind {
    Code,
    Markdown,
    Text,
    JsonCsv,
    Pdf,
}

/// A single source-grounded chunk carrying exact 1-indexed line coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// Relative or display path of the source file.
    pub path: String,
    /// 1-indexed starting line number in the source file.
    pub start_line: usize,
    /// 1-indexed inclusive ending line number in the source file.
    pub end_line: usize,
    /// Format kind of the source file.
    pub kind: ChunkKind,
    /// Detected symbol/heading name, if any (e.g. `fn route_prompt` or `## Architecture`).
    pub symbol: Option<String>,
    /// Text body of the chunk.
    pub content: String,
    /// FNV-1a 64-bit hash of the full source file bytes for incremental re-indexing.
    pub file_hash: u64,
}

impl Chunk {
    /// Formats a canonical citation string such as `src/main.rs:42-89`.
    pub fn citation(&self) -> String {
        format!("{}:{}-{}", self.path, self.start_line, self.end_line)
    }
}

/// Summary report returned after incremental directory/file ingestion.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IngestReport {
    /// Number of files newly parsed and chunked.
    pub indexed_files: usize,
    /// Number of files skipped because their FNV-1a hash was unchanged.
    pub skipped_unchanged: usize,
    /// Number of files skipped due to size limit, binary content, or read errors.
    pub skipped_errors: usize,
    /// Number of PDF files that contained compressed streams requiring zlib.
    pub pdf_compressed_skipped: usize,
    /// All newly created chunks from changed/new files.
    pub chunks: Vec<Chunk>,
    /// Updated `path -> fnv1a_64` hash map for persistent incremental tracking.
    pub file_hashes: HashMap<String, u64>,
}

/// Returns true for supported code, config, text, Markdown, or PDF file extensions.
pub fn is_supported_extension(path: &Path) -> bool {
    classify_extension(path).is_some()
}

fn classify_extension(path: &Path) -> Option<ChunkKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "rs" | "c" | "h" | "cc" | "cpp" | "hpp" | "zig" | "s" | "asm" | "py" | "go" | "sql"
        | "ts" | "tsx" | "mts" | "js" | "jsx" | "mjs" | "swift" | "kt" | "kts" | "java"
        | "cs" | "sh" | "bash" | "zsh" | "ps1" | "toml" => Some(ChunkKind::Code),
        "md" | "markdown" => Some(ChunkKind::Markdown),
        "txt" | "log" | "rst" => Some(ChunkKind::Text),
        "json" | "jsonl" | "csv" | "tsv" => Some(ChunkKind::JsonCsv),
        "pdf" => Some(ChunkKind::Pdf),
        _ => None,
    }
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "target" | "node_modules" | "dist" | "build" | "__pycache__" | ".venv" | ".next"
    )
}

/// Recursively collects supported files under `root` in deterministic sorted order.
pub fn collect_supported_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if root.is_file() {
        if is_supported_extension(root) {
            out.push(root.to_path_buf());
        }
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                let skip = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(should_skip_dir);
                if !skip {
                    stack.push(path);
                }
            } else if ft.is_file() && is_supported_extension(&path) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn detect_code_symbol(trimmed: &str) -> Option<String> {
    let prefixes = [
        "pub async fn ",
        "pub const fn ",
        "pub unsafe fn ",
        "pub(crate) fn ",
        "pub fn ",
        "async fn ",
        "const fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "pub trait ",
        "trait ",
        "impl<",
        "impl ",
        "async def ",
        "def ",
        "class ",
        "export async function ",
        "export function ",
        "function ",
        "export interface ",
        "interface ",
        "export type ",
        "func ",
        "public func ",
        "public actor ",
        "actor ",
        "sealed interface ",
        "public sealed interface ",
        "public record ",
        "public readonly record struct ",
        "public final class ",
        "public class ",
        "public static ",
        "CREATE TABLE ",
        "CREATE INDEX ",
    ];
    for p in prefixes {
        if let Some(rest) = trimmed.strip_prefix(p) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == ':' || *c == '.')
                .collect();
            let label = p.trim();
            if !ident.is_empty() {
                return Some(format!("{label} {ident}"));
            }
            return Some(label.to_string());
        }
    }
    None
}

fn flush_chunk(
    chunks: &mut Vec<Chunk>,
    path: &str,
    range: (usize, usize),
    kind: ChunkKind,
    symbol: Option<String>,
    buf: &mut String,
    file_hash: u64,
) {
    let content = buf.trim_end().to_string();
    buf.clear();
    if content.trim().is_empty() {
        return;
    }
    chunks.push(Chunk {
        path: path.to_string(),
        start_line: range.0,
        end_line: range.1,
        kind,
        symbol,
        content,
        file_hash,
    });
}

fn chunk_code(path: &str, text: &str, file_hash: u64) -> Vec<Chunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start_line = 1usize;
    let mut current_symbol: Option<String> = None;
    let mut buf = String::new();
    let mut buf_lines = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let sym = detect_code_symbol(line.trim_start());
        let should_split = (sym.is_some() && buf_lines >= 6) || buf_lines >= MAX_CHUNK_LINES;

        if should_split && !buf.is_empty() {
            flush_chunk(
                &mut chunks,
                path,
                (start_line, lineno - 1),
                ChunkKind::Code,
                current_symbol.take(),
                &mut buf,
                file_hash,
            );
            start_line = lineno;
            buf_lines = 0;
        }
        if current_symbol.is_none() {
            current_symbol = sym;
        }
        buf.push_str(line);
        buf.push('\n');
        buf_lines += 1;
    }

    flush_chunk(
        &mut chunks,
        path,
        (start_line, lines.len()),
        ChunkKind::Code,
        current_symbol,
        &mut buf,
        file_hash,
    );
    chunks
}

fn chunk_markdown(path: &str, text: &str, file_hash: u64) -> Vec<Chunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start_line = 1usize;
    let mut current_heading: Option<String> = None;
    let mut buf = String::new();
    let mut buf_lines = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let lineno = idx + 1;
        let trimmed = line.trim_start();
        let is_heading = trimmed.starts_with("# ")
            || trimmed.starts_with("## ")
            || trimmed.starts_with("### ");
        if (is_heading && buf_lines > 0) || buf_lines >= MAX_CHUNK_LINES {
            flush_chunk(
                &mut chunks,
                path,
                (start_line, lineno - 1),
                ChunkKind::Markdown,
                current_heading.clone(),
                &mut buf,
                file_hash,
            );
            start_line = lineno;
            buf_lines = 0;
        }
        if is_heading {
            current_heading = Some(trimmed.to_string());
        }
        buf.push_str(line);
        buf.push('\n');
        buf_lines += 1;
    }

    flush_chunk(
        &mut chunks,
        path,
        (start_line, lines.len()),
        ChunkKind::Markdown,
        current_heading,
        &mut buf,
        file_hash,
    );
    chunks
}

fn chunk_windowed(path: &str, text: &str, kind: ChunkKind, file_hash: u64) -> Vec<Chunk> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let step = MAX_CHUNK_LINES.saturating_sub(TEXT_OVERLAP_LINES).max(1);
    let mut i = 0usize;
    while i < lines.len() {
        let end = (i + MAX_CHUNK_LINES).min(lines.len());
        let content = lines[i..end].join("\n");
        if !content.trim().is_empty() {
            chunks.push(Chunk {
                path: path.to_string(),
                start_line: i + 1,
                end_line: end,
                kind,
                symbol: None,
                content,
                file_hash,
            });
        }
        if end == lines.len() {
            break;
        }
        i += step;
    }
    chunks
}

/// Splits a file's text into source-grounded chunks according to its `ChunkKind`.
pub fn chunk_document(path: &str, text: &str, kind: ChunkKind, file_hash: u64) -> Vec<Chunk> {
    match kind {
        ChunkKind::Code => chunk_code(path, text, file_hash),
        ChunkKind::Markdown => chunk_markdown(path, text, file_hash),
        ChunkKind::Text | ChunkKind::JsonCsv | ChunkKind::Pdf => {
            chunk_windowed(path, text, kind, file_hash)
        }
    }
}

fn extract_bt_et(text: &str, out: &mut String) {
    let mut pos = 0usize;
    while let Some(bt_rel) = text[pos..].find("BT") {
        let bt_start = pos + bt_rel + 2;
        let Some(et_rel) = text[bt_start..].find("ET") else {
            break;
        };
        let block = &text[bt_start..bt_start + et_rel];
        extract_pdf_parens(block, out);
        out.push('\n');
        pos = bt_start + et_rel + 2;
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| from + rel)
}

fn decode_ascii85(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut group = [0u32; 5];
    let mut count = 0usize;
    let mut i = 0usize;

    while i < data.len() {
        let b = data[i];
        i += 1;
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'~' {
            if data.get(i) == Some(&b'>') {
                break;
            }
            return None;
        }
        if b == b'z' {
            if count != 0 {
                return None;
            }
            out.extend_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        if !(b'!'..=b'u').contains(&b) {
            return None;
        }
        group[count] = u32::from(b - b'!');
        count += 1;
        if count == 5 {
            let mut val = 0u64;
            for &g in &group {
                val = val * 85 + u64::from(g);
            }
            let v = u32::try_from(val).ok()?;
            out.extend_from_slice(&v.to_be_bytes());
            count = 0;
        }
    }
    if count > 1 {
        for g in group.iter_mut().skip(count) {
            *g = 84;
        }
        let mut val = 0u64;
        for &g in &group {
            val = val * 85 + u64::from(g);
        }
        let v = u32::try_from(val).ok()?;
        let bytes = v.to_be_bytes();
        out.extend_from_slice(&bytes[..count - 1]);
    }
    Some(out)
}

fn parse_hex_u32(s: &str) -> Option<u32> {
    u32::from_str_radix(s.trim(), 16).ok()
}

fn parse_tounicode_cmap(stream: &str, map: &mut HashMap<u32, char>) {
    let mut pos = 0usize;
    while let Some(start_rel) = stream[pos..].find("beginbfchar") {
        let start = pos + start_rel + "beginbfchar".len();
        let Some(end_rel) = stream[start..].find("endbfchar") else {
            break;
        };
        let block = &stream[start..start + end_rel];
        let mut tokens = Vec::new();
        let mut ti = 0usize;
        while let Some(open_rel) = block[ti..].find('<') {
            let open = ti + open_rel + 1;
            let Some(close_rel) = block[open..].find('>') else {
                break;
            };
            tokens.push(&block[open..open + close_rel]);
            ti = open + close_rel + 1;
        }
        for pair in tokens.as_chunks::<2>().0 {
            if let (Some(src), Some(dst)) = (parse_hex_u32(pair[0]), parse_hex_u32(pair[1])) {
                if let Some(ch) = char::from_u32(dst) {
                    map.insert(src, ch);
                }
            }
        }
        pos = start + end_rel + "endbfchar".len();
    }

    let mut rpos = 0usize;
    while let Some(start_rel) = stream[rpos..].find("beginbfrange") {
        let start = rpos + start_rel + "beginbfrange".len();
        let Some(end_rel) = stream[start..].find("endbfrange") else {
            break;
        };
        let block = &stream[start..start + end_rel];
        let mut tokens = Vec::new();
        let mut ti = 0usize;
        while let Some(open_rel) = block[ti..].find('<') {
            let open = ti + open_rel + 1;
            let Some(close_rel) = block[open..].find('>') else {
                break;
            };
            tokens.push(&block[open..open + close_rel]);
            ti = open + close_rel + 1;
        }
        for triple in tokens.as_chunks::<3>().0 {
            if let (Some(lo), Some(hi), Some(dst)) = (
                parse_hex_u32(triple[0]),
                parse_hex_u32(triple[1]),
                parse_hex_u32(triple[2]),
            ) {
                let span = hi.saturating_sub(lo).min(512);
                for offset in 0..=span {
                    if let Some(ch) = char::from_u32(dst.saturating_add(offset)) {
                        map.insert(lo.saturating_add(offset), ch);
                    }
                }
            }
        }
        rpos = start + end_rel + "endbfrange".len();
    }
}

fn extract_pdf_hex_strings(block: &str, cmap: &HashMap<u32, char>, out: &mut String) {
    let mut pos = 0usize;
    while let Some(open_rel) = block[pos..].find('<') {
        let open = pos + open_rel + 1;
        if block.as_bytes().get(open) == Some(&b'<') {
            pos = open + 1;
            continue;
        }
        let Some(close_rel) = block[open..].find('>') else {
            break;
        };
        let hex: String = block[open..open + close_rel]
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            pos = open + close_rel + 1;
            continue;
        }
        if hex.len() >= 2 && hex.len().is_multiple_of(2) {
            let step = if hex.len().is_multiple_of(4) && !cmap.is_empty() { 4 } else { 2 };
            let mut idx = 0usize;
            while idx + step <= hex.len() {
                if let Some(code) = parse_hex_u32(&hex[idx..idx + step]) {
                    if let Some(&mapped) = cmap.get(&code) {
                        out.push(mapped);
                    } else if step == 2 && (0x20..=0x7e).contains(&code) {
                        out.push(code as u8 as char);
                    }
                }
                idx += step;
            }
            out.push(' ');
        }
        pos = open + close_rel + 1;
    }
}
/// Extracts PDF literal text strings from `BT ... ET` blocks (`Tj`/`TJ` operators),
/// transparently inflating `/FlateDecode` zlib streams via our pure-Rust RFC 1950/1951 decoder.
///
/// Returns `(extracted_text, has_undecoded_flate_stream)`.
pub fn extract_pdf_text(bytes: &[u8]) -> (String, bool) {
    const MAX_STREAM_BYTES: usize = 8 * 1024 * 1024;
    let raw = String::from_utf8_lossy(bytes);
    let mut out = String::new();
    let mut saw_undecoded_flate = false;
    let mut cmap: HashMap<u32, char> = HashMap::new();
    let mut decoded_blocks: Vec<String> = Vec::new();

    let mut pos = 0usize;
    while let Some(stream_pos) = find_subslice(bytes, b"stream", pos) {
        let dict_start = stream_pos.saturating_sub(256);
        let dict_slice = &bytes[..stream_pos];
        let is_a85 = find_subslice(dict_slice, b"/ASCII85Decode", dict_start).is_some();
        let is_flate = find_subslice(dict_slice, b"/FlateDecode", dict_start).is_some();
        let mut data_start = stream_pos + 6;
        if bytes.get(data_start) == Some(&b'\r') {
            data_start += 1;
        }
        if bytes.get(data_start) == Some(&b'\n') {
            data_start += 1;
        }
        let Some(end_pos) = find_subslice(bytes, b"endstream", data_start) else {
            if is_flate {
                saw_undecoded_flate = true;
            }
            break;
        };
        let mut data_end = end_pos;
        if data_end > data_start && bytes.get(data_end - 1) == Some(&b'\n') {
            data_end -= 1;
        }
        if data_end > data_start && bytes.get(data_end - 1) == Some(&b'\r') {
            data_end -= 1;
        }
        let stream_data = &bytes[data_start..data_end];
        let stage1 = if is_a85 {
            decode_ascii85(stream_data)
        } else {
            Some(stream_data.to_vec())
        };
        let decoded = if is_flate {
            stage1.and_then(|d| crate::rag::inflate::inflate_zlib(&d, MAX_STREAM_BYTES))
        } else {
            stage1
        };
        if let Some(dec) = decoded {
            let text = String::from_utf8_lossy(&dec).into_owned();
            if text.contains("beginbfchar") || text.contains("beginbfrange") {
                parse_tounicode_cmap(&text, &mut cmap);
            }
            decoded_blocks.push(text);
        } else if is_flate || is_a85 {
            saw_undecoded_flate = true;
        }
        pos = end_pos + 9;
    }

    if raw.contains("beginbfchar") || raw.contains("beginbfrange") {
        parse_tounicode_cmap(&raw, &mut cmap);
    }
    extract_bt_et(&raw, &mut out);
    if !cmap.is_empty() {
        let mut bpos = 0usize;
        while let Some(bt_rel) = raw[bpos..].find("BT") {
            let bt_start = bpos + bt_rel + 2;
            let Some(et_rel) = raw[bt_start..].find("ET") else {
                break;
            };
            extract_pdf_hex_strings(&raw[bt_start..bt_start + et_rel], &cmap, &mut out);
            bpos = bt_start + et_rel + 2;
        }
    }
    for block in &decoded_blocks {
        extract_bt_et(block, &mut out);
        if !cmap.is_empty() {
            let mut bpos = 0usize;
            while let Some(bt_rel) = block[bpos..].find("BT") {
                let bt_start = bpos + bt_rel + 2;
                let Some(et_rel) = block[bt_start..].find("ET") else {
                    break;
                };
                extract_pdf_hex_strings(&block[bt_start..bt_start + et_rel], &cmap, &mut out);
                bpos = bt_start + et_rel + 2;
            }
        }
    }

    (out.trim().to_string(), saw_undecoded_flate)
}

fn extract_pdf_parens(block: &str, out: &mut String) {
    let bytes = block.as_bytes();
    let mut i = 0usize;
    let mut in_paren = false;
    let mut depth = 0usize;
    let mut emitted_any = false;

    while i < bytes.len() {
        let b = bytes[i];
        if !in_paren {
            if b == b'(' {
                in_paren = true;
                depth = 1;
            }
            i += 1;
            continue;
        }
        if b == b'\\' {
            if let Some(&esc) = bytes.get(i + 1) {
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'(' | b')' | b'\\' => out.push(esc as char),
                    _ => {}
                }
                i += 2;
                continue;
            }
        }
        if b == b'(' {
            depth += 1;
            out.push('(');
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                in_paren = false;
                emitted_any = true;
                out.push(' ');
            } else {
                out.push(')');
            }
        } else if b.is_ascii_graphic() || b == b' ' {
            out.push(b as char);
        }
        i += 1;
    }
    if emitted_any && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn display_path(root: &Path, file: &Path) -> String {
    if root.is_dir() {
        if let Ok(rel) = file.strip_prefix(root) {
            return rel.to_string_lossy().replace('\\', "/");
        }
    }
    file.to_string_lossy().replace('\\', "/")
}

/// Incrementally ingests a file or directory using FNV-1a content hashes to skip unchanged files.
pub fn ingest_path<S: std::hash::BuildHasher>(root: &Path, previous_hashes: &HashMap<String, u64, S>) -> IngestReport {
    let files = collect_supported_files(root);
    let mut report = IngestReport {
        file_hashes: previous_hashes.iter().map(|(k, &v)| (k.clone(), v)).collect(),
        ..IngestReport::default()
    };

    for file in files {
        let Some(kind) = classify_extension(&file) else {
            continue;
        };
        let Ok(meta) = fs::metadata(&file) else {
            report.skipped_errors += 1;
            continue;
        };
        if meta.len() > MAX_FILE_BYTES {
            report.skipped_errors += 1;
            continue;
        }
        let Ok(bytes) = fs::read(&file) else {
            report.skipped_errors += 1;
            continue;
        };

        let rel = display_path(root, &file);
        let hash = fnv1a_64(&bytes);
        if previous_hashes.get(&rel).copied() == Some(hash) {
            report.skipped_unchanged += 1;
            continue;
        }

        let text = if kind == ChunkKind::Pdf {
            let (extracted, saw_flate) = extract_pdf_text(&bytes);
            if extracted.is_empty() && saw_flate {
                report.pdf_compressed_skipped += 1;
                report.file_hashes.insert(rel, hash);
                continue;
            }
            extracted
        } else {
            // Skip obvious binary files containing NUL bytes
            if bytes.contains(&0) {
                report.skipped_errors += 1;
                continue;
            }
            String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned())
        };

        let file_chunks = chunk_document(&rel, &text, kind, hash);
        report.chunks.extend(file_chunks);
        report.file_hashes.insert(rel, hash);
        report.indexed_files += 1;
    }

    report
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn xml_to_plain_text(xml: &str) -> String {
    let mut out = String::with_capacity(xml.len() / 2);
    let mut in_tag = false;
    let mut tag_buf = String::new();
    let mut chars = xml.chars();

    while let Some(ch) = chars.next() {
        if in_tag {
            if ch == '>' {
                in_tag = false;
                let t = tag_buf.trim();
                if t == "/w:p" || t == "/w:tr" || t.starts_with("w:br") {
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                } else if t.starts_with("w:tab") {
                    out.push('\t');
                }
                tag_buf.clear();
            } else {
                tag_buf.push(ch);
            }
            continue;
        }
        if ch == '<' {
            in_tag = true;
            tag_buf.clear();
        } else if ch == '&' {
            let mut ent = String::new();
            for next in chars.by_ref() {
                if next == ';' {
                    break;
                }
                if ent.len() > 8 {
                    break;
                }
                ent.push(next);
            }
            match ent.as_str() {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ => {
                    out.push('&');
                    out.push_str(&ent);
                    out.push(';');
                }
            }
        } else {
            out.push(ch);
        }
    }
    out.trim().to_string()
}

/// Extracts plain text from a `.docx` file (ZIP containing `word/document.xml`)
/// using pure-Rust Central Directory parsing and our zero-dependency DEFLATE inflater.
pub fn extract_docx_text(bytes: &[u8]) -> Option<String> {
    const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
    const LFH_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];
    const MAX_XML_BYTES: usize = 8 * 1024 * 1024;

    if bytes.len() < 22 {
        return None;
    }
    let search_start = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    for off in (search_start..=bytes.len() - 22).rev() {
        if bytes.get(off..off + 4) == Some(&EOCD_SIG) {
            eocd_off = Some(off);
            break;
        }
    }
    let eocd = eocd_off?;
    let entry_count = usize::from(read_u16_le(bytes, eocd + 10)?);
    let cd_offset = read_u32_le(bytes, eocd + 16)? as usize;

    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if bytes.get(pos..pos + 4) != Some(&CD_SIG) {
            return None;
        }
        let method = read_u16_le(bytes, pos + 10)?;
        let comp_size = read_u32_le(bytes, pos + 20)? as usize;
        let name_len = usize::from(read_u16_le(bytes, pos + 28)?);
        let extra_len = usize::from(read_u16_le(bytes, pos + 30)?);
        let comment_len = usize::from(read_u16_le(bytes, pos + 32)?);
        let lfh_off = read_u32_le(bytes, pos + 42)? as usize;
        let name_bytes = bytes.get(pos + 46..pos + 46 + name_len)?;
        let name = String::from_utf8_lossy(name_bytes);
        pos = pos + 46 + name_len + extra_len + comment_len;

        if !name.eq_ignore_ascii_case("word/document.xml") {
            continue;
        }
        if bytes.get(lfh_off..lfh_off + 4) != Some(&LFH_SIG) {
            return None;
        }
        let lfh_name_len = usize::from(read_u16_le(bytes, lfh_off + 26)?);
        let lfh_extra_len = usize::from(read_u16_le(bytes, lfh_off + 28)?);
        let data_start = lfh_off + 30 + lfh_name_len + lfh_extra_len;
        let comp_data = bytes.get(data_start..data_start.checked_add(comp_size)?)?;
        let xml_bytes = match method {
            0 => comp_data.to_vec(),
            8 => crate::rag::inflate::inflate_deflate(comp_data, MAX_XML_BYTES)?,
            _ => return None,
        };
        let xml = String::from_utf8_lossy(&xml_bytes);
        return Some(xml_to_plain_text(&xml));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_rust_code_on_symbol_boundaries_with_exact_lines() {
        let src = "\
pub fn alpha() -> i32 {
    let a = 1;
    let b = 2;
    let c = 3;
    let d = 4;
    a + b + c + d
}

pub struct Beta {
    pub x: i32,
}
";
        let chunks = chunk_document("src/lib.rs", src, ChunkKind::Code, 42);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 8);
        assert_eq!(chunks[0].symbol.as_deref(), Some("pub fn alpha"));
        assert_eq!(chunks[1].start_line, 9);
        assert_eq!(chunks[1].symbol.as_deref(), Some("pub struct Beta"));
        assert_eq!(chunks[1].citation(), "src/lib.rs:9-11");
    }

    #[test]
    fn chunks_markdown_by_heading() {
        let md = "# Intro\nHello\n## Details\nLine A\nLine B\n";
        let chunks = chunk_document("README.md", md, ChunkKind::Markdown, 7);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].symbol.as_deref(), Some("# Intro"));
        assert_eq!(chunks[1].symbol.as_deref(), Some("## Details"));
    }

    #[test]
    fn hex_string_ignores_non_hex_multibyte_without_panic() {
        let mut out = String::new();
        let cmap = HashMap::new();
        extract_pdf_hex_strings("<\u{FFFD}abc\u{FFFD}> <4869>", &cmap, &mut out);
        assert!(out.contains("Hi"));
    }

    #[test]
    fn extracts_uncompressed_pdf_text_and_flags_flate() {
        let pdf = b"%PDF-1.4\n1 0 obj\n<< /Length 44 >>\nstream\nBT (Hello Axion) Tj (RAG v1) Tj ET\nendstream\nendobj\n";
        let (text, saw_flate) = extract_pdf_text(pdf);
        assert!(!saw_flate);
        assert!(text.contains("Hello Axion"));
        assert!(text.contains("RAG v1"));

        let compressed = b"%PDF-1.4\n<< /Filter /FlateDecode >>\nstream\n\x78\x9c\nendstream\n";
        let (ctext, cflate) = extract_pdf_text(compressed);
        assert_eq!(ctext, "");
        assert!(cflate);
    }

    #[test]
    fn incremental_ingest_skips_unchanged_file_via_fnv1a() {
        let dir = std::env::temp_dir().join(format!("axion_rag_ingest_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        if fs::create_dir_all(&dir).is_err() {
            return;
        }
        let file = dir.join("sample.rs");
        let _ = fs::write(&file, "pub fn one() -> usize { 1 }\n");

        let first = ingest_path(&dir, &HashMap::new());
        assert_eq!(first.indexed_files, 1);
        assert_eq!(first.skipped_unchanged, 0);
        assert_ne!(first.chunks, Vec::<Chunk>::new());

        let second = ingest_path(&dir, &first.file_hashes);
        assert_eq!(second.indexed_files, 0);
        assert_eq!(second.skipped_unchanged, 1);
        assert_eq!(second.chunks, Vec::<Chunk>::new());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extracts_docx_word_document_xml() {
        let docx: &[u8] = &[0x50, 0x4b, 0x03, 0x04, 0x14, 0x00, 0x00, 0x00, 0x08, 0x00, 0xd4, 0x9a, 0x9e, 0x5d, 0x1f, 0xb2, 0xc6, 0xd6, 0x59, 0x00, 0x00, 0x00, 0x93, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x77, 0x6f, 0x72, 0x64, 0x2f, 0x64, 0x6f, 0x63, 0x75, 0x6d, 0x65, 0x6e, 0x74, 0x2e, 0x78, 0x6d, 0x6c, 0xb3, 0x29, 0xb7, 0x4a, 0xc9, 0x4f, 0x2e, 0xcd, 0x4d, 0xcd, 0x2b, 0xb1, 0xb3, 0x29, 0xb7, 0x4a, 0xca, 0x4f, 0xa9, 0x04, 0xd1, 0x05, 0x20, 0xa2, 0x08, 0x44, 0x94, 0xd8, 0x79, 0xa4, 0xe6, 0xe4, 0xe4, 0x2b, 0xa8, 0x25, 0xe6, 0x16, 0x58, 0x2b, 0x94, 0xa7, 0xe6, 0x24, 0xe7, 0xe7, 0xa6, 0x2a, 0x94, 0xe4, 0x2b, 0x38, 0x56, 0x64, 0xe6, 0xe7, 0xd9, 0xe8, 0x83, 0x54, 0x80, 0xc8, 0x22, 0x30, 0x59, 0x80, 0xae, 0x39, 0x38, 0x35, 0x39, 0x3f, 0x2f, 0x45, 0x21, 0x27, 0x33, 0x2f, 0x15, 0x8b, 0x5a, 0x7d, 0x98, 0x8d, 0xfa, 0x48, 0xce, 0x00, 0x00, 0x50, 0x4b, 0x01, 0x02, 0x14, 0x03, 0x14, 0x00, 0x00, 0x00, 0x08, 0x00, 0xd4, 0x9a, 0x9e, 0x5d, 0x1f, 0xb2, 0xc6, 0xd6, 0x59, 0x00, 0x00, 0x00, 0x93, 0x00, 0x00, 0x00, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00, 0x77, 0x6f, 0x72, 0x64, 0x2f, 0x64, 0x6f, 0x63, 0x75, 0x6d, 0x65, 0x6e, 0x74, 0x2e, 0x78, 0x6d, 0x6c, 0x50, 0x4b, 0x05, 0x06, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x88, 0x00, 0x00, 0x00, 0x00, 0x00];
        let text = extract_docx_text(docx);
        assert_eq!(
            text.as_deref(),
            Some("Hello & welcome to Axion\nSecond line")
        );
    }

    #[test]
    fn decodes_ascii85_and_tounicode_cmap_pdf_text() {
        let a85 = decode_ascii85(b"87cURDZ~>");
        assert_eq!(a85.as_deref(), Some(b"Hello".as_slice()));

        let pdf = b"%PDF-1.4\n\
            beginbfchar\n<0041> <0041>\n<0042> <0042>\nendbfchar\n\
            beginbfrange\n<0043> <0045> <0043>\nendbfrange\n\
            BT <00410042004300440045> Tj ET\n";
        let (text, undecoded) = extract_pdf_text(pdf);
        assert!(!undecoded);
        assert!(text.contains("ABCDE"), "got: {text}");
    }
}