//! Test-time reasoning scaffolding and streaming `<think>` block parser.

/// Reasoning strategy applied to a user prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningMode {
    /// Answer directly with no scratchpad block.
    #[default]
    Direct,
    /// Single-pass reasoning inside `<think>...</think>` followed by the final answer.
    Think,
    /// Two-pass draft + self-verification pass that checks and fixes errors before returning.
    Verify,
}

impl ReasoningMode {
    /// Short CLI/log label for this reasoning mode.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Think => "think",
            Self::Verify => "verify",
        }
    }
}

/// Augment a base system prompt with structured `<think>` instructions when enabled.
#[must_use]
pub fn system_prompt_for(base_system: &str, mode: ReasoningMode) -> String {
    match mode {
        ReasoningMode::Direct => base_system.to_string(),
        ReasoningMode::Think => format!(
            "{base_system}\n\nBefore answering, carefully analyze the problem inside <think>...</think> tags. \
             Keep the reasoning step-by-step and concise, then write only the clear final answer after </think>."
        ),
        ReasoningMode::Verify => format!(
            "{base_system}\n\nSolve the problem step by step inside <think>...</think> tags. \
             Explicitly check your arithmetic, edge cases, or logic before closing </think>, \
             then give only the verified final answer."
        ),
    }
}

/// Build the second-pass self-verification prompt from the original question and pass-1 draft.
#[must_use]
pub fn build_verify_prompt(question: &str, draft: &str) -> String {
    format!(
        "Original question:\n{question}\n\nDraft answer:\n{draft}\n\n\
         Carefully verify the draft above inside <think>...</think> tags. Check every step, \
         calculation, edge case, and constraint. After </think>, output only the corrected \
         final answer (or the exact draft answer if it is already correct)."
    )
}

/// Split a complete response into `(optional_thinking, final_answer)`.
#[must_use]
pub fn split_think_response(raw: &str) -> (Option<&str>, &str) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";

    let trimmed = raw.trim_start();
    let Some(after_open) = trimmed.strip_prefix(OPEN) else {
        return (None, raw);
    };
    after_open.find(CLOSE).map_or_else(
        || (Some(after_open.trim()), ""),
        |idx| {
            let thinking = after_open[..idx].trim();
            let answer = after_open[idx + CLOSE.len()..].trim_start();
            (Some(thinking), answer)
        },
    )
}

/// Incremental output emitted by [`ThinkStreamParser`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ThinkChunk {
    /// Text belonging inside `<think>...</think>`.
    pub thinking: String,
    /// Text belonging to the visible final answer.
    pub answer: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Start,
    InThink,
    AfterClose,
    InAnswer,
}

/// Streaming parser separating `<think>...</think>` reasoning from the final answer.
///
/// Holds back ambiguous tag prefixes across token boundaries so partial markers
/// like `<thi` or `</th` never leak to stdout or SSE clients.
#[derive(Debug)]
pub struct ThinkStreamParser {
    state: ParserState,
    buf: String,
}

impl Default for ThinkStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkStreamParser {
    /// Create a fresh streaming `<think>` parser.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: ParserState::Start,
            buf: String::new(),
        }
    }

    /// Feed a newly decoded text fragment and return finalized thinking/answer chunks.
    pub fn push(&mut self, piece: &str) -> ThinkChunk {
        self.buf.push_str(piece);
        let mut out = ThinkChunk::default();
        self.drain(&mut out, false);
        out
    }

    /// Flush any remaining buffered text at end-of-generation.
    pub fn finish(&mut self) -> ThinkChunk {
        let mut out = ThinkChunk::default();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut ThinkChunk, eof: bool) {
        const OPEN: &str = "<think>";
        const CLOSE: &str = "</think>";

        loop {
            match self.state {
                ParserState::Start => {
                    let leading = self.buf.len() - self.buf.trim_start().len();
                    if leading == self.buf.len() {
                        if eof {
                            out.answer.push_str(&self.buf);
                            self.buf.clear();
                        }
                        return;
                    }
                    let rest = &self.buf[leading..];
                    if rest.starts_with(OPEN) {
                        self.buf.drain(..leading + OPEN.len());
                        self.state = ParserState::InThink;
                        continue;
                    }
                    if !eof && OPEN.starts_with(rest) {
                        return;
                    }
                    out.answer.push_str(&self.buf);
                    self.buf.clear();
                    self.state = ParserState::InAnswer;
                    return;
                }
                ParserState::InThink => {
                    if let Some(pos) = self.buf.find(CLOSE) {
                        out.thinking.push_str(&self.buf[..pos]);
                        self.buf.drain(..pos + CLOSE.len());
                        self.state = ParserState::AfterClose;
                        continue;
                    }
                    if eof {
                        out.thinking.push_str(&self.buf);
                        self.buf.clear();
                        return;
                    }
                    let hold = trailing_prefix_len(&self.buf, CLOSE);
                    let emit = self.buf.len() - hold;
                    if emit > 0 {
                        out.thinking.push_str(&self.buf[..emit]);
                        self.buf.drain(..emit);
                    }
                    return;
                }
                ParserState::AfterClose => {
                    let trim_nl = self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
                    self.buf.drain(..trim_nl);
                    if self.buf.is_empty() {
                        return;
                    }
                    self.state = ParserState::InAnswer;
                }
                ParserState::InAnswer => {
                    out.answer.push_str(&self.buf);
                    self.buf.clear();
                    return;
                }
            }
        }
    }
}

fn trailing_prefix_len(text: &str, tag: &str) -> usize {
    let max_check = text.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        if let Some(suffix) = text.get(text.len() - len..) {
            if tag.starts_with(suffix) {
                return len;
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_complete_and_unclosed_think_blocks() {
        let (t, a) = split_think_response("<think>2+2=4</think>\n4");
        assert_eq!(t, Some("2+2=4"));
        assert_eq!(a, "4");

        let (t2, a2) = split_think_response("Direct answer");
        assert_eq!(t2, None);
        assert_eq!(a2, "Direct answer");

        let (t3, a3) = split_think_response("<think>still working");
        assert_eq!(t3, Some("still working"));
        assert_eq!(a3, "");
    }

    #[test]
    fn streaming_parser_handles_split_tags() {
        let full = "<think>step 1\nstep 2</think>\nFinal answer!";
        let mut p = ThinkStreamParser::new();
        let mut thinking = String::new();
        let mut answer = String::new();
        for ch in full.chars() {
            let mut s = [0u8; 4];
            let chunk = p.push(ch.encode_utf8(&mut s));
            thinking.push_str(&chunk.thinking);
            answer.push_str(&chunk.answer);
        }
        let tail = p.finish();
        thinking.push_str(&tail.thinking);
        answer.push_str(&tail.answer);
        assert_eq!(thinking, "step 1\nstep 2");
        assert_eq!(answer, "Final answer!");
    }

    #[test]
    fn streaming_parser_passes_plain_text_through() {
        let mut p = ThinkStreamParser::new();
        let mut answer = String::new();
        let c1 = p.push("Hello ");
        let c2 = p.push("world!");
        let c3 = p.finish();
        assert!(c1.thinking.is_empty() && c2.thinking.is_empty() && c3.thinking.is_empty());
        answer.push_str(&c1.answer);
        answer.push_str(&c2.answer);
        answer.push_str(&c3.answer);
        assert_eq!(answer, "Hello world!");
    }
}
