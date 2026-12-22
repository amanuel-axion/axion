use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

pub struct Utf8StreamWriter<W: Write> {
    inner: W,
    buf: Vec<u8>,
}

impl<W: Write> Utf8StreamWriter<W> {
    pub fn new(inner: W) -> Self {
        Self {
            inner,
            buf: Vec::with_capacity(16),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.buf.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    if !valid.is_empty() {
                        self.inner.write_all(valid.as_bytes())?;
                        self.inner.flush()?;
                        self.buf.clear();
                    }
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        self.inner.write_all(&self.buf[..valid_up_to])?;
                        self.inner.flush()?;
                        self.buf.drain(..valid_up_to);
                    }
                    if let Some(bad_len) = err.error_len() {
                        self.inner.write_all("\u{FFFD}".as_bytes())?;
                        self.inner.flush()?;
                        self.buf.drain(..bad_len);
                    } else {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let lossy = String::from_utf8_lossy(&self.buf);
            self.inner.write_all(lossy.as_bytes())?;
            self.buf.clear();
        }
        self.inner.write_all(b"\n")?;
        self.inner.flush()
    }
}

pub struct GenerationStats {
    pub tokens: usize,
    pub gen_elapsed: Duration,
    pub total_elapsed: Option<Duration>,
}

impl GenerationStats {
    pub fn tok_per_sec(&self) -> f64 {
        let secs = self.gen_elapsed.as_secs_f64();
        if secs > 0.0 {
            self.tokens as f64 / secs
        } else {
            0.0
        }
    }
}

impl fmt::Display for GenerationStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(total) = self.total_elapsed {
            write!(
                f,
                "[generated {} tokens in {:.2}s ({:.2} tok/s) | total {:.2}s]",
                self.tokens,
                self.gen_elapsed.as_secs_f64(),
                self.tok_per_sec(),
                total.as_secs_f64()
            )
        } else {
            write!(f, "[{} tok, {:.2} tok/s]", self.tokens, self.tok_per_sec())
        }
    }
}

pub fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "unknown".to_string(), |n| n.to_string())
}
