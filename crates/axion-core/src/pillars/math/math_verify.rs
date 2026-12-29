//! Pillar 1A: Pure-Rust deterministic math parser, number theory, and equation verifier.
//!
//! Zero external crates, zero panics (`unwrap`/`expect`-free). Designed to verify
//! LLM `<think>` math claims and feed exact pass/fail verdicts back into `--verify`.

use std::fmt;

/// Error returned when parsing, evaluating, or verifying a mathematical expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathError {
    /// Unexpected character or malformed token in input.
    Lex(String),
    /// Invalid syntax or mismatched parentheses/arguments.
    Parse(String),
    /// Unknown variable or function identifier.
    UnknownSymbol(String),
    /// Division or modulus by zero.
    DivisionByZero,
    /// Domain error (e.g. `sqrt(-1)`, `ln(0)`, negative factorial).
    Domain(String),
    /// Integer overflow during exact computation.
    Overflow(String),
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lex(msg) => write!(f, "lex error: {msg}"),
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::UnknownSymbol(sym) => write!(f, "unknown symbol: {sym}"),
            Self::DivisionByZero => write!(f, "division by zero"),
            Self::Domain(msg) => write!(f, "domain error: {msg}"),
            Self::Overflow(msg) => write!(f, "integer overflow: {msg}"),
        }
    }
}

impl std::error::Error for MathError {}

/// Result of substituting a candidate value into an equation `lhs = rhs`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquationCheck {
    pub lhs: f64,
    pub rhs: f64,
    pub diff: f64,
    pub holds: bool,
}

/// Exact greatest common divisor (Euclidean algorithm).
#[must_use]
pub const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Exact least common multiple, returning `None` on `u64` overflow.
#[must_use]
pub const fn lcm(a: u64, b: u64) -> Option<u64> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd(a, b);
    (a / g).checked_mul(b)
}

/// Exact deterministic primality test using 6k ± 1 trial division.
#[must_use]
pub const fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut i = 5u64;
    while let Some(sq) = i.checked_mul(i) {
        if sq > n {
            break;
        }
        if n.is_multiple_of(i) || n.is_multiple_of(i + 2) {
            return false;
        }
        i += 6;
    }
    true
}

/// Exact modular exponentiation: computes `base^exp mod modulus` without overflow.
///
/// # Errors
/// Returns [`MathError::DivisionByZero`] when `modulus == 0`.
pub const fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> Result<u64, MathError> {
    if modulus == 0 {
        return Err(MathError::DivisionByZero);
    }
    if modulus == 1 {
        return Ok(0);
    }
    let m = modulus as u128;
    let mut result = 1u128;
    base %= modulus;
    let mut b = base as u128;
    while exp > 0 {
        if exp % 2 == 1 {
            result = (result * b) % m;
        }
        exp /= 2;
        b = (b * b) % m;
    }
    #[allow(clippy::cast_possible_truncation)]
    Ok(result as u64)
}

/// Exact factorial up to `34!` using `u128`.
///
/// # Errors
/// Returns [`MathError::Overflow`] if `n!` exceeds `u128::MAX`.
pub const fn factorial_u128(n: u32) -> Result<u128, MathError> {
    let mut acc = 1u128;
    let mut i = 2u32;
    while i <= n {
        if let Some(next) = acc.checked_mul(i as u128) {
            acc = next;
        } else {
            return Err(MathError::Overflow(String::new()));
        }
        i += 1;
    }
    Ok(acc)
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    LParen,
    RParen,
    Comma,
}

impl Token {
    const fn ends_value(&self) -> bool {
        matches!(self, Self::Number(_) | Self::Ident(_) | Self::RParen)
    }

    const fn starts_implicit_mul(&self) -> bool {
        matches!(self, Self::Number(_) | Self::Ident(_) | Self::LParen)
    }
}

fn tokenize(input: &str) -> Result<Vec<Token>, MathError> {
    let mut tokens: Vec<Token> = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        if b.is_ascii_digit() || b == b'.' {
            let start = i;
            let mut seen_dot = b == b'.';
            i += 1;
            while let Some(&c) = bytes.get(i) {
                if c.is_ascii_digit() {
                    i += 1;
                } else if c == b'.' && !seen_dot {
                    seen_dot = true;
                    i += 1;
                } else if (c == b'e' || c == b'E') && i > start {
                    // Scientific notation only when followed by digits or +/- digits.
                    let mut j = i + 1;
                    if matches!(bytes.get(j), Some(b'+' | b'-')) {
                        j += 1;
                    }
                    if matches!(bytes.get(j), Some(d) if d.is_ascii_digit()) {
                        i = j + 1;
                        while matches!(bytes.get(i), Some(d) if d.is_ascii_digit()) {
                            i += 1;
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            let slice = input
                .get(start..i)
                .ok_or_else(|| MathError::Lex("invalid numeric slice".to_string()))?;
            let val = slice
                .parse::<f64>()
                .map_err(|_| MathError::Lex(format!("invalid number '{slice}'")))?;
            push_with_implicit_mul(&mut tokens, Token::Number(val));
            continue;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while matches!(bytes.get(i), Some(c) if c.is_ascii_alphanumeric() || *c == b'_') {
                i += 1;
            }
            let ident = input
                .get(start..i)
                .ok_or_else(|| MathError::Lex("invalid identifier slice".to_string()))?;
            push_with_implicit_mul(&mut tokens, Token::Ident(ident.to_ascii_lowercase()));
            continue;
        }

        let tok = match b {
            b'+' => Token::Plus,
            b'-' => Token::Minus,
            b'*' => Token::Star,
            b'/' => Token::Slash,
            b'%' => Token::Percent,
            b'^' => Token::Caret,
            b'(' => Token::LParen,
            b')' => Token::RParen,
            b',' => Token::Comma,
            _ => {
                let ch = char::from(b);
                return Err(MathError::Lex(format!("unexpected character '{ch}'")));
            }
        };
        i += 1;
        push_with_implicit_mul(&mut tokens, tok);
    }

    Ok(tokens)
}

fn push_with_implicit_mul(tokens: &mut Vec<Token>, next: Token) {
    if let Some(prev) = tokens.last() {
        let is_func_call = matches!(prev, Token::Ident(name) if is_known_function(name))
            && matches!(next, Token::LParen);
        // Handle `2x`, `3(x+1)`, `)x`, `)(`, `2pi`, but keep `sin(x)` as a call.
        let prev_is_ident_before_ident = matches!(prev, Token::Ident(_))
            && matches!(next, Token::Ident(_));
        if prev.ends_value()
            && next.starts_implicit_mul()
            && !is_func_call
            && !prev_is_ident_before_ident
        {
            tokens.push(Token::Star);
        }
    }
    tokens.push(next);
}

fn is_known_function(name: &str) -> bool {
    matches!(
        name,
        "sqrt"
            | "abs"
            | "sin"
            | "cos"
            | "tan"
            | "ln"
            | "log2"
            | "log10"
            | "exp"
            | "floor"
            | "ceil"
            | "round"
            | "fact"
            | "gcd"
            | "lcm"
            | "mod"
            | "pow"
    )
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    vars: &'a [(&'a str, f64)],
}

impl<'a> Parser<'a> {
    const fn new(tokens: &'a [Token], vars: &'a [(&'a str, f64)]) -> Self {
        Self {
            tokens,
            pos: 0,
            vars,
        }
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn parse_expr(&mut self) -> Result<f64, MathError> {
        let mut left = self.parse_term()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.bump();
                    left += self.parse_term()?;
                }
                Token::Minus => {
                    self.bump();
                    left -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<f64, MathError> {
        let mut left = self.parse_unary()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.bump();
                    left *= self.parse_unary()?;
                }
                Token::Slash => {
                    self.bump();
                    let right = self.parse_unary()?;
                    if right == 0.0 {
                        return Err(MathError::DivisionByZero);
                    }
                    left /= right;
                }
                Token::Percent => {
                    self.bump();
                    let right = self.parse_unary()?;
                    if right == 0.0 {
                        return Err(MathError::DivisionByZero);
                    }
                    left %= right;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<f64, MathError> {
        match self.peek() {
            Some(Token::Plus) => {
                self.bump();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.bump();
                // Standard math precedence: `-2^2 == -(2^2) == -4`.
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<f64, MathError> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.bump();
            // Right-associative: `2^3^2 == 2^(3^2) == 512`.
            let exp = self.parse_unary()?;
            let out = base.powf(exp);
            if !out.is_finite() {
                return Err(MathError::Domain(format!("non-finite result for {base}^{exp}")));
            }
            return Ok(out);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<f64, MathError> {
        let tok = self
            .bump()
            .ok_or_else(|| MathError::Parse("unexpected end of expression".to_string()))?;

        match tok {
            Token::Number(n) => Ok(*n),
            Token::LParen => {
                let val = self.parse_expr()?;
                if !matches!(self.bump(), Some(Token::RParen)) {
                    return Err(MathError::Parse("missing closing parenthesis".to_string()));
                }
                Ok(val)
            }
            Token::Ident(name) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.parse_call(name)
                } else {
                    self.resolve_var(name)
                }
            }
            _ => Err(MathError::Parse(format!("unexpected token: {tok:?}"))),
        }
    }

    fn parse_call(&mut self, name: &str) -> Result<f64, MathError> {
        self.bump(); // consume '('
        let mut args: Vec<f64> = Vec::new();
        if !matches!(self.peek(), Some(Token::RParen)) {
            loop {
                args.push(self.parse_expr()?);
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        if !matches!(self.bump(), Some(Token::RParen)) {
            return Err(MathError::Parse(format!(
                "missing ')' in call to '{name}'"
            )));
        }
        eval_function(name, &args)
    }

    fn resolve_var(&self, name: &str) -> Result<f64, MathError> {
        for &(k, v) in self.vars {
            if k.eq_ignore_ascii_case(name) {
                return Ok(v);
            }
        }
        match name {
            "pi" => Ok(std::f64::consts::PI),
            "e" => Ok(std::f64::consts::E),
            _ => Err(MathError::UnknownSymbol(name.to_string())),
        }
    }
}

fn require_arity(name: &str, args: &[f64], expected: usize) -> Result<(), MathError> {
    if args.len() == expected {
        Ok(())
    } else {
        Err(MathError::Parse(format!(
            "'{name}' expects {expected} argument(s), got {}",
            args.len()
        )))
    }
}

fn as_nonneg_u64(name: &str, val: f64) -> Result<u64, MathError> {
    if !val.is_finite() || val < 0.0 || (val.round() - val).abs() > 1e-9 {
        return Err(MathError::Domain(format!(
            "'{name}' requires a non-negative integer, got {val}"
        )));
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(val.round() as u64)
}

fn eval_function(name: &str, args: &[f64]) -> Result<f64, MathError> {
    match name {
        "sqrt" => {
            require_arity(name, args, 1)?;
            let x = args.first().copied().unwrap_or(0.0);
            if x < 0.0 {
                return Err(MathError::Domain(format!("sqrt of negative value {x}")));
            }
            Ok(x.sqrt())
        }
        "abs" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).abs())
        }
        "sin" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).sin())
        }
        "cos" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).cos())
        }
        "tan" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).tan())
        }
        "ln" => {
            require_arity(name, args, 1)?;
            let x = args.first().copied().unwrap_or(0.0);
            if x <= 0.0 {
                return Err(MathError::Domain(format!("ln of non-positive value {x}")));
            }
            Ok(x.ln())
        }
        "log2" => {
            require_arity(name, args, 1)?;
            let x = args.first().copied().unwrap_or(0.0);
            if x <= 0.0 {
                return Err(MathError::Domain(format!("log2 of non-positive value {x}")));
            }
            Ok(x.log2())
        }
        "log10" => {
            require_arity(name, args, 1)?;
            let x = args.first().copied().unwrap_or(0.0);
            if x <= 0.0 {
                return Err(MathError::Domain(format!("log10 of non-positive value {x}")));
            }
            Ok(x.log10())
        }
        "exp" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).exp())
        }
        "floor" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).floor())
        }
        "ceil" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).ceil())
        }
        "round" => {
            require_arity(name, args, 1)?;
            Ok(args.first().copied().unwrap_or(0.0).round())
        }
        "fact" => {
            require_arity(name, args, 1)?;
            let n_u64 = as_nonneg_u64(name, args.first().copied().unwrap_or(0.0))?;
            let n = u32::try_from(n_u64)
                .map_err(|_| MathError::Overflow(format!("{n_u64}! overflows u128")))?;
            let res = factorial_u128(n)
                .map_err(|_| MathError::Overflow(format!("{n}! overflows u128")))?;
            #[allow(clippy::cast_precision_loss)]
            Ok(res as f64)
        }
        "gcd" => {
            require_arity(name, args, 2)?;
            let a = as_nonneg_u64(name, args.first().copied().unwrap_or(0.0))?;
            let b = as_nonneg_u64(name, args.get(1).copied().unwrap_or(0.0))?;
            #[allow(clippy::cast_precision_loss)]
            Ok(gcd(a, b) as f64)
        }
        "lcm" => {
            require_arity(name, args, 2)?;
            let a = as_nonneg_u64(name, args.first().copied().unwrap_or(0.0))?;
            let b = as_nonneg_u64(name, args.get(1).copied().unwrap_or(0.0))?;
            let res = lcm(a, b)
                .ok_or_else(|| MathError::Overflow(format!("lcm({a}, {b}) overflows u64")))?;
            #[allow(clippy::cast_precision_loss)]
            Ok(res as f64)
        }
        "mod" => {
            require_arity(name, args, 2)?;
            let a = args.first().copied().unwrap_or(0.0);
            let b = args.get(1).copied().unwrap_or(0.0);
            if b == 0.0 {
                return Err(MathError::DivisionByZero);
            }
            Ok(a.rem_euclid(b))
        }
        "pow" => {
            require_arity(name, args, 2)?;
            let a = args.first().copied().unwrap_or(0.0);
            let b = args.get(1).copied().unwrap_or(0.0);
            let out = a.powf(b);
            if !out.is_finite() {
                return Err(MathError::Domain(format!("non-finite result for pow({a}, {b})")));
            }
            Ok(out)
        }
        _ => Err(MathError::UnknownSymbol(name.to_string())),
    }
}

/// Evaluate a constant mathematical expression.
///
/// # Errors
/// Returns [`MathError`] on lex, parse, domain, or division-by-zero errors.
pub fn eval_expr(expr: &str) -> Result<f64, MathError> {
    eval_expr_with_vars(expr, &[])
}

/// Evaluate a mathematical expression with named variables.
///
/// # Errors
/// Returns [`MathError`] on lex, parse, unknown-symbol, domain, or division-by-zero errors.
pub fn eval_expr_with_vars(expr: &str, vars: &[(&str, f64)]) -> Result<f64, MathError> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() {
        return Err(MathError::Parse("empty expression".to_string()));
    }
    let mut parser = Parser::new(&tokens, vars);
    let value = parser.parse_expr()?;
    if parser.pos != tokens.len() {
        return Err(MathError::Parse("trailing tokens after expression".to_string()));
    }
    Ok(value)
}

/// Verify that `lhs_expr == rhs_expr` within tolerance `tol`.
///
/// # Errors
/// Returns [`MathError`] if either side fails to parse or evaluate.
pub fn verify_equality(lhs_expr: &str, rhs_expr: &str, tol: f64) -> Result<EquationCheck, MathError> {
    let lhs = eval_expr(lhs_expr)?;
    let rhs = eval_expr(rhs_expr)?;
    let diff = lhs - rhs;
    Ok(EquationCheck {
        lhs,
        rhs,
        diff,
        holds: diff.abs() <= tol,
    })
}

/// Substitute `var = value` into `equation` (`lhs = rhs`) and verify equality within `tol`.
///
/// # Errors
/// Returns [`MathError`] if the equation lacks a single `=` or either side fails to evaluate.
pub fn verify_equation(
    equation: &str,
    var: &str,
    value: f64,
    tol: f64,
) -> Result<EquationCheck, MathError> {
    let mut parts = equation.split('=');
    let lhs_str = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MathError::Parse("missing left-hand side of equation".to_string()))?;
    let rhs_str = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MathError::Parse("missing right-hand side of equation".to_string()))?;
    if parts.next().is_some() {
        return Err(MathError::Parse("equation has more than one '='".to_string()));
    }
    let vars = [(var, value)];
    let lhs = eval_expr_with_vars(lhs_str, &vars)?;
    let rhs = eval_expr_with_vars(rhs_str, &vars)?;
    let diff = lhs - rhs;
    Ok(EquationCheck {
        lhs,
        rhs,
        diff,
        holds: diff.abs() <= tol,
    })
}

/// Extract a simple equation substring like `"3x + 7 = 22"` and its single variable name.
#[must_use]
pub fn extract_simple_equation(prompt: &str) -> Option<(String, String)> {
    let eq_idx = prompt.find('=')?;
    let bytes = prompt.as_bytes();

    let is_eq_char = |b: u8| {
        b.is_ascii_alphanumeric()
            || matches!(b, b' ' | b'+' | b'-' | b'*' | b'/' | b'^' | b'(' | b')' | b'.')
    };

    let mut left = eq_idx;
    while left > 0 {
        if let Some(&b) = bytes.get(left - 1) {
            if is_eq_char(b) {
                left -= 1;
                continue;
            }
        }
        break;
    }

    let mut right = eq_idx + 1;
    while let Some(&b) = bytes.get(right) {
        if is_eq_char(b) {
            right += 1;
        } else {
            break;
        }
    }

    let raw_lhs = prompt.get(left..eq_idx)?.trim();
    let raw_rhs = prompt.get(eq_idx + 1..right)?.trim();

    // Trim leading prose words before the math expression (e.g. "Solve 3x + 7" -> "3x + 7").
    let lhs = strip_leading_prose(raw_lhs);
    let rhs = strip_trailing_prose(raw_rhs);
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }

    let var = detect_single_variable(lhs, rhs)?;
    let eq = format!("{lhs} = {rhs}");
    Some((eq, var))
}

fn strip_leading_prose(s: &str) -> &str {
    let parts: Vec<&str> = s.split_whitespace().collect();
    let mut start = parts.len();
    for (idx, word) in parts.iter().enumerate().rev() {
        let has_math = word
            .bytes()
            .any(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'^' | b'(' | b')'));
        let single_var = word.len() == 1 && word.bytes().all(|b| b.is_ascii_alphabetic());
        if has_math || single_var {
            start = idx;
        } else {
            break;
        }
    }
    if start == parts.len() {
        return "";
    }
    let first = parts.get(start).copied().unwrap_or("");
    let offset = s.rfind(first).unwrap_or(0);
    s.get(offset..).unwrap_or("").trim()
}

fn strip_trailing_prose(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        while let Some(&c) = bytes.get(i) {
            if c.is_ascii_whitespace() {
                break;
            }
            i += 1;
        }
        let word = s.get(start..i).unwrap_or("");
        let clean = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        let is_prose = clean.len() >= 2
            && clean.bytes().all(|c| c.is_ascii_alphabetic())
            && !matches!(clean.to_ascii_lowercase().as_str(), "pi")
            && !is_known_function(&clean.to_ascii_lowercase());
        if is_prose {
            return s.get(..start).unwrap_or("").trim();
        }
    }
    s.trim()
}

fn detect_single_variable(lhs: &str, rhs: &str) -> Option<String> {
    let mut found: Option<String> = None;
    for side in [lhs, rhs] {
        let tokens = tokenize(side).ok()?;
        for tok in tokens {
            if let Token::Ident(name) = tok {
                if name == "pi" || name == "e" || is_known_function(&name) {
                    continue;
                }
                if let Some(ref existing) = found {
                    if existing != &name {
                        return None;
                    }
                } else {
                    found = Some(name);
                }
            }
        }
    }
    found
}

/// Extract the most likely final numeric answer from a model draft.
#[must_use]
pub fn extract_final_number(text: &str) -> Option<f64> {
    extract_candidate_for_var(text, None)
}

fn extract_candidate_for_var(text: &str, var: Option<&str>) -> Option<f64> {
    let search_regions: Vec<&str> = text
        .rfind("</think>")
        .and_then(|idx| text.get(idx + "</think>".len()..))
        .map_or_else(|| vec![text], |after| vec![after, text]);

    for region in search_regions {
        let lower = region.to_ascii_lowercase();
        for marker in [
            "verified final answer:",
            "final answer:",
            "the answer is",
            "answer:",
            "result:",
        ] {
            if let Some(idx) = lower.rfind(marker) {
                if let Some(tail) = region.get(idx + marker.len()..) {
                    if let Some(n) = parse_leading_number_or_fraction(tail) {
                        return Some(n);
                    }
                }
            }
        }
        if let Some(v) = var {
            let v_low = v.to_ascii_lowercase();
            let bytes = lower.as_bytes();
            let mut pos = lower.len();
            while let Some(rel) = lower.get(..pos).and_then(|s| s.rfind(&v_low)) {
                let left_ok = rel == 0
                    || !bytes
                        .get(rel - 1)
                        .is_some_and(u8::is_ascii_alphanumeric);
                let after_var = rel + v_low.len();
                let right_ok = !bytes
                    .get(after_var)
                    .is_some_and(u8::is_ascii_alphanumeric);
                if left_ok && right_ok {
                    if let Some(rest) = region.get(after_var..) {
                        let rest_t = rest.trim_start();
                        if let Some(after_eq) = rest_t.strip_prefix('=') {
                            if let Some(n) = parse_leading_number_or_fraction(after_eq) {
                                return Some(n);
                            }
                        }
                    }
                }
                if rel == 0 {
                    break;
                }
                pos = rel;
            }
        }
    }
    None
}

fn parse_leading_number_or_fraction(s: &str) -> Option<f64> {
    let cleaned = s.trim_start().trim_start_matches(['*', '`', '$', ' ']);
    let (num, rest) = parse_one_number(cleaned)?;
    let rest_t = rest.trim_start();
    if let Some(after_slash) = rest_t.strip_prefix('/') {
        if let Some((den, _)) = parse_one_number(after_slash.trim_start()) {
            if den.abs() > 1e-12 {
                return Some(num / den);
            }
        }
    }
    Some(num)
}

fn parse_one_number(s: &str) -> Option<(f64, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if matches!(bytes.get(i), Some(b'-' | b'+')) {
        i += 1;
    }
    let digit_start = i;
    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_digit() || b == b'.' {
            i += 1;
        } else {
            break;
        }
    }
    if i == digit_start {
        return None;
    }
    let val = s.get(..i)?.parse::<f64>().ok()?;
    let rest = s.get(i..).unwrap_or("");
    Some((val, rest))
}

fn format_clean_num(val: f64) -> String {
    if val.abs() < 1e-12 {
        return "0".to_string();
    }
    let rounded = val.round();
    if (val - rounded).abs() < 1e-9 {
        #[allow(clippy::cast_possible_truncation)]
        return format!("{}", rounded as i64);
    }
    format!("{val:.6}").trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Analytically solve a single-variable linear equation `lhs = rhs`.
///
/// Linearity is verified at `x = 0, 1, 2, -1` before computing the root, and the
/// resulting root is verified by direct substitution.
///
/// # Errors
/// Returns [`MathError`] if the equation is malformed, nonlinear, or has no unique root.
pub fn solve_linear_equation(equation: &str, var: &str) -> Result<f64, MathError> {
    let mut parts = equation.split('=');
    let lhs_str = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MathError::Parse("missing left-hand side of equation".to_string()))?;
    let rhs_str = parts
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| MathError::Parse("missing right-hand side of equation".to_string()))?;
    if parts.next().is_some() {
        return Err(MathError::Parse("equation has more than one '='".to_string()));
    }
    let eval_diff = |x: f64| -> Result<f64, MathError> {
        let vars = [(var, x)];
        Ok(eval_expr_with_vars(lhs_str, &vars)? - eval_expr_with_vars(rhs_str, &vars)?)
    };
    let d0 = eval_diff(0.0)?;
    let d1 = eval_diff(1.0)?;
    let d2 = eval_diff(2.0)?;
    let dm1 = eval_diff(-1.0)?;
    let slope = d1 - d0;
    if (d2 - 2.0_f64.mul_add(slope, d0)).abs() > 1e-7 || (dm1 - (d0 - slope)).abs() > 1e-7 {
        return Err(MathError::Domain("equation is not linear".to_string()));
    }
    if slope.abs() <= 1e-12 {
        return Err(MathError::Domain("equation has no unique solution".to_string()));
    }
    let root = -d0 / slope;
    let check = verify_equation(equation, var, root, 1e-7)?;
    if !check.holds {
        return Err(MathError::Domain("computed root failed substitution check".to_string()));
    }
    Ok(if root.abs() < 1e-12 { 0.0 } else { root })
}

/// Extract and analytically solve a single-variable linear equation from `prompt`.
///
/// Returns `(formatted_verdict, clean_root)` when solved and substitution-verified.
#[must_use]
pub fn solve_prompt_linear(prompt: &str) -> Option<(String, String)> {
    let (eq, var) = extract_simple_equation(prompt)?;
    let root = solve_linear_equation(&eq, &var).ok()?;
    let check = verify_equation(&eq, &var, root, 1e-7).ok()?;
    let root_s = format_clean_num(root);
    let lhs_s = format_clean_num(check.lhs);
    let rhs_s = format_clean_num(check.rhs);
    let diff_s = format_clean_num(check.diff);
    Some((
        format!("[math-solve: EXACT] {eq} -> {var} = {root_s} (lhs={lhs_s}, rhs={rhs_s}, diff={diff_s})"),
        root_s,
    ))
}

/// Automatically check a model draft against a simple single-variable equation in `prompt`.
///
/// Returns a deterministic verdict string if both an equation and candidate answer are found.
#[must_use]
pub fn verify_prompt_draft(prompt: &str, draft: &str) -> Option<String> {
    let (eq, var) = extract_simple_equation(prompt)?;
    let candidate = extract_candidate_for_var(draft, Some(&var))?;
    let check = verify_equation(&eq, &var, candidate, 1e-6).ok()?;
    let status = if check.holds { "PASS" } else { "FAIL" };
    Some(format!(
        "[math-verify: {status}] {eq} at {var} = {} -> lhs={}, rhs={}, diff={}",
        format_clean_num(candidate),
        format_clean_num(check.lhs),
        format_clean_num(check.rhs),
        format_clean_num(check.diff),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn evaluates_precedence_and_implicit_mul() {
        assert_close(eval_expr("2 + 3 * 4").unwrap_or(0.0), 14.0, 1e-9);
        assert_close(eval_expr("(2 + 3) * 4").unwrap_or(0.0), 20.0, 1e-9);
        assert_close(eval_expr("2^3^2").unwrap_or(0.0), 512.0, 1e-9);
        assert_close(eval_expr("-2^2").unwrap_or(0.0), -4.0, 1e-9);
        assert_close(eval_expr("(-2)^2").unwrap_or(0.0), 4.0, 1e-9);
        assert_close(
            eval_expr_with_vars("3x + 7", &[("x", 5.0)]).unwrap_or(0.0),
            22.0,
            1e-9,
        );
        assert_close(
            eval_expr_with_vars("2(x + 1)", &[("x", 4.0)]).unwrap_or(0.0),
            10.0,
            1e-9,
        );
        assert_close(
            eval_expr("2pi").unwrap_or(0.0),
            2.0 * std::f64::consts::PI,
            1e-9,
        );
    }

    #[test]
    fn evaluates_math_functions_and_number_theory() {
        assert_close(eval_expr("sqrt(144) + abs(-3)").unwrap_or(0.0), 15.0, 1e-9);
        assert_close(eval_expr("log2(1024)").unwrap_or(0.0), 10.0, 1e-9);
        assert_close(eval_expr("ln(e)").unwrap_or(0.0), 1.0, 1e-9);
        assert_close(eval_expr("gcd(48, 18)").unwrap_or(0.0), 6.0, 1e-9);
        assert_close(eval_expr("lcm(12, 18)").unwrap_or(0.0), 36.0, 1e-9);
        assert_close(eval_expr("mod(17, 5)").unwrap_or(0.0), 2.0, 1e-9);
        assert_close(eval_expr("fact(5)").unwrap_or(0.0), 120.0, 1e-9);

        assert_eq!(gcd(48, 18), 6);
        assert_eq!(lcm(12, 18), Some(36));
        assert!(is_prime(97));
        assert!(!is_prime(1));
        assert!(!is_prime(91));
        assert_eq!(mod_pow(4, 13, 497), Ok(445));
        assert_eq!(factorial_u128(20), Ok(2_432_902_008_176_640_000));
        assert!(factorial_u128(35).is_err());
    }

    #[test]
    fn handles_errors_without_panicking() {
        assert_eq!(eval_expr("1 / 0"), Err(MathError::DivisionByZero));
        assert!(matches!(eval_expr("sqrt(-4)"), Err(MathError::Domain(_))));
        assert!(matches!(eval_expr("(1 + 2"), Err(MathError::Parse(_))));
        assert_eq!(mod_pow(2, 3, 0), Err(MathError::DivisionByZero));
    }

    #[test]
    fn verifies_equations_and_prompt_drafts() {
        let ok = verify_equation("3x + 7 = 22", "x", 5.0, 1e-9);
        assert!(matches!(ok, Ok(c) if c.holds));

        let bad = verify_equation("3x + 7 = 22", "x", 4.0, 1e-9);
        assert!(matches!(bad, Ok(c) if !c.holds && (c.diff + 3.0).abs() < 1e-9));

        let quad = verify_equation("x^2 - 9 = 0", "x", -3.0, 1e-9);
        assert!(matches!(quad, Ok(c) if c.holds));

        let pass_verdict =
            verify_prompt_draft("Solve 3x + 7 = 22 for x", "After solving, Final answer: 5");
        assert!(pass_verdict.as_deref().is_some_and(|s| s.contains("PASS")));

        let fail_verdict =
            verify_prompt_draft("Solve 3x + 7 = 22 for x", "So we get x = 4");
        assert!(fail_verdict.as_deref().is_some_and(|s| s.contains("FAIL")));

        let solved = solve_linear_equation("9x + 5 = 4x - 20", "x");
        assert!(matches!(solved, Ok(r) if (r + 5.0).abs() < 1e-9));
        assert!(solve_linear_equation("x^2 - 9 = 0", "x").is_err());
        let p_solved = solve_prompt_linear("Solve 9x + 5 = 4x - 20 for x");
        assert!(p_solved.as_ref().is_some_and(|(v, r)| v.contains("EXACT") && r == "-5"));

        let tricky = verify_prompt_draft(
            "Solve 3x + 7 = 22 for x",
            "So x = 5. Let's check: 3(5) + 7 = 22, 15 + 7 = 22.",
        );
        assert!(tricky.as_deref().is_some_and(|s| s.contains("PASS") && s.contains("x = 5")));

        let frac = verify_prompt_draft("Solve 2x + 5 = 12 for x", "Final answer: 7/2");
        assert!(frac.as_deref().is_some_and(|s| s.contains("PASS") && s.contains("3.5")));
    }
}
