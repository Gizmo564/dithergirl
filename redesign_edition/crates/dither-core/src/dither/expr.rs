//! A small, self-contained arithmetic expression parser/evaluator for the
//! "Math Expression" node -- lets a user type a formula like
//! `sin(x * 10 + l * 6) * 0.5 + 0.5` and have it run per-pixel.
//!
//! Deliberately hand-rolled rather than pulling in a third-party
//! expression-eval crate: this code can't be compiled or tested before
//! being handed off, so a small, fully-owned parser whose every code
//! path is visible here is lower risk than integrating an unfamiliar
//! crate's API blind (the same reasoning that kept `egui_node_editor`
//! integration research-heavy earlier in this project). The grammar is
//! intentionally minimal -- numbers, the variables `l`/`x`/`y`, `+ - * /
//! ^ %`, unary `-`, parens, and a fixed set of named functions.

use rayon::prelude::*;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum ExprError {
    UnexpectedChar(char),
    UnexpectedEnd,
    Expected(&'static str),
    UnknownVariable(String),
    UnknownFunction(String),
    WrongArgCount { func: String, expected: usize, got: usize },
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExprError::UnexpectedChar(c) => write!(f, "unexpected character '{c}'"),
            ExprError::UnexpectedEnd => write!(f, "expression ended unexpectedly"),
            ExprError::Expected(what) => write!(f, "expected {what}"),
            ExprError::UnknownVariable(name) => {
                write!(f, "unknown variable '{name}' (use l, x, or y)")
            }
            ExprError::UnknownFunction(name) => write!(f, "unknown function '{name}'"),
            ExprError::WrongArgCount { func, expected, got } => write!(
                f,
                "{func}() expects {expected} argument(s), got {got}"
            ),
        }
    }
}

// ---------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f32),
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

fn tokenize(src: &str) -> Result<Vec<Token>, ExprError> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '%' => {
                tokens.push(Token::Percent);
                i += 1;
            }
            '^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let value = text.parse::<f32>().map_err(|_| ExprError::Expected("a number"))?;
                tokens.push(Token::Num(value));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                tokens.push(Token::Ident(text));
            }
            other => return Err(ExprError::UnexpectedChar(other)),
        }
    }

    Ok(tokens)
}

// ---------------------------------------------------------------------
// AST + recursive-descent parser
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Ast {
    Num(f32),
    Var(char),
    Neg(Box<Ast>),
    Add(Box<Ast>, Box<Ast>),
    Sub(Box<Ast>, Box<Ast>),
    Mul(Box<Ast>, Box<Ast>),
    Div(Box<Ast>, Box<Ast>),
    Rem(Box<Ast>, Box<Ast>),
    Pow(Box<Ast>, Box<Ast>),
    Call(String, Vec<Ast>),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos).cloned();
        self.pos += 1;
        t
    }

    fn expect(&mut self, tok: &Token) -> Result<(), ExprError> {
        match self.next() {
            Some(t) if &t == tok => Ok(()),
            Some(_) => Err(ExprError::Expected("matching token")),
            None => Err(ExprError::UnexpectedEnd),
        }
    }

    // expr := term (( '+' | '-' ) term)*
    fn parse_expr(&mut self) -> Result<Ast, ExprError> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = Ast::Add(Box::new(lhs), Box::new(rhs));
                }
                Some(Token::Minus) => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = Ast::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // term := power (( '*' | '/' | '%' ) power)*
    fn parse_term(&mut self) -> Result<Ast, ExprError> {
        let mut lhs = self.parse_pow()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.next();
                    let rhs = self.parse_pow()?;
                    lhs = Ast::Mul(Box::new(lhs), Box::new(rhs));
                }
                Some(Token::Slash) => {
                    self.next();
                    let rhs = self.parse_pow()?;
                    lhs = Ast::Div(Box::new(lhs), Box::new(rhs));
                }
                Some(Token::Percent) => {
                    self.next();
                    let rhs = self.parse_pow()?;
                    lhs = Ast::Rem(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    // power := unary ('^' power)?   (right-associative)
    fn parse_pow(&mut self) -> Result<Ast, ExprError> {
        let base = self.parse_unary()?;
        if let Some(Token::Caret) = self.peek() {
            self.next();
            let exp = self.parse_pow()?;
            Ok(Ast::Pow(Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    // unary := '-' unary | primary
    fn parse_unary(&mut self) -> Result<Ast, ExprError> {
        if let Some(Token::Minus) = self.peek() {
            self.next();
            let inner = self.parse_unary()?;
            return Ok(Ast::Neg(Box::new(inner)));
        }
        self.parse_primary()
    }

    // primary := number | ident '(' args ')' | ident | '(' expr ')'
    fn parse_primary(&mut self) -> Result<Ast, ExprError> {
        match self.next() {
            Some(Token::Num(n)) => Ok(Ast::Num(n)),
            Some(Token::LParen) => {
                let inner = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(inner)
            }
            Some(Token::Ident(name)) => {
                if let Some(Token::LParen) = self.peek() {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != Some(&Token::RParen) {
                        args.push(self.parse_expr()?);
                        while self.peek() == Some(&Token::Comma) {
                            self.next();
                            args.push(self.parse_expr()?);
                        }
                    }
                    self.expect(&Token::RParen)?;
                    Ok(Ast::Call(name, args))
                } else if name.len() == 1 && matches!(name.as_str(), "l" | "x" | "y" | "r" | "g" | "b" | "t") {
                    Ok(Ast::Var(name.chars().next().unwrap()))
                } else if let Some(c) = sound_var(&name) {
                    Ok(Ast::Var(c))
                } else {
                    Err(ExprError::UnknownVariable(name))
                }
            }
            Some(_) => Err(ExprError::Expected("a value")),
            None => Err(ExprError::UnexpectedEnd),
        }
    }
}

/// Soundtrack variables (0..1, 0 without a soundtrack) and their slot
/// letters: level, bass, mid, treble, beat (a pulse on each bass hit).
fn sound_var(name: &str) -> Option<char> {
    Some(match name {
        "level" => 'L',
        "bass" => 'B',
        "mid" => 'M',
        "treble" => 'T',
        "beat" => 'K',
        _ => return None,
    })
}

/// Number of variable slots: [l, x, y, r, g, b, t, level, bass, mid, treble, beat].
pub const VARS: usize = 12;

fn eval(ast: &Ast, v: &[f32; VARS]) -> Result<f32, ExprError> {
    let (l, x, y) = (v[0], v[1], v[2]);
    Ok(match ast {
        Ast::Num(n) => *n,
        Ast::Var('l') => l,
        Ast::Var('x') => x,
        Ast::Var('y') => y,
        Ast::Var('r') => v[3],
        Ast::Var('g') => v[4],
        Ast::Var('b') => v[5],
        Ast::Var('t') => v[6],
        Ast::Var('L') => v[7],
        Ast::Var('B') => v[8],
        Ast::Var('M') => v[9],
        Ast::Var('T') => v[10],
        Ast::Var('K') => v[11],
        Ast::Var(other) => return Err(ExprError::UnknownVariable(other.to_string())),
        Ast::Neg(a) => -eval(a, v)?,
        Ast::Add(a, b) => eval(a, v)? + eval(b, v)?,
        Ast::Sub(a, b) => eval(a, v)? - eval(b, v)?,
        Ast::Mul(a, b) => eval(a, v)? * eval(b, v)?,
        Ast::Div(a, b) => {
            let denom = eval(b, v)?;
            if denom == 0.0 {
                0.0
            } else {
                eval(a, v)? / denom
            }
        }
        Ast::Rem(a, b) => {
            let denom = eval(b, v)?;
            if denom == 0.0 {
                0.0
            } else {
                eval(a, v)?.rem_euclid(denom)
            }
        }
        Ast::Pow(a, b) => eval(a, v)?.powf(eval(b, v)?),
        Ast::Call(name, args) => {
            let vals = args
                .iter()
                .map(|a| eval(a, v))
                .collect::<Result<Vec<_>, _>>()?;
            call_fn(name, &vals)?
        }
    })
}

fn call_fn(name: &str, args: &[f32]) -> Result<f32, ExprError> {
    fn arity(name: &str, args: &[f32], n: usize) -> Result<(), ExprError> {
        if args.len() != n {
            Err(ExprError::WrongArgCount {
                func: name.to_owned(),
                expected: n,
                got: args.len(),
            })
        } else {
            Ok(())
        }
    }

    match name {
        "sin" => {
            arity(name, args, 1)?;
            Ok(args[0].sin())
        }
        "cos" => {
            arity(name, args, 1)?;
            Ok(args[0].cos())
        }
        "abs" => {
            arity(name, args, 1)?;
            Ok(args[0].abs())
        }
        "sqrt" => {
            arity(name, args, 1)?;
            Ok(args[0].max(0.0).sqrt())
        }
        "floor" => {
            arity(name, args, 1)?;
            Ok(args[0].floor())
        }
        "ceil" => {
            arity(name, args, 1)?;
            Ok(args[0].ceil())
        }
        "min" => {
            arity(name, args, 2)?;
            Ok(args[0].min(args[1]))
        }
        "max" => {
            arity(name, args, 2)?;
            Ok(args[0].max(args[1]))
        }
        "clamp" => {
            arity(name, args, 3)?;
            Ok(args[0].clamp(args[1].min(args[2]), args[1].max(args[2])))
        }
        "pow" => {
            arity(name, args, 2)?;
            Ok(args[0].powf(args[1]))
        }
        other => Err(ExprError::UnknownFunction(other.to_owned())),
    }
}

/// A parsed, ready-to-evaluate expression. Variables available inside
/// the formula: `l` (input luminance, `[0, 1]`), `x`/`y` (normalized
/// pixel position, `[0, 1]`). Functions: `sin cos abs sqrt floor ceil
/// min max pow clamp`.
#[derive(Debug, Clone)]
pub struct CompiledExpr {
    ast: Ast,
}

impl CompiledExpr {
    pub fn compile(src: &str) -> Result<Self, ExprError> {
        let tokens = tokenize(src)?;
        let mut parser = Parser { tokens, pos: 0 };
        let ast = parser.parse_expr()?;
        if parser.pos != parser.tokens.len() {
            return Err(ExprError::Expected("end of expression"));
        }
        Ok(Self { ast })
    }

    pub fn eval(&self, l: f32, x: f32, y: f32) -> f32 {
        eval(&self.ast, &[l, x, y, l, l, l, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap_or(l)
    }

    /// Evaluate with colour channels `r`,`g`,`b`, time `t` and the
    /// soundtrack variables available (`v` = [l, x, y, r, g, b, t, level,
    /// bass, mid, treble, beat]).
    pub fn eval_rgb(&self, v: &[f32; VARS], fallback: f32) -> f32 {
        eval(&self.ast, v).unwrap_or(fallback)
    }
}

/// Pixel Script: three expressions (for R, G, B) evaluated per pixel with
/// variables `r g b` (0..1), `l` (luma), `x y` (0..1 across the image)
/// and `t` (timeline 0..1).
pub fn pixel_script(
    buf: &crate::buffer::Buffer,
    er: &CompiledExpr,
    eg: &CompiledExpr,
    eb: &CompiledExpr,
    t: f32,
    sound: [f32; 5],
) -> crate::buffer::Buffer {
    let (w, h) = (buf.width as usize, buf.height as usize);
    let mut out = buf.clone();
    if w == 0 {
        return out;
    }
    out.pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        let ny = if h > 1 { y as f32 / (h - 1) as f32 } else { 0.0 };
        for (x, px) in row.chunks_exact_mut(4).enumerate() {
            let nx = if w > 1 { x as f32 / (w - 1) as f32 } else { 0.0 };
            let (r, g, b) = (px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0);
            let l = 0.299 * r + 0.587 * g + 0.114 * b;
            let [lv, bs, md, tr, bt] = sound;
            let v = [l, nx, ny, r, g, b, t, lv, bs, md, tr, bt];
            px[0] = (er.eval_rgb(&v, r).clamp(0.0, 1.0) * 255.0).round() as u8;
            px[1] = (eg.eval_rgb(&v, g).clamp(0.0, 1.0) * 255.0).round() as u8;
            px[2] = (eb.eval_rgb(&v, b).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    out
}

/// Run a compiled expression over every pixel of a grayscale/luminance
/// buffer, with `x`/`y` normalized to `[0, 1]` across the image. Output
/// is clamped back to `[0, 1]` so it stays a valid luminance signal for
/// whatever dithering node comes next in the graph.
pub fn apply_expr(gray: &[f32], width: u32, height: u32, expr: &CompiledExpr) -> Vec<f32> {
    let w = width as usize;
    let h = height as usize;
    let mut out = vec![0.0f32; gray.len()];
    if w == 0 {
        return out;
    }
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let ny = if h > 1 { y as f32 / (h - 1) as f32 } else { 0.0 };
        for (x, v) in row.iter_mut().enumerate() {
            let nx = if w > 1 { x as f32 / (w - 1) as f32 } else { 0.0 };
            *v = expr.eval(gray[y * w + x], nx, ny).clamp(0.0, 1.0);
        }
    });
    out
}
