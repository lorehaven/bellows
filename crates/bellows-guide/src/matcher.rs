//! The byte-level pushdown matcher.

use std::sync::Arc;

use crate::{ANY, ANY_ARRAY, ANY_NUMBER, ANY_OBJECT, ANY_STRING, BOOL_NULL, Grammar, Node};

/// Longest run of whitespace between JSON tokens.
pub const MAX_WS: u8 = 32;

/// No limit (array sizes, string lengths).
const NONE: u32 = u32::MAX;

/// Object key not declared (`additionalProperties`).
const EXTRA: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ObjPhase {
    /// After `{`: a key or `}`.
    Open,
    /// After a key: `:`.
    Colon,
    /// After a value: `,` or `}`.
    AfterValue,
    /// After `,`: a key.
    Comma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ArrPhase {
    Open,
    AfterValue,
    Comma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Frame {
    /// A value of `node` starts here (whitespace first is fine).
    Val { node: u32 },
    /// Inside a string; `len` characters so far. `esc`: 0 none, 1 after `\`, 2..=5 hex digits
    /// of `\u` read so far + 2. `utf8`: continuation bytes still due (low nibble) and the range
    /// the next one must be in (high nibble, see [`str_step`]). For an undeclared object key,
    /// `live` has a bit per declared key (the first 64) whose bytes match the `kpos` bytes read
    /// so far, so the key cannot repeat a declared name; 0 for other strings.
    Str {
        min: u32,
        max: u32,
        len: u32,
        esc: u8,
        utf8: u8,
        kpos: u32,
        live: u64,
    },
    /// A number; `phase` as in [`Frame::num`].
    Num { int: bool, phase: u8 },
    /// One of the byte strings of a `Literal` node: the first `pos` bytes match candidate
    /// `rep` (and every candidate with the same prefix).
    Lit { node: u32, pos: u32, rep: u32 },
    Obj {
        node: u32,
        phase: ObjPhase,
        next: u32,
        cur: u32,
    },
    /// A declared key of the object below, matched like a literal over its properties.
    Key { pos: u32, rep: u32 },
    Arr {
        node: u32,
        phase: ArrPhase,
        count: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Stack {
    frames: Vec<Frame>,
    ws: u8,
}

/// Where generation is in the grammar: the set of live parses.
#[derive(Debug, Clone)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    stacks: Vec<Stack>,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\t' | b'\r')
}

impl Matcher {
    pub(crate) fn new(grammar: Arc<Grammar>) -> Self {
        let root = grammar.root;
        Self {
            grammar,
            stacks: vec![Stack {
                frames: vec![Frame::Val { node: root }],
                ws: 0,
            }],
        }
    }

    /// True while some parse is alive.
    pub fn is_alive(&self) -> bool {
        !self.stacks.is_empty()
    }

    /// The output may end here.
    pub fn can_end(&self) -> bool {
        self.stacks.iter().any(|s| self.stack_can_end(s))
    }

    /// The output is complete and nothing may follow (only the end is allowed).
    pub fn is_closed(&self) -> bool {
        !self.stacks.is_empty() && self.stacks.iter().all(|s| s.frames.is_empty())
    }

    fn stack_can_end(&self, s: &Stack) -> bool {
        match s.frames.as_slice() {
            [] => true,
            [Frame::Num { phase, .. }] => num_complete(*phase),
            [Frame::Lit { node, pos, rep }] => self.lit_complete(*node, *pos, *rep),
            // A choice with an empty candidate, before any byte.
            [Frame::Val { node }] => {
                matches!(self.grammar.node(*node), Node::Literal(c) if c.iter().any(Vec::is_empty))
            }
            _ => false,
        }
    }

    /// Whether `bytes` could come next (without consuming them).
    pub fn accepts(&self, bytes: &[u8]) -> bool {
        let mut stacks = self.stacks.clone();
        for &b in bytes {
            stacks = self.step_all(&stacks, b);
            if stacks.is_empty() {
                return false;
            }
        }
        true
    }

    /// Consumes `bytes`; returns false (and leaves no live parse) if they do not fit.
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            self.stacks = self.step_all(&self.stacks, b);
            if self.stacks.is_empty() {
                return false;
            }
        }
        true
    }

    fn step_all(&self, stacks: &[Stack], b: u8) -> Vec<Stack> {
        let mut out: Vec<Stack> = Vec::with_capacity(stacks.len());
        for s in stacks {
            let mut next = Vec::new();
            self.step(s.clone(), b, &mut next);
            for n in next {
                if !out.contains(&n) {
                    out.push(n);
                }
            }
        }
        out
    }

    fn lit_cands(&self, node: u32) -> &[Vec<u8>] {
        match self.grammar.node(node) {
            Node::Literal(c) => c,
            _ => &[],
        }
    }

    fn lit_complete(&self, node: u32, pos: u32, rep: u32) -> bool {
        let cands = self.lit_cands(node);
        let prefix = &cands[rep as usize][..pos as usize];
        cands
            .iter()
            .any(|c| c.len() == pos as usize && c.starts_with(prefix))
    }

    fn props(&self, obj: u32) -> (&[crate::Prop], Option<u32>) {
        match self.grammar.node(obj) {
            Node::Object { props, extra } => (props, *extra),
            _ => (&[], Some(ANY)),
        }
    }

    /// Declared properties a key may name after `next`: up to the first required one.
    fn key_range(&self, obj: u32, next: u32) -> std::ops::Range<usize> {
        let (props, _) = self.props(obj);
        let start = (next as usize).min(props.len());
        let end = props[start..]
            .iter()
            .position(|p| p.required)
            .map_or(props.len(), |i| start + i + 1);
        start..end
    }

    fn required_left(&self, obj: u32, next: u32) -> bool {
        let (props, _) = self.props(obj);
        props.iter().skip(next as usize).any(|p| p.required)
    }

    /// Feeds one byte to one stack; the resulting stacks go to `out` (none: dead).
    #[allow(clippy::too_many_lines)] // one arm per frame kind
    fn step(&self, mut s: Stack, b: u8, out: &mut Vec<Stack>) {
        let Some(&top) = s.frames.last() else { return };
        // Whitespace between tokens, not before the top-level value.
        let ws_ok = match top {
            Frame::Val { .. } => s.frames.len() > 1,
            Frame::Obj { .. } | Frame::Arr { .. } => true,
            _ => false,
        };
        if is_ws(b) && ws_ok {
            if s.ws < MAX_WS {
                s.ws += 1;
                out.push(s);
            }
            return;
        }
        if !is_ws(b) {
            s.ws = 0;
        }
        let last = s.frames.len() - 1;
        match top {
            Frame::Val { node } => self.start_value(s, node, b, out),
            Frame::Str {
                min,
                max,
                len,
                esc,
                utf8,
                kpos,
                live,
            } => {
                if b == b'"' && esc == 0 && utf8 == 0 {
                    if len >= min && !self.names_declared_key(&s, kpos, live) {
                        s.frames.pop();
                        out.push(s);
                    }
                    return;
                }
                let Some((len, esc, utf8)) = str_step(len, max, esc, utf8, b) else {
                    return;
                };
                let live = if live == 0 {
                    0
                } else {
                    self.key_live(&s, kpos, live, b)
                };
                s.frames[last] = Frame::Str {
                    min,
                    max,
                    len,
                    esc,
                    utf8,
                    kpos: kpos + 1,
                    live,
                };
                out.push(s);
            }
            Frame::Num { int, phase } => match num_step(phase, int, b) {
                Some(p) => {
                    s.frames[last] = Frame::Num { int, phase: p };
                    out.push(s);
                }
                None if num_complete(phase) => {
                    s.frames.pop();
                    self.after_pop_refeed(s, b, out);
                }
                None => {}
            },
            Frame::Lit { node, pos, rep } => {
                let cands = self.lit_cands(node);
                let prefix = &cands[rep as usize][..pos as usize];
                let next = cands
                    .iter()
                    .position(|c| c.starts_with(prefix) && c.get(pos as usize) == Some(&b));
                if let Some(r) = next {
                    let pos = pos + 1;
                    s.frames[last] = Frame::Lit {
                        node,
                        pos,
                        rep: r as u32,
                    };
                    // Done when the match is complete and nothing longer is possible.
                    let longer = cands.iter().any(|c| {
                        c.len() > pos as usize && c.starts_with(&cands[r][..pos as usize])
                    });
                    if longer {
                        out.push(s);
                    } else {
                        s.frames.pop();
                        out.push(s);
                    }
                } else if self.lit_complete(node, pos, rep) {
                    s.frames.pop();
                    self.after_pop_refeed(s, b, out);
                }
            }
            Frame::Key { pos, rep } => {
                let Some(&Frame::Obj {
                    node: obj, next, ..
                }) = s.frames.get(last.wrapping_sub(1))
                else {
                    return;
                };
                let (props, _) = self.props(obj);
                let range = self.key_range(obj, next);
                let prefix = &props[rep as usize].key[..pos as usize];
                let Some(r) = range.clone().find(|&j| {
                    props[j].key.starts_with(prefix) && props[j].key.get(pos as usize) == Some(&b)
                }) else {
                    return;
                };
                let pos = pos + 1;
                if props[r].key.len() == pos as usize {
                    // Keys are quoted: no key is a prefix of another.
                    s.frames.pop();
                    let l = s.frames.len() - 1;
                    s.frames[l] = Frame::Obj {
                        node: obj,
                        phase: ObjPhase::Colon,
                        next: r as u32 + 1,
                        cur: r as u32,
                    };
                } else {
                    s.frames[last] = Frame::Key { pos, rep: r as u32 };
                }
                out.push(s);
            }
            Frame::Obj {
                node,
                phase,
                next,
                cur,
            } => {
                let (props, extra) = self.props(node);
                let done_ok = !self.required_left(node, next);
                match (phase, b) {
                    (ObjPhase::Open | ObjPhase::AfterValue, b'}') if done_ok => {
                        s.frames.pop();
                        out.push(s);
                    }
                    (ObjPhase::AfterValue, b',') => {
                        let more = !self.key_range(node, next).is_empty() || extra.is_some();
                        if more {
                            s.frames[last] = Frame::Obj {
                                node,
                                phase: ObjPhase::Comma,
                                next,
                                cur,
                            };
                            out.push(s);
                        }
                    }
                    (ObjPhase::Open | ObjPhase::Comma, b'"') => {
                        let range = self.key_range(node, next);
                        if let Some(first) = range.clone().next() {
                            let mut k = s.clone();
                            k.frames.push(Frame::Key {
                                pos: 1,
                                rep: first as u32,
                            });
                            out.push(k);
                        }
                        if extra.is_some() {
                            // An undeclared key: any string except a declared key's name
                            // (as written, without escapes; the first 64 declared keys).
                            let n = props.len().min(64);
                            let live = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
                            s.frames[last] = Frame::Obj {
                                node,
                                phase: ObjPhase::Colon,
                                next,
                                cur: EXTRA,
                            };
                            s.frames.push(Frame::Str {
                                min: 0,
                                max: NONE,
                                len: 0,
                                esc: 0,
                                utf8: 0,
                                kpos: 0,
                                live,
                            });
                            out.push(s);
                        }
                    }
                    (ObjPhase::Colon, b':') => {
                        let value = if cur == EXTRA {
                            extra.unwrap_or(ANY)
                        } else {
                            props[cur as usize].node
                        };
                        s.frames[last] = Frame::Obj {
                            node,
                            phase: ObjPhase::AfterValue,
                            next,
                            cur,
                        };
                        s.frames.push(Frame::Val { node: value });
                        out.push(s);
                    }
                    _ => {}
                }
            }
            Frame::Arr { node, phase, count } => {
                let (items, min, max) = match self.grammar.node(node) {
                    Node::Array { items, min, max } => (*items, *min, *max),
                    _ => (ANY, 0, NONE),
                };
                match (phase, b) {
                    (ArrPhase::Open, b']') if min == 0 => {
                        s.frames.pop();
                        out.push(s);
                    }
                    (ArrPhase::AfterValue, b']') if count >= min => {
                        s.frames.pop();
                        out.push(s);
                    }
                    (ArrPhase::AfterValue, b',') if count < max => {
                        s.frames[last] = Frame::Arr {
                            node,
                            phase: ArrPhase::Comma,
                            count,
                        };
                        out.push(s);
                    }
                    (ArrPhase::Open | ArrPhase::Comma, _) if count < max => {
                        s.frames[last] = Frame::Arr {
                            node,
                            phase: ArrPhase::AfterValue,
                            count: count + 1,
                        };
                        s.frames.push(Frame::Val { node: items });
                        self.step(s, b, out);
                    }
                    _ => {}
                }
            }
        }
    }

    /// The first byte of a value of `node`.
    fn start_value(&self, mut s: Stack, node: u32, b: u8, out: &mut Vec<Stack>) {
        let last = s.frames.len() - 1;
        let replace = |s: &mut Stack, f: Frame| s.frames[last] = f;
        match self.grammar.node(node) {
            Node::Any => {
                let next = match b {
                    b'{' => ANY_OBJECT,
                    b'[' => ANY_ARRAY,
                    b'"' => ANY_STRING,
                    b'-' | b'0'..=b'9' => ANY_NUMBER,
                    _ => BOOL_NULL,
                };
                replace(&mut s, Frame::Val { node: next });
                self.step(s, b, out);
            }
            Node::Object { .. } => {
                if b == b'{' {
                    replace(
                        &mut s,
                        Frame::Obj {
                            node,
                            phase: ObjPhase::Open,
                            next: 0,
                            cur: 0,
                        },
                    );
                    out.push(s);
                }
            }
            Node::Array { .. } => {
                if b == b'[' {
                    replace(
                        &mut s,
                        Frame::Arr {
                            node,
                            phase: ArrPhase::Open,
                            count: 0,
                        },
                    );
                    out.push(s);
                }
            }
            Node::String { min, max } => {
                if b == b'"' {
                    replace(
                        &mut s,
                        Frame::Str {
                            min: *min,
                            max: *max,
                            len: 0,
                            esc: 0,
                            utf8: 0,
                            kpos: 0,
                            live: 0,
                        },
                    );
                    out.push(s);
                }
            }
            Node::Integer | Node::Number => {
                let int = matches!(self.grammar.node(node), Node::Integer);
                if let Some(phase) = num_step(0, int, b) {
                    replace(&mut s, Frame::Num { int, phase });
                    out.push(s);
                }
            }
            Node::Literal(cands) => {
                if cands.iter().any(Vec::is_empty) {
                    // An empty choice: done before this byte.
                    let mut done = s.clone();
                    done.frames.pop();
                    self.after_pop_refeed(done, b, out);
                }
                if let Some(rep) = cands.iter().position(|c| !c.is_empty()) {
                    replace(
                        &mut s,
                        Frame::Lit {
                            node,
                            pos: 0,
                            rep: rep as u32,
                        },
                    );
                    self.step(s, b, out);
                }
            }
            Node::Union(alts) => {
                for &alt in alts {
                    let mut a = s.clone();
                    a.frames[last] = Frame::Val { node: alt };
                    self.step(a, b, out);
                }
            }
        }
    }

    /// The declared keys of the object under an undeclared-key string.
    fn key_props(&self, s: &Stack) -> &[crate::Prop] {
        match s.frames.len().checked_sub(2).and_then(|i| s.frames.get(i)) {
            Some(&Frame::Obj { node, .. }) => self.props(node).0,
            _ => &[],
        }
    }

    /// `live` narrowed to the declared keys whose next byte (after `kpos` read) is `b`.
    fn key_live(&self, s: &Stack, kpos: u32, live: u64, b: u8) -> u64 {
        let props = self.key_props(s);
        let mut out = 0;
        for (i, p) in props.iter().enumerate().take(64) {
            // `key` is quoted: content byte `kpos` is `key[kpos + 1]`.
            if live & (1 << i) != 0 && p.key.get(kpos as usize + 1) == Some(&b) {
                out |= 1 << i;
            }
        }
        out
    }

    /// The undeclared key just closed spells a declared key's name.
    fn names_declared_key(&self, s: &Stack, kpos: u32, live: u64) -> bool {
        live != 0
            && self
                .key_props(s)
                .iter()
                .enumerate()
                .take(64)
                .any(|(i, p)| live & (1 << i) != 0 && p.key.len() == kpos as usize + 2)
    }

    /// A value ended because `b` cannot continue it: `b` goes to the parent.
    fn after_pop_refeed(&self, s: Stack, b: u8, out: &mut Vec<Stack>) {
        if s.frames.is_empty() {
            return; // nothing may follow the top-level value
        }
        self.step(s, b, out);
    }
}

/// One byte inside a string (not its closing quote): the new `(len, esc, utf8)`, or `None` if
/// the byte cannot come here. Only well-formed UTF-8 passes: no overlong forms, no surrogates
/// (`ED A0..`), nothing above U+10FFFF. The high nibble of `utf8` names the range of the next
/// continuation byte: 0 `80..=BF`, 1 `A0..=BF` (after `E0`), 2 `80..=9F` (after `ED`),
/// 3 `90..=BF` (after `F0`), 4 `80..=8F` (after `F4`).
fn str_step(len: u32, max: u32, esc: u8, utf8: u8, b: u8) -> Option<(u32, u8, u8)> {
    if utf8 & 0x0f > 0 {
        let ok = match utf8 >> 4 {
            1 => (0xa0..=0xbf).contains(&b),
            2 => (0x80..=0x9f).contains(&b),
            3 => (0x90..=0xbf).contains(&b),
            4 => (0x80..=0x8f).contains(&b),
            _ => (0x80..=0xbf).contains(&b),
        };
        return ok.then_some((len, esc, (utf8 & 0x0f) - 1));
    }
    match esc {
        1 if b"\"\\/bfnrt".contains(&b) => return Some((len, 0, 0)),
        1 if b == b'u' => return Some((len, 2, 0)),
        2..=5 if b.is_ascii_hexdigit() => {
            return Some((len, if esc == 5 { 0 } else { esc + 1 }, 0));
        }
        1..=5 => return None,
        _ => {}
    }
    if b < 0x20 || len >= max {
        return None;
    }
    let (esc, utf8) = match b {
        b'\\' => (1, 0),
        0x20..=0x7f => (0, 0),
        0xc2..=0xdf => (0, 1),
        0xe0 => (0, 0x12),
        0xed => (0, 0x22),
        0xe1..=0xef => (0, 2),
        0xf0 => (0, 0x33),
        0xf1..=0xf3 => (0, 3),
        0xf4 => (0, 0x43),
        _ => return None,
    };
    Some((len + 1, esc, utf8))
}

/// Number phases: 0 start, 1 after `-`, 2 a leading `0`, 3 integer digits, 4 after `.`,
/// 5 fraction digits, 6 after `e`, 7 after the exponent sign, 8 exponent digits.
fn num_step(phase: u8, int: bool, b: u8) -> Option<u8> {
    Some(match (phase, b) {
        (0, b'-') => 1,
        (0 | 1, b'0') => 2,
        (0 | 1, b'1'..=b'9') | (3, b'0'..=b'9') => 3,
        (2 | 3, b'.') if !int => 4,
        (2 | 3 | 5, b'e' | b'E') if !int => 6,
        (4 | 5, b'0'..=b'9') => 5,
        (6, b'+' | b'-') => 7,
        (6..=8, b'0'..=b'9') => 8,
        _ => return None,
    })
}

fn num_complete(phase: u8) -> bool {
    matches!(phase, 2 | 3 | 5 | 8)
}
