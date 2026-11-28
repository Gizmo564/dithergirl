//! External control: OSC (UDP port 9000) and MIDI (all input ports).
//! Every incoming value is stored under a key -- `osc:/address`,
//! `midi:cc:<channel>:<number>` or `midi:note:<channel>:<note>` -- as a
//! 0..1 number that Controller nodes read.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub const OSC_PORT: u16 = 9000;

type Values = Arc<Mutex<HashMap<String, f32>>>;
type Last = Arc<Mutex<Option<String>>>;

#[derive(Default)]
pub struct ControlHub {
    values: Values,
    last: Last,
    gen: Arc<AtomicU64>,
    started: bool,
    midi: Vec<midir::MidiInputConnection<()>>,
    /// Human-readable status ("OSC on UDP 9000, 2 MIDI ports").
    pub info: String,
}

fn record(values: &Values, last: &Last, gen: &AtomicU64, key: String, value: f32) {
    if let Ok(mut v) = values.lock() {
        v.insert(key.clone(), value);
    }
    if let Ok(mut l) = last.lock() {
        *l = Some(key);
    }
    gen.fetch_add(1, Ordering::Relaxed);
}

impl ControlHub {
    /// Start listening (once): OSC on UDP `OSC_PORT`, and every MIDI input.
    pub fn ensure_started(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        let mut info = Vec::new();
        match std::net::UdpSocket::bind(("0.0.0.0", OSC_PORT)) {
            Ok(sock) => {
                let (v, l, g) = (self.values.clone(), self.last.clone(), self.gen.clone());
                std::thread::spawn(move || {
                    let mut buf = [0u8; 4096];
                    while let Ok((n, _)) = sock.recv_from(&mut buf) {
                        for (addr, val) in parse_osc(&buf[..n]) {
                            record(&v, &l, &g, format!("osc:{addr}"), val);
                        }
                    }
                });
                info.push(format!("OSC on UDP {OSC_PORT}"));
            }
            Err(e) => info.push(format!("OSC unavailable ({e})")),
        }
        let count = midir::MidiInput::new("dither-probe").map(|m| m.ports().len()).unwrap_or(0);
        for i in 0..count {
            let Ok(input) = midir::MidiInput::new(&format!("dither-{i}")) else { continue };
            let ports = input.ports();
            let Some(port) = ports.get(i).cloned() else { continue };
            let (v, l, g) = (self.values.clone(), self.last.clone(), self.gen.clone());
            if let Ok(conn) = input.connect(
                &port,
                "dither-in",
                move |_stamp, msg, _| {
                    if let Some((key, val)) = parse_midi(msg) {
                        record(&v, &l, &g, key, val);
                    }
                },
                (),
            ) {
                self.midi.push(conn);
            }
        }
        info.push(format!("{} MIDI input(s)", self.midi.len()));
        self.info = info.join(", ");
    }

    pub fn value(&self, key: &str) -> f32 {
        self.values.lock().ok().and_then(|v| v.get(key).copied()).unwrap_or(0.0)
    }

    pub fn generation(&self) -> u64 {
        self.gen.load(Ordering::Relaxed)
    }

    pub fn last_key(&self) -> Option<String> {
        self.last.lock().ok().and_then(|l| l.clone())
    }
}

/// MIDI channel messages -> (key, 0..1 value).
fn parse_midi(msg: &[u8]) -> Option<(String, f32)> {
    let status = *msg.first()?;
    let ch = (status & 0x0F) + 1;
    match status & 0xF0 {
        0xB0 => Some((format!("midi:cc:{ch}:{}", msg.get(1)?), *msg.get(2)? as f32 / 127.0)),
        0x90 => {
            let vel = *msg.get(2)?;
            Some((format!("midi:note:{ch}:{}", msg.get(1)?), vel as f32 / 127.0))
        }
        0x80 => Some((format!("midi:note:{ch}:{}", msg.get(1)?), 0.0)),
        0xE0 => {
            let v = ((*msg.get(2)? as u16) << 7 | *msg.get(1)? as u16) as f32 / 16383.0;
            Some((format!("midi:pitch:{ch}"), v))
        }
        _ => None,
    }
}

fn osc_string(data: &[u8], pos: &mut usize) -> Option<String> {
    let start = *pos;
    let end = start + data.get(start..)?.iter().position(|&b| b == 0)?;
    let s = String::from_utf8_lossy(&data[start..end]).into_owned();
    *pos = (end + 4) & !3;
    Some(s)
}

/// OSC message or bundle -> (address, first numeric argument).
fn parse_osc(data: &[u8]) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    if data.starts_with(b"#bundle\0") {
        let mut pos = 16;
        while pos + 4 <= data.len() {
            let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
            pos += 4;
            if pos + size > data.len() {
                break;
            }
            out.extend(parse_osc(&data[pos..pos + size]));
            pos += size;
        }
        return out;
    }
    let mut pos = 0;
    let Some(addr) = osc_string(data, &mut pos) else { return out };
    let Some(tags) = osc_string(data, &mut pos) else { return out };
    for t in tags.chars().skip(1) {
        let bytes = |p: usize| data.get(p..p + 4).map(|b| [b[0], b[1], b[2], b[3]]);
        let val = match t {
            'f' => bytes(pos).map(|b| f32::from_be_bytes(b)),
            'i' => bytes(pos).map(|b| i32::from_be_bytes(b) as f32),
            'T' => Some(1.0),
            'F' => Some(0.0),
            _ => None,
        };
        if let Some(v) = val {
            out.push((addr, v));
            break;
        }
        if matches!(t, 'f' | 'i') {
            pos += 4;
        } else if t == 's' {
            if osc_string(data, &mut pos).is_none() {
                break;
            }
        } else {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_osc_float_and_midi_cc() {
        let mut msg = b"/fader1\0,f\0\0".to_vec();
        msg.extend_from_slice(&0.5f32.to_be_bytes());
        assert_eq!(parse_osc(&msg), vec![("/fader1".to_owned(), 0.5)]);
        assert_eq!(parse_midi(&[0xB0, 7, 127]), Some(("midi:cc:1:7".to_owned(), 1.0)));
    }
}
