//! Video support for the desktop app, and the `dither-video` CLI.
//!
//! Everything here works by shelling out to the system `ffmpeg` and
//! `ffprobe` binaries (`std::process::Command`) rather than linking
//! ffmpeg as a library -- so this adds **no native build dependency**;
//! it only needs those two tools installed and on `PATH` at run time
//! (`brew install ffmpeg` on macOS). Nothing in the graph engine or the
//! rest of the app depends on ffmpeg being present -- it's only touched
//! when the user actually loads or renders a video.

use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use dither_core::Buffer;

/// A loaded video's extracted frames plus the metadata needed to
/// reassemble them. `work` is a scratch directory that owns the
/// extracted PNG frames; call `cleanup` when done with the session.
pub struct VideoSession {
    /// Scratch directory root (holds the extracted `in/` frames; the
    /// app writes processed `out/` frames here too during render).
    pub work: PathBuf,
    /// Extracted source frames, sorted in playback order.
    pub frames: Vec<PathBuf>,
    /// The source frame rate as ffmpeg's raw fraction string
    /// (e.g. "30000/1001"), passed straight back to `-framerate`.
    pub fps: String,
}

/// Where to run `tool` (ffmpeg / ffprobe) from: a copy bundled next to the
/// app's executable (or in the .app's Resources), `DITHER_FFMPEG_DIR`,
/// the usual Homebrew locations, and finally the PATH. Bundling means the
/// app works without anything installed; the Homebrew fallbacks make it
/// work when launched from Finder (which doesn't see your shell PATH).
pub fn tool_path(tool: &str) -> PathBuf {
    static CACHE: OnceLock<Mutex<std::collections::HashMap<String, PathBuf>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    if let Some(p) = cache.lock().ok().and_then(|c| c.get(tool).cloned()) {
        return p;
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    let file = if cfg!(windows) { format!("{tool}.exe") } else { tool.to_owned() };
    if let Some(dir) = std::env::var_os("DITHER_FFMPEG_DIR") {
        candidates.push(PathBuf::from(dir).join(&file));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(&file));
            candidates.push(dir.join("../Resources").join(&file));
            // `cargo run` / target/release: a `vendor/` folder in the project.
            candidates.push(dir.join("../../vendor").join(&file));
        }
    }
    if cfg!(target_os = "macos") {
        candidates.push(PathBuf::from("/opt/homebrew/bin").join(&file));
        candidates.push(PathBuf::from("/usr/local/bin").join(&file));
    }
    let found = candidates.into_iter().find(|p| p.is_file()).unwrap_or_else(|| PathBuf::from(&file));
    // A downloaded ffmpeg carries macOS's "quarantine" flag (and often no
    // signature), so Gatekeeper asks for permission every time it runs.
    // Clear the flag and ad-hoc sign our bundled/vendor copy once.
    // Homebrew's copies are left alone.
    let s = found.to_string_lossy();
    if cfg!(target_os = "macos") && found.is_file() && !s.starts_with("/opt/homebrew") && !s.starts_with("/usr/local") {
        let _ = Command::new("/usr/bin/xattr").args(["-d", "com.apple.quarantine"]).arg(&found).output();
        let signed = Command::new("/usr/bin/codesign")
            .args(["-v"])
            .arg(&found)
            .output()
            .map(|o| o.status.success())
            .unwrap_or(true);
        if !signed {
            let _ = Command::new("/usr/bin/codesign").args(["--force", "-s", "-"]).arg(&found).output();
        }
    }
    if let Ok(mut c) = cache.lock() {
        c.insert(tool.to_owned(), found.clone());
    }
    found
}

/// A `Command` for ffmpeg / ffprobe. On Windows it's started without a
/// console window (otherwise one flashes up for every call).
pub fn tool_cmd(tool: &str) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(tool_path(tool));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

/// ffmpeg input arguments for a live camera on this OS. `device` is what
/// the device list returned (an AVFoundation index on macOS, a DirectShow
/// name on Windows, a /dev/video path on Linux); a bare number picks the
/// N-th camera everywhere.
fn capture_input_args(device: &str, rate: &str) -> Vec<String> {
    let v = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<String>>();
    if cfg!(target_os = "macos") {
        v(&["-f", "avfoundation", "-framerate", rate, "-i", &format!("{device}:none")])
    } else if cfg!(windows) {
        let name = match device.parse::<usize>() {
            Ok(i) => list_capture_devices().get(i).map(|d| d.0.clone()).unwrap_or_else(|| device.to_owned()),
            Err(_) => device.to_owned(),
        };
        v(&["-f", "dshow", "-framerate", rate, "-i", &format!("video={name}")])
    } else {
        let path = match device.parse::<usize>() {
            Ok(i) => format!("/dev/video{i}"),
            Err(_) => device.to_owned(),
        };
        v(&["-f", "v4l2", "-framerate", rate, "-i", &path])
    }
}

/// The "one output frame per input frame" option: `-fps_mode` (ffmpeg 5.1+;
/// the old `-vsync` was removed in recent builds). Very old ffmpegs only
/// know `-vsync`, which also accepts the value "passthrough".
pub fn passthrough_flag() -> &'static str {
    static FLAG: OnceLock<&'static str> = OnceLock::new();
    FLAG.get_or_init(|| {
        let help = tool_cmd("ffmpeg")
            .args(["-hide_banner", "-h", "long"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        if help.contains("-vsync") && !help.contains("-fps_mode") {
            "-vsync"
        } else {
            "-fps_mode"
        }
    })
}

/// Check that `ffmpeg` and `ffprobe` are runnable, with a clear message
/// pointing at how to install them if not.
pub fn ensure_tools() -> Result<(), String> {
    // Only probe once per run once both tools have worked.
    static OK: OnceLock<()> = OnceLock::new();
    if OK.get().is_some() {
        return Ok(());
    }
    for tool in ["ffmpeg", "ffprobe"] {
        tool_cmd(tool)
            .arg("-version")
            .output()
            .map_err(|_| {
                format!("`{tool}` wasn't found. Put ffmpeg/ffprobe in the project's `vendor/` folder (bundled into the app by scripts/make_mac_app.sh), or install it (`brew install ffmpeg`).")
            })?;
    }
    let _ = OK.set(());
    Ok(())
}

/// Split `input` into PNG frames in a fresh scratch directory and read
/// its frame rate. The returned `VideoSession` owns the scratch dir.
pub fn load(input: &Path) -> Result<VideoSession, String> {
    ensure_tools()?;

    // Unique scratch dir per load; a nanosecond timestamp keeps repeated
    // loads in one session from colliding.
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let work = std::env::temp_dir().join(format!("dither_video_{}_{}", std::process::id(), stamp));
    let in_dir = work.join("in");
    std::fs::create_dir_all(&in_dir).map_err(|e| format!("creating scratch directory: {e}"))?;

    run_ffmpeg(&[
        "-y",
        "-i",
        &input.to_string_lossy(),
        // Passthrough: exactly one PNG per decoded frame, no duplication
        // or dropping. Without this ffmpeg can resample to a default rate,
        // which is one way the re-encoded video ends up wrong-speed.
        passthrough_flag(),
        "passthrough",
        "-compression_level",
        "1",
        &in_dir.join("frame_%06d.png").to_string_lossy(),
    ])?;

    let mut frames: Vec<PathBuf> = std::fs::read_dir(&in_dir)
        .map_err(|e| format!("reading extracted frames: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "png").unwrap_or(false))
        .collect();
    frames.sort();

    if frames.is_empty() {
        let _ = std::fs::remove_dir_all(&work);
        return Err("ffmpeg produced no frames -- is this a valid video file?".to_owned());
    }

    let fps = probe_frame_rate(input).unwrap_or_else(|| "30".to_owned());
    Ok(VideoSession { work, frames, fps })
}

/// A video being split into frames on a background thread. Poll it each
/// UI frame; `progress`/`total` drive a progress bar.
pub struct VideoLoad {
    pub input: PathBuf,
    /// Scratch dir the frames are being written to (frame_000001.png ...).
    pub work: PathBuf,
    /// Frames written so far, and the expected count (0 = unknown).
    pub progress: Arc<AtomicUsize>,
    pub total: usize,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<Result<VideoSession, String>>>,
}

impl VideoLoad {
    /// 0..1 (0 when the frame count is unknown).
    pub fn fraction(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.progress.load(Ordering::Relaxed) as f32 / self.total as f32).min(1.0)
        }
    }

    /// The finished result, once the thread is done.
    pub fn poll(&mut self) -> Option<Result<VideoSession, String>> {
        if !self.handle.as_ref().is_some_and(|h| h.is_finished()) {
            return None;
        }
        let h = self.handle.take()?;
        Some(h.join().unwrap_or_else(|_| Err("the video loader crashed".to_owned())))
    }

    /// Stop extracting and delete the partial frames.
    pub fn cancel(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Path of the first extracted frame, if it's fully written yet.
    pub fn first_frame(&self) -> Option<PathBuf> {
        if self.progress.load(Ordering::Relaxed) >= 2 {
            Some(self.work.join("in").join("frame_000001.png"))
        } else {
            None
        }
    }
}

/// Start splitting `input` into PNG frames in the background (see
/// `VideoLoad`). Same result as `load`, without freezing the app.
/// Width and height of the first video stream.
pub fn probe_size(input: &Path) -> Option<(u32, u32)> {
    let w = probe_entry(input, "stream=width")?.parse().ok()?;
    let h = probe_entry(input, "stream=height")?.parse().ok()?;
    Some((w, h))
}

/// Extract a video's frames in the background. `proxy` > 1 extracts them at
/// 1/proxy size for faster editing (the final render decodes the original).
pub fn start_load(input: &Path, proxy: u32) -> Result<VideoLoad, String> {
    ensure_tools()?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let work = std::env::temp_dir().join(format!("dither_video_{}_{}", std::process::id(), stamp));
    let in_dir = work.join("in");
    std::fs::create_dir_all(&in_dir).map_err(|e| format!("creating scratch directory: {e}"))?;
    let fps = probe_frame_rate(input).unwrap_or_else(|| "30".to_owned());
    // Expected frame count: the stream's own count, else duration x fps.
    let total = probe_entry(input, "stream=nb_frames")
        .and_then(|n| n.parse::<usize>().ok())
        .or_else(|| {
            let d = probe_entry(input, "stream=duration").and_then(|d| d.parse::<f64>().ok())?;
            Some((d * fps_value(&fps)).round() as usize)
        })
        .unwrap_or(0);
    let progress = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let (p2, c2, w2, input2) = (progress.clone(), cancel.clone(), work.clone(), input.to_path_buf());
    let handle = std::thread::spawn(move || -> Result<VideoSession, String> {
        let in_dir = w2.join("in");
        let mut child = tool_cmd("ffmpeg")
            .args(["-nostats", "-v", "error", "-y", "-i"])
            .arg(&input2)
            .args(if proxy > 1 { vec!["-vf".to_owned(), format!("scale=iw/{proxy}:-2")] } else { Vec::new() })
            .args([passthrough_flag(), "passthrough", "-compression_level", "1", "-progress", "pipe:1"])
            .arg(in_dir.join("frame_%06d.png"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("starting ffmpeg: {e}"))?;
        // Errors go to stderr; drain it on a side thread so it can't block.
        let mut err_pipe = child.stderr.take();
        let err_thread = std::thread::spawn(move || {
            let mut s = String::new();
            if let Some(e) = err_pipe.as_mut() {
                let _ = e.read_to_string(&mut s);
            }
            s
        });
        if let Some(out) = child.stdout.take() {
            use std::io::BufRead;
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                if let Some(n) = line.strip_prefix("frame=") {
                    if let Ok(n) = n.trim().parse::<usize>() {
                        p2.store(n, Ordering::Relaxed);
                    }
                }
                if c2.load(Ordering::Relaxed) {
                    let _ = child.kill();
                    break;
                }
            }
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        let err_text = err_thread.join().unwrap_or_default();
        if c2.load(Ordering::Relaxed) {
            let _ = std::fs::remove_dir_all(&w2);
            return Err("Video load cancelled.".to_owned());
        }
        if !status.success() {
            let _ = std::fs::remove_dir_all(&w2);
            return Err(format!("ffmpeg couldn't read the video: {}", err_text.trim()));
        }
        let mut frames: Vec<PathBuf> = std::fs::read_dir(&in_dir)
            .map_err(|e| format!("reading extracted frames: {e}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "png").unwrap_or(false))
            .collect();
        frames.sort();
        if frames.is_empty() {
            let _ = std::fs::remove_dir_all(&w2);
            return Err("ffmpeg produced no frames -- is this a valid video file?".to_owned());
        }
        p2.store(frames.len(), Ordering::Relaxed);
        Ok(VideoSession { work: w2, frames, fps })
    });
    Ok(VideoLoad {
        input: input.to_path_buf(),
        work,
        progress,
        total,
        cancel,
        handle: Some(handle),
    })
}

/// Read the video's frame rate as ffmpeg's raw fraction string. Prefers
/// `avg_frame_rate` (actual frames-over-duration, the correct rate to
/// re-encode at) and falls back to `r_frame_rate` -- using `r_frame_rate`
/// alone can report double the real rate on some files, which is another
/// cause of wrong-speed exports.
pub fn probe_frame_rate(input: &Path) -> Option<String> {
    for entry in ["stream=avg_frame_rate", "stream=r_frame_rate"] {
        if let Some(rate) = probe_entry(input, entry) {
            return Some(rate);
        }
    }
    None
}

fn probe_entry(input: &Path, entry: &str) -> Option<String> {
    let output = tool_cmd("ffprobe")
        .args(["-v", "0", "-of", "csv=p=0", "-select_streams", "v:0", "-show_entries", entry])
        .arg(input)
        .output()
        .ok()?;
    // ffprobe's csv writer can append a trailing comma (an empty second
    // field), so the raw line comes back like "24/1," -- which ffmpeg
    // then rejects as a framerate. Take just the first CSV field and
    // strip any stray commas/whitespace so we pass a clean "24/1".
    let raw = String::from_utf8_lossy(&output.stdout);
    let s = raw
        .lines()
        .next()
        .unwrap_or("")
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();
    if s.is_empty() || s == "0/0" {
        None
    } else {
        Some(s)
    }
}

/// Delete a session's scratch directory.
pub fn cleanup(work: &Path) {
    let _ = std::fs::remove_dir_all(work);
}

fn run_ffmpeg(args: &[&str]) -> Result<(), String> {
    let status = tool_cmd("ffmpeg")
        .args(args)
        .status()
        .map_err(|e| format!("running ffmpeg: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("ffmpeg exited with {status}"))
    }
}

/// Decode the audio track of any audio or video file to mono `f32`
/// samples at `sample_rate` Hz (ffmpeg does the decoding/resampling).
pub fn decode_audio_mono(input: &Path, sample_rate: u32) -> Result<Vec<f32>, String> {
    ensure_tools()?;
    let out = tool_cmd("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(input)
        .args(["-vn", "-ac", "1", "-ar", &sample_rate.to_string(), "-f", "f32le", "-"])
        .output()
        .map_err(|e| format!("running ffmpeg: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffmpeg couldn't decode audio: {}", err.lines().last().unwrap_or("unknown error")));
    }
    let samples: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if samples.is_empty() {
        return Err("no audio found in that file".to_owned());
    }
    Ok(samples)
}

/// Seconds of footage in a session: frame count / frame rate.
pub fn session_duration_secs(session: &VideoSession) -> f32 {
    let fps = match session.fps.split_once('/') {
        Some((n, d)) => n.trim().parse::<f32>().unwrap_or(30.0) / d.trim().parse::<f32>().unwrap_or(1.0).max(1e-6),
        None => session.fps.trim().parse::<f32>().unwrap_or(30.0),
    };
    session.frames.len() as f32 / fps.max(1e-3)
}

// ---------------------------------------------------------------------
// Streaming render I/O: raw frames piped straight between ffmpeg and the
// graph -- no per-frame PNG files written or read -- plus the Mac's
// hardware H.264 encoder when it's available.
// ---------------------------------------------------------------------

/// Whether Apple's hardware H.264 encoder (VideoToolbox) actually works
/// here. Checked once per run with a tiny test encode, so a machine or
/// ffmpeg build without it quietly falls back to software x264.
pub fn hardware_encoder_available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        tool_cmd("ffmpeg")
            .args([
                "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1", "-c:v", "h264_videotoolbox",
                "-b:v", "1M", "-f", "null", "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

/// Human-readable name of the encoder renders will use.
pub fn encoder_label() -> &'static str {
    if hardware_encoder_available() {
        "hardware (VideoToolbox)"
    } else {
        "software (x264)"
    }
}

pub fn fps_value(fps: &str) -> f64 {
    match fps.split_once('/') {
        Some((n, d)) => n.trim().parse::<f64>().unwrap_or(30.0) / d.trim().parse::<f64>().unwrap_or(1.0).max(1e-6),
        None => fps.trim().parse::<f64>().unwrap_or(30.0),
    }
}

/// Reads decoded frames of a video one at a time as raw RGBA from an
/// ffmpeg process -- no PNG extraction/decoding per frame.
pub struct FrameDecoder {
    child: Child,
    reader: BufReader<ChildStdout>,
    width: u32,
    height: u32,
}

impl FrameDecoder {
    /// Start decoding `input`, whose frames are `width x height` (the
    /// size of the session's extracted frames). `-vsync 0` matches the
    /// extraction, so frame N here is frame N of the scrub timeline.
    pub fn start(input: &Path, width: u32, height: u32) -> Result<Self, String> {
        ensure_tools()?;
        let mut child = tool_cmd("ffmpeg")
            .args(["-nostats", "-v", "error", "-i"])
            .arg(input)
            .args([passthrough_flag(), "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("starting ffmpeg decoder: {e}"))?;
        let stdout = child.stdout.take().ok_or("ffmpeg decoder has no output")?;
        Ok(Self {
            child,
            reader: BufReader::with_capacity(1 << 20, stdout),
            width,
            height,
        })
    }

    /// The next frame, or `None` once the video has ended.
    pub fn next_frame(&mut self) -> Result<Option<Buffer>, String> {
        let mut pixels = vec![0u8; self.width as usize * self.height as usize * 4];
        match self.reader.read_exact(&mut pixels) {
            Ok(()) => Ok(Some(Buffer {
                width: self.width,
                height: self.height,
                pixels,
            })),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(format!("reading decoded frame: {e}")),
        }
    }
}

impl Drop for FrameDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Streams finished RGBA frames into an ffmpeg encoder. Frames are handed
/// to a background thread through a small queue, so encoding overlaps
/// with rendering the next frames instead of waiting on disk.
pub struct FrameEncoder {
    tx: Option<SyncSender<Vec<u8>>>,
    handle: Option<JoinHandle<Result<(), String>>>,
    width: u32,
    height: u32,
}

impl FrameEncoder {
    /// Start encoding `width x height` frames to `output` (MP4/H.264).
    /// `in_fps` is the rate the frames represent; `out_fps` the file's rate
    /// (they differ when the Output fps override is set -- ffmpeg then
    /// drops/duplicates frames, keeping the duration). `audio`, if given,
    /// is muxed in as the soundtrack (trimmed to the shorter stream).
    pub fn start(
        width: u32,
        height: u32,
        in_fps: &str,
        out_fps: &str,
        audio: Option<&Path>,
        audio_offset: f32,
        output: &Path,
    ) -> Result<Self, String> {
        ensure_tools()?;
        let mut args: Vec<String> = vec![
            "-y".into(),
            "-nostats".into(),
            "-v".into(),
            "error".into(),
            "-f".into(),
            "rawvideo".into(),
            "-pix_fmt".into(),
            "rgba".into(),
            "-s".into(),
            format!("{width}x{height}"),
            "-framerate".into(),
            in_fps.into(),
            "-i".into(),
            "-".into(),
        ];
        let ext = output
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        // GIF / PNG sequences carry no audio.
        let audio = if ext == "gif" || ext == "png" { None } else { audio };
        if let Some(a) = audio {
            if audio_offset > 0.0 {
                args.extend(["-ss".into(), format!("{audio_offset:.3}")]);
            }
            args.extend([
                "-i".into(),
                a.to_string_lossy().into_owned(),
                "-map".into(),
                "0:v:0".into(),
                // Optional (`?`) so a silent source still encodes.
                "-map".into(),
                "1:a:0?".into(),
                "-c:a".into(),
                "aac".into(),
                "-shortest".into(),
            ]);
        }
        if ext == "mov" || ext == "gif" || ext == "png" {
            match ext.as_str() {
                // ProRes 4444 keeps full colour and the alpha channel.
                "mov" => args.extend([
                    "-c:v".into(),
                    "prores_ks".into(),
                    "-profile:v".into(),
                    "4444".into(),
                    "-pix_fmt".into(),
                    "yuva444p10le".into(),
                    "-r".into(),
                    out_fps.into(),
                    output.to_string_lossy().into_owned(),
                ]),
                // One optimised palette for the whole clip, no extra
                // dithering (the art is already dithered).
                "gif" => args.extend([
                    "-vf".into(),
                    format!("fps={out_fps},split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none"),
                    "-loop".into(),
                    "0".into(),
                    output.to_string_lossy().into_owned(),
                ]),
                // PNG sequence: <name>_00000.png, <name>_00001.png, ...
                _ => {
                    let stem = output.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "frame".into());
                    let pattern = output.with_file_name(format!("{stem}_%05d.png"));
                    args.extend([
                        "-c:v".into(),
                        "png".into(),
                        "-start_number".into(),
                        "0".into(),
                        pattern.to_string_lossy().into_owned(),
                    ]);
                }
            }
        } else {
        // H.264 in yuv420p needs even dimensions: pad odd sizes by a pixel.
        args.extend(["-vf".into(), "pad=ceil(iw/2)*2:ceil(ih/2)*2".into()]);
        if hardware_encoder_available() {
            // Dithered footage is very high-detail, so give the hardware
            // encoder a generous bitrate (~0.5 bit per pixel per frame).
            let bits = (width as f64 * height as f64 * fps_value(out_fps) * 0.5).clamp(4e6, 150e6) as u64;
            args.extend([
                "-c:v".into(),
                "h264_videotoolbox".into(),
                "-b:v".into(),
                bits.to_string(),
                "-allow_sw".into(),
                "1".into(),
            ]);
        } else {
            args.extend(["-c:v".into(), "libx264".into(), "-preset".into(), "veryfast".into(), "-crf".into(), "18".into()]);
        }
        args.extend([
            "-pix_fmt".into(),
            "yuv420p".into(),
            // Pin the output rate explicitly (also how the fps override
            // takes effect).
            "-r".into(),
            out_fps.into(),
            output.to_string_lossy().into_owned(),
        ]);
        }

        let mut child = tool_cmd("ffmpeg")
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .map_err(|e| format!("starting ffmpeg encoder: {e}"))?;
        let mut stdin = child.stdin.take().ok_or("ffmpeg encoder has no input")?;
        let (tx, rx) = sync_channel::<Vec<u8>>(4);
        let handle = std::thread::spawn(move || {
            let mut write_error = None;
            for frame in rx {
                if let Err(e) = stdin.write_all(&frame) {
                    write_error = Some(e.to_string());
                    break;
                }
            }
            drop(stdin); // end of input: ffmpeg finalizes the file
            let status = child.wait().map_err(|e| format!("waiting for ffmpeg: {e}"))?;
            match (status.success(), write_error) {
                (true, None) => Ok(()),
                (_, Some(e)) => Err(format!("ffmpeg stopped accepting frames ({e}) -- see the terminal for its message")),
                (false, None) => Err(format!("ffmpeg exited with {status}")),
            }
        });
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            width,
            height,
        })
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Queue one frame (RGBA, `width * height * 4` bytes). Blocks only if
    /// the encoder has fallen 4 frames behind.
    pub fn push(&self, rgba: Vec<u8>) -> Result<(), ()> {
        match &self.tx {
            Some(tx) => tx.send(rgba).map_err(|_| ()),
            None => Err(()),
        }
    }

    /// No more frames. Returns the background thread, which finishes once
    /// ffmpeg has written the file (join it for the result).
    pub fn finish(mut self) -> JoinHandle<Result<(), String>> {
        drop(self.tx.take());
        self.handle
            .take()
            .unwrap_or_else(|| std::thread::spawn(|| Err("encoder already finished".to_owned())))
    }
}

/// Live camera / screen capture through ffmpeg's AVFoundation input
/// (macOS). A supervisor thread runs ffmpeg and keeps the newest frame;
/// if ffmpeg quits before delivering a frame (unsupported frame rate,
/// pixel format, permission...) it retries with other common frame rates
/// and records ffmpeg's error message for the UI. Dropping it stops ffmpeg.
pub struct LiveCapture {
    latest: Arc<Mutex<Option<Arc<Buffer>>>>,
    gen: Arc<AtomicU64>,
    error: Arc<Mutex<Option<String>>>,
    child: Arc<Mutex<Option<Child>>>,
    stop: Arc<AtomicBool>,
}

impl LiveCapture {
    /// `device` is an AVFoundation video device index ("0") or name
    /// ("Capture screen 0"); frames are scaled to `width x height`.
    pub fn start(device: &str, width: u32, height: u32, fps: u32) -> Result<Self, String> {
        ensure_tools()?;
        let (w, h) = (width.max(16), height.max(16));
        let latest: Arc<Mutex<Option<Arc<Buffer>>>> = Arc::new(Mutex::new(None));
        let gen = Arc::new(AtomicU64::new(0));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let child_slot: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (l2, g2, e2, c2, s2) = (latest.clone(), gen.clone(), error.clone(), child_slot.clone(), stop.clone());
        let device = device.to_owned();
        // Cameras are picky about the exact rate ("30" vs "30.000030" vs
        // "29.97"); try the requested one first, then the usual suspects.
        let mut rates: Vec<String> = vec![fps.max(1).to_string(), "30.000030".into(), "29.970030".into(), "15".into(), "60".into(), "25".into()];
        rates.dedup();
        std::thread::spawn(move || {
            let mut last_err = String::new();
            for rate in rates {
                if s2.load(Ordering::Relaxed) {
                    return;
                }
                let spawned = tool_cmd("ffmpeg")
                    .args(["-nostats", "-hide_banner", "-v", "error"])
                    .args(capture_input_args(&device, &rate))
                    .args(["-vf", &format!("scale={w}:{h}"), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn();
                let mut child = match spawned {
                    Ok(c) => c,
                    Err(e) => {
                        last_err = format!("starting ffmpeg: {e}");
                        break;
                    }
                };
                let mut out = child.stdout.take();
                let mut err_pipe = child.stderr.take();
                let err_thread = std::thread::spawn(move || {
                    let mut text = String::new();
                    if let Some(e) = err_pipe.as_mut() {
                        let _ = e.read_to_string(&mut text);
                    }
                    text
                });
                if let Ok(mut slot) = c2.lock() {
                    *slot = Some(child);
                }
                let mut got = 0u64;
                if let Some(out) = out.as_mut() {
                    let mut raw = vec![0u8; (w * h * 4) as usize];
                    while out.read_exact(&mut raw).is_ok() {
                        let mut b = Buffer::new(w, h);
                        b.pixels.copy_from_slice(&raw);
                        if let Ok(mut slot) = l2.lock() {
                            *slot = Some(Arc::new(b));
                        }
                        g2.fetch_add(1, Ordering::Relaxed);
                        got += 1;
                        if got == 1 {
                            if let Ok(mut e) = e2.lock() {
                                *e = None;
                            }
                        }
                    }
                }
                if let Ok(mut slot) = c2.lock() {
                    if let Some(mut c) = slot.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
                let text = err_thread.join().unwrap_or_default();
                if got > 0 || s2.load(Ordering::Relaxed) {
                    return; // it worked (and then stopped), or we were told to stop
                }
                last_err = text.trim().to_owned();
            }
            let msg = if last_err.is_empty() {
                "the camera/screen produced no picture".to_owned()
            } else {
                last_err
            };
            let hint = if msg.to_lowercase().contains("not authorized") || msg.to_lowercase().contains("permission") || msg.is_empty() {
                " -- allow camera / screen recording for this app (or Terminal, if you started it from there) in System Settings > Privacy & Security."
            } else {
                ""
            };
            if let Ok(mut e) = e2.lock() {
                *e = Some(format!("{msg}{hint}"));
            }
        });
        Ok(Self { latest, gen, error, child: child_slot, stop })
    }

    pub fn latest(&self) -> Option<Arc<Buffer>> {
        self.latest.lock().ok().and_then(|s| s.clone())
    }

    pub fn generation(&self) -> u64 {
        self.gen.load(Ordering::Relaxed)
    }

    /// Why capture failed, if it did (ffmpeg's own message).
    pub fn error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|e| e.clone())
    }
}

impl Drop for LiveCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Ok(mut slot) = self.child.lock() {
            if let Some(mut c) = slot.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}

/// Camera devices as (id, display name): AVFoundation ("0", "FaceTime HD
/// Camera") on macOS, DirectShow names on Windows, /dev/video* on Linux.
pub fn list_capture_devices() -> Vec<(String, String)> {
    if cfg!(target_os = "linux") {
        let mut v: Vec<(String, String)> = std::fs::read_dir("/dev")
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("video")))
                    .map(|p| (p.display().to_string(), p.display().to_string()))
                    .collect()
            })
            .unwrap_or_default();
        v.sort();
        return v;
    }
    let args: &[&str] = if cfg!(windows) {
        &["-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    } else {
        &["-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    };
    let Ok(out) = tool_cmd("ffmpeg").args(args).output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stderr);
    let mut devices = Vec::new();
    if cfg!(windows) {
        // [dshow @ ...] "Integrated Camera" (video)
        for line in text.lines() {
            if !line.contains("(video)") {
                continue;
            }
            if let (Some(a), Some(b)) = (line.find('"'), line.rfind('"')) {
                if b > a {
                    let name = line[a + 1..b].to_owned();
                    devices.push((name.clone(), name));
                }
            }
        }
        return devices;
    }
    let mut in_video = false;
    for line in text.lines() {
        if line.contains("video devices") {
            in_video = true;
            continue;
        }
        if line.contains("audio devices") {
            break;
        }
        if !in_video {
            continue;
        }
        // "... [0] FaceTime HD Camera"
        if let Some(close) = line.rfind("] ") {
            let before = &line[..close];
            if let Some(open) = before.rfind('[') {
                let idx = &before[open + 1..];
                if idx.chars().all(|c| c.is_ascii_digit()) && !idx.is_empty() {
                    devices.push((idx.to_owned(), line[close + 2..].trim().to_owned()));
                }
            }
        }
    }
    devices
}

/// Codec Round-trip node: encode one frame with a real codec at low quality
/// and decode it again (registered with `dither_graph::set_codec_hook`).
/// p: codec (0 H.264, 1 HEVC, 2 MPEG-2, 3 MPEG-4 Part 2, 4 MJPEG, 5 VP8),
/// damage (0..1), downscale (1..4), 4:2:0 colour (0/1).
pub fn codec_roundtrip(buf: &Buffer, p: &[f32; 8]) -> Result<Buffer, String> {
    static N: AtomicU64 = AtomicU64::new(0);
    ensure_tools()?;
    let (w, h) = (buf.width, buf.height);
    let down = p[2].round().clamp(1.0, 4.0) as u32;
    // Even sizes: 4:2:0 needs them.
    let ew = ((w / down).max(16) + 1) & !1;
    let eh = ((h / down).max(16) + 1) & !1;
    let loss = p[1].clamp(0.0, 1.0);
    let lerp = |a: f32, b: f32| (a + (b - a) * loss).round() as i32;
    let sub = p[3] > 0.5;
    let codec = p[0].round() as i32;
    let (enc, mut args, pix): (&str, Vec<String>, &str) = match codec {
        1 => ("libx265", vec!["-crf".into(), lerp(22.0, 51.0).to_string(), "-x265-params".into(), "log-level=error".into()], if sub { "yuv420p" } else { "yuv444p" }),
        2 => ("mpeg2video", vec!["-q:v".into(), lerp(2.0, 31.0).to_string()], if sub { "yuv420p" } else { "yuv422p" }),
        3 => ("mpeg4", vec!["-q:v".into(), lerp(2.0, 31.0).to_string()], "yuv420p"),
        4 => ("mjpeg", vec!["-q:v".into(), lerp(2.0, 31.0).to_string()], if sub { "yuvj420p" } else { "yuvj444p" }),
        5 => {
            let kbps = ((ew * eh) as f32 / 1000.0 * (1.0 - loss * 0.97)).max(8.0) as i32;
            ("libvpx", vec!["-b:v".into(), format!("{kbps}k"), "-deadline".into(), "realtime".into()], "yuv420p")
        }
        _ => ("libx264", vec!["-crf".into(), lerp(18.0, 51.0).to_string(), "-preset".into(), "veryfast".into()], if sub { "yuv420p" } else { "yuv444p" }),
    };
    let file = std::env::temp_dir().join(format!("dither_codec_{}_{}.mkv", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let mut cmd = tool_cmd("ffmpeg");
    cmd.args(["-y", "-hide_banner", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-i", "-"])
        .args(["-frames:v", "1", "-vf", &format!("scale={ew}:{eh}:flags=area"), "-c:v", enc])
        .args(args.drain(..))
        .args(["-pix_fmt", pix])
        .arg(&file)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("starting ffmpeg: {e}"))?;
    if let Some(mut si) = child.stdin.take() {
        si.write_all(&buf.pixels).map_err(|e| format!("sending the frame to ffmpeg: {e}"))?;
    }
    let enc_out = child.wait_with_output().map_err(|e| e.to_string())?;
    if !enc_out.status.success() {
        let _ = std::fs::remove_file(&file);
        let msg = String::from_utf8_lossy(&enc_out.stderr);
        return Err(format!("{enc} encode failed (is it in your ffmpeg build?): {}", msg.lines().last().unwrap_or("")));
    }
    let dec = tool_cmd("ffmpeg")
        .args(["-hide_banner", "-v", "error", "-i"])
        .arg(&file)
        .args(["-frames:v", "1", "-vf", &format!("scale={w}:{h}:flags=neighbor"), "-f", "rawvideo", "-pix_fmt", "rgba", "-"])
        .stdin(Stdio::null())
        .output();
    let _ = std::fs::remove_file(&file);
    let dec = dec.map_err(|e| e.to_string())?;
    if dec.stdout.len() != (w * h * 4) as usize {
        return Err(format!("{enc}: decode failed: {}", String::from_utf8_lossy(&dec.stderr).lines().last().unwrap_or("")));
    }
    let mut out = Buffer::new(w, h);
    out.pixels = dec.stdout;
    // Keep the original transparency.
    for (o, s) in out.pixels.chunks_exact_mut(4).zip(buf.pixels.chunks_exact(4)) {
        o[3] = s[3];
    }
    Ok(out)
}
