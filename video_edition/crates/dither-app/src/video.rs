//! Video support for the desktop app, and the `dither-video` CLI.
//!
//! Everything here works by shelling out to the system `ffmpeg` and
//! `ffprobe` binaries (`std::process::Command`) rather than linking
//! ffmpeg as a library -- so this adds **no native build dependency**;
//! it only needs those two tools installed and on `PATH` at run time
//! (`brew install ffmpeg` on macOS). Nothing in the graph engine or the
//! rest of the app depends on ffmpeg being present -- it's only touched
//! when the user actually loads or renders a video.

use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Check that `ffmpeg` and `ffprobe` are runnable, with a clear message
/// pointing at how to install them if not.
pub fn ensure_tools() -> Result<(), String> {
    for tool in ["ffmpeg", "ffprobe"] {
        Command::new(tool)
            .arg("-version")
            .output()
            .map_err(|_| {
                format!("`{tool}` was not found on your PATH. Install ffmpeg (on macOS: `brew install ffmpeg`) and try again.")
            })?;
    }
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

/// Reassemble the processed frames (named `out_%06d.png` inside
/// `processed_dir`) into `output` at `fps`, copying `audio_source`'s
/// audio track if it has one.
pub fn encode(processed_dir: &Path, fps: &str, audio_source: &Path, output: &Path) -> Result<(), String> {
    run_ffmpeg(&[
        "-y",
        "-framerate",
        fps,
        "-i",
        &processed_dir.join("out_%06d.png").to_string_lossy(),
        "-i",
        &audio_source.to_string_lossy(),
        "-map",
        "0:v:0",
        // Optional (`?`) so silent videos still encode.
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        &output.to_string_lossy(),
    ])
}

/// Read the video's frame rate as ffmpeg's raw fraction string.
pub fn probe_frame_rate(input: &Path) -> Option<String> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "0",
            "-of",
            "csv=p=0",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
        ])
        .arg(input)
        .output()
        .ok()?;
    let s = String::from_utf8_lossy(&output.stdout).trim().to_owned();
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
    let status = Command::new("ffmpeg")
        .args(args)
        .status()
        .map_err(|e| format!("running ffmpeg: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("ffmpeg exited with {status}"))
    }
}
