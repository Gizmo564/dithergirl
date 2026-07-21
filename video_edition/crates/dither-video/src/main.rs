//! `dither-video`: apply a Dither node graph to every frame of a video.
//!
//! The workflow this exists for: build and tweak a graph in the desktop
//! app on a single still frame, "Save Project" to a `.ditherproj.json`,
//! then run this tool to apply that exact graph to an entire video --
//! frame by frame, automatically.
//!
//! How it works (and why it can't break the desktop app's build):
//!   1. It shells out to the system `ffmpeg` to split the input video
//!      into PNG frames, and to `ffprobe` to read the frame rate.
//!   2. It loads the saved project into the *same* headless graph engine
//!      the editor uses (`dither_app::node_editor::NodeEditorScreen`),
//!      and for each frame sets that frame as the graph's Image Input
//!      source and renders the active output at full resolution.
//!   3. It shells out to `ffmpeg` again to reassemble the processed
//!      frames (and copy the original audio) into the output video.
//!
//! Because it *shells out* to the ffmpeg binaries rather than linking
//! ffmpeg as a library, this crate adds no native build dependency. It
//! only needs `ffmpeg` and `ffprobe` to be installed and on `PATH` at
//! run time (`brew install ffmpeg` on macOS). The desktop app never
//! depends on this crate.

use std::path::{Path, PathBuf};
use std::process::Command;

use dither_app::node_editor::NodeEditorScreen;
use dither_core::Buffer;

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let project_path = args.next();
    let input_path = args.next();
    let output_path = args.next();

    let (Some(project_path), Some(input_path), Some(output_path)) =
        (project_path, input_path, output_path)
    else {
        return Err(usage());
    };

    let project_path = PathBuf::from(project_path);
    let input_path = PathBuf::from(input_path);
    let output_path = PathBuf::from(output_path);

    ensure_tool("ffmpeg")?;
    ensure_tool("ffprobe")?;

    // A unique scratch directory for this run's extracted / processed
    // frames, cleaned up at the end.
    let work = std::env::temp_dir().join(format!("dither_video_{}", std::process::id()));
    let in_frames = work.join("in");
    let out_frames = work.join("out");
    std::fs::create_dir_all(&in_frames).map_err(|e| format!("creating scratch dir: {e}"))?;
    std::fs::create_dir_all(&out_frames).map_err(|e| format!("creating scratch dir: {e}"))?;

    let fps = probe_frame_rate(&input_path).unwrap_or_else(|| {
        eprintln!("warning: couldn't read frame rate, defaulting to 30");
        "30".to_owned()
    });
    println!("frame rate: {fps}");

    println!("extracting frames...");
    run_ffmpeg(&[
        "-y",
        "-i",
        &input_path.to_string_lossy(),
        &in_frames.join("frame_%06d.png").to_string_lossy(),
    ])?;

    // Sorted list of extracted frames.
    let mut frames: Vec<PathBuf> = std::fs::read_dir(&in_frames)
        .map_err(|e| format!("reading extracted frames: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "png").unwrap_or(false))
        .collect();
    frames.sort();
    if frames.is_empty() {
        cleanup(&work);
        return Err("ffmpeg produced no frames -- is the input a valid video?".to_owned());
    }
    let total = frames.len();
    println!("{total} frames extracted");

    // Load the project once into the shared headless engine. The egui
    // context is never drawn to; it only exists because the shared render
    // path uploads a preview texture.
    let ctx = egui::Context::default();
    let mut editor = NodeEditorScreen::new();
    editor
        .load_project(&ctx, &project_path)
        .map_err(|e| format!("loading project: {e}"))?;

    println!("processing frames...");
    for (i, frame) in frames.iter().enumerate() {
        let img = image::open(frame).map_err(|e| format!("reading frame {}: {e}", frame.display()))?;
        let buffer = Buffer::from_dynamic_image(&img);
        editor.set_primary_source_image(buffer);

        let result = editor.render_full(&ctx).ok_or_else(|| {
            format!(
                "frame {} of {total} did not evaluate to an image -- open the project in the app \
                 and make sure a valid Image Output is set as the active preview.",
                i + 1
            )
        })?;

        let out_path = out_frames.join(format!("out_{:06}.png", i + 1));
        result
            .to_rgba_image()
            .save(&out_path)
            .map_err(|e| format!("writing processed frame: {e}"))?;

        if (i + 1) % 10 == 0 || i + 1 == total {
            println!("  {}/{total}", i + 1);
        }
    }

    println!("encoding output video...");
    // Reassemble the processed frames at the original frame rate, and
    // copy the source's audio track if it has one (`?` makes the audio
    // map optional so silent videos still work).
    run_ffmpeg(&[
        "-y",
        "-framerate",
        &fps,
        "-i",
        &out_frames.join("out_%06d.png").to_string_lossy(),
        "-i",
        &input_path.to_string_lossy(),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        &output_path.to_string_lossy(),
    ])?;

    cleanup(&work);
    println!("done -> {}", output_path.display());
    Ok(())
}

fn usage() -> String {
    "usage: dither-video <project.ditherproj.json> <input-video> <output-video>\n\n\
     Applies the saved node graph to every frame of the input video.\n\
     Requires ffmpeg and ffprobe on PATH (e.g. `brew install ffmpeg`)."
        .to_owned()
}

/// Verify an external tool is runnable, with a clear message if not.
fn ensure_tool(tool: &str) -> Result<(), String> {
    Command::new(tool)
        .arg("-version")
        .output()
        .map(|_| ())
        .map_err(|_| format!("`{tool}` not found on PATH -- install ffmpeg (e.g. `brew install ffmpeg`) and retry."))
}

/// Read the video's frame rate as ffmpeg's raw fraction string (e.g.
/// "30000/1001"), suitable to pass straight back to ffmpeg's `-framerate`.
fn probe_frame_rate(input: &Path) -> Option<String> {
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

fn cleanup(work: &Path) {
    let _ = std::fs::remove_dir_all(work);
}
