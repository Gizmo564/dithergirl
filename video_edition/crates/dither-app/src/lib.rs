//! Library face of the desktop app, so headless tools (the
//! `dither-video` batch renderer) can reuse the exact same graph engine,
//! project format, and node-mapping the interactive editor uses, rather
//! than duplicating any of it. The `dither-app` binary (`main.rs`) is a
//! thin shell over `app::DitherApp`; everything of substance lives in
//! these modules.

pub mod app;
pub mod brand;
pub mod control;
pub mod gif_io;
pub mod gpu;
pub mod node_editor;
pub mod project;
pub mod video;
