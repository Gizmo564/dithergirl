# presets/

This folder is created automatically next to the running program (see
`presets_dir()` in `crates/dither-app/src/app.rs`) and populated with a
`.json` file per built-in preset the first time the app runs.

Each file is a standalone, human-readable description of one dithering
algorithm and its parameters -- not an image, not a graph (that comes
in Phase 4 of the planning doc). You can copy these files elsewhere,
rename them, or hand them to someone else; the app doesn't currently
read presets back in from here (v1 always regenerates the built-ins on
startup and skips any file that already exists), but the format is the
seed for the real graph-based preset system later.
