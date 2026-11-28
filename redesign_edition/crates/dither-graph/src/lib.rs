//! Headless node graph engine (Phase 2 of the planning doc).
//!
//! Deliberately has no UI dependency: `Graph` is just a data structure
//! plus an evaluator, built and driven entirely from code (see
//! `tests/presets_via_graph.rs` for graphs constructed exactly this
//! way). Phase 3 adds an `egui_node_editor`-based visual layer on top
//! of this crate without needing to change it.

pub mod gpu;
pub mod graph;
pub mod node;
pub mod value;

pub use gpu::GpuAccelerator;
pub use graph::{Graph, GraphError, InputRef, NodeId};
pub use node::{set_codec_hook, CodecFn, ConvertKind, MoshCapture, NodeError, NodeKind};
pub use value::{ImageRef, ModulationMap, PatternMatrix, Value};
