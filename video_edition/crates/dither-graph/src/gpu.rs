//! Phase 5 (started): the seam through which an optional GPU-accelerated
//! implementation of specific node operations can be injected into graph
//! evaluation, without `dither-graph` itself ever depending on a GPU
//! library. This crate's whole design goal (see `graph.rs`'s doc comment)
//! is to stay headless and hardware-agnostic; the actual GPU context
//! (wgpu device/queue/pipelines) lives entirely in `dither-app`, which
//! implements this trait and passes `Some(&gpu)` into
//! `Graph::evaluate_with_gpu` when it wants the accelerated path.
//!
//! Every method returns `Option` rather than a `Result`: a GPU-path
//! failure (device lost, adapter unavailable, a shader that hasn't been
//! written for this operation yet) is not a graph error, it's just "not
//! available right now" -- the caller silently falls back to the
//! existing CPU implementation. This is what keeps GPU acceleration
//! strictly additive: turning it on can only make eligible nodes faster,
//! never change what a graph produces or introduce a new way for
//! evaluation to fail.
//!
//! Only `ordered_dither` exists so far -- Ordered Dither was picked as
//! the first (and, this round, only) GPU-accelerated operation because
//! it's embarrassingly parallel (every output pixel depends only on its
//! own luminance and the tiled pattern value at that position, no
//! neighboring-pixel dependencies like the error-diffusion kernels or
//! blur/convolution have), making it the simplest possible correct
//! compute shader and the best return on effort for a first pass. Later
//! rounds could extend this trait with more methods (blur, quantize,
//! ...) the same way -- add a method here, an arm in `NodeKind::compute`
//! that tries it before falling back, and a shader in `dither-app`.

use crate::value::PatternMatrix;

pub trait GpuAccelerator {
    /// GPU counterpart of `dither-graph`'s internal
    /// `ordered_dither_with_pattern`: thresholds `gray` (`width*height`
    /// row-major luminance values in `[0, 1]`) against `pattern`
    /// (tiled the same way `PatternMatrix::get` tiles it -- modulo, not
    /// clamped), returning a `width*height` row-major black/white
    /// (`0.0`/`1.0`) mask. Returning `None` means the GPU path isn't
    /// available for this call (init failed, device lost, etc.) --
    /// the caller falls back to the CPU function and produces the same
    /// result either way, just slower.
    fn ordered_dither(&self, gray: &[f32], width: u32, height: u32, pattern: &PatternMatrix) -> Option<Vec<f32>>;
}
