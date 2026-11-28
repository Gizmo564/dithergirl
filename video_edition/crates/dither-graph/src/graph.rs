use std::collections::HashSet;

use crate::gpu::GpuAccelerator;
use crate::node::{NodeError, NodeKind};
use crate::value::Value;

pub type NodeId = usize;

/// A reference to another node's output, used as a node's input field.
/// `output` was a placeholder through Phase 2-6 (every node had exactly
/// one output); `Sensor` is the first node kind to actually use `1`
/// here -- its primary output (`0`, from `compute`) is its `Modulation`
/// reading, its secondary output (`1`, from `compute_secondary`) is the
/// same reading rendered as a viewable `Image`, so it can be spliced
/// directly into an Image-consuming node without an explicit `Convert`
/// in between. See `Graph::eval_output`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputRef {
    pub node: NodeId,
    pub output: usize,
}

impl InputRef {
    pub fn new(node: NodeId) -> Self {
        Self { node, output: 0 }
    }
}

#[derive(Debug)]
pub enum GraphError {
    InvalidNode(NodeId),
    Cycle,
    Node { node: NodeId, source: NodeError },
}

struct Slot {
    kind: NodeKind,
    cache: Option<Value>,
    /// A second cached output, only ever populated for node kinds whose
    /// `compute_secondary` returns `Some` (currently just `Sensor`) --
    /// `None` for every other node kind, always.
    cache_secondary: Option<Value>,
    dirty: bool,
}

/// A directed graph of nodes, evaluated lazily and cached per-node.
///
/// Evaluation (`evaluate`) walks backward from a target node through
/// its `input_refs()`, recursing into upstream dependencies, memoizing
/// each node's result. Calling `set_kind` on a node invalidates that
/// node and everything downstream of it (`mark_dirty`), so the next
/// `evaluate` only recomputes what actually changed -- dragging a
/// slider on one node doesn't re-run unrelated branches of the graph.
///
/// This is headless by design (see planning doc Phase 2): no egui, no
/// texture uploads, nothing UI-shaped. Phase 3 wires this up to
/// `egui_node_editor` for interactive editing; this crate should not
/// need to change to support that, only be driven by it.
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Slot>,
}

impl Graph {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn add_node(&mut self, kind: NodeKind) -> NodeId {
        self.nodes.push(Slot {
            kind,
            cache: None,
            cache_secondary: None,
            dirty: true,
        });
        self.nodes.len() - 1
    }

    pub fn kind(&self, id: NodeId) -> Option<&NodeKind> {
        self.nodes.get(id).map(|s| &s.kind)
    }

    /// The last value `evaluate`/`evaluate_with_gpu` computed for `id`
    /// (output `0`, its primary output), if it's been evaluated at all
    /// and isn't currently dirty -- `None` otherwise (never evaluated,
    /// stale, or an invalid id). Used by `Monitor` to read out whatever
    /// Modulation value last flowed through it for display, without the
    /// node itself needing to do anything but sit inline on the wire.
    pub fn cached(&self, id: NodeId) -> Option<&Value> {
        let slot = self.nodes.get(id)?;
        if slot.dirty {
            return None;
        }
        slot.cache.as_ref()
    }

    /// Replace a node's type/parameters and mark it (and everything
    /// downstream of it) dirty so the next `evaluate` recomputes them.
    pub fn set_kind(&mut self, id: NodeId, kind: NodeKind) {
        if let Some(slot) = self.nodes.get_mut(id) {
            slot.kind = kind;
        }
        self.mark_dirty(id);
    }

    /// Mark `id` and every node that (transitively) depends on it as
    /// dirty, clearing their caches. This is an O(nodes) scan of the
    /// whole graph per call -- fine at the sizes an interactive editor
    /// deals with; a reverse-dependency index would be the first thing
    /// to add if graphs get large enough for this to matter.
    pub fn mark_dirty(&mut self, id: NodeId) {
        self.mark_dirty_many(&[id]);
    }

    /// Mark several nodes (and everything downstream) dirty in one pass:
    /// the reverse-dependency index is built once (O(edges)) and walked,
    /// instead of rescanning the whole graph for every visited node.
    pub fn mark_dirty_many(&mut self, ids: &[NodeId]) {
        let mut dependents: Vec<Vec<NodeId>> = vec![Vec::new(); self.nodes.len()];
        for (i, slot) in self.nodes.iter().enumerate() {
            for r in slot.kind.input_refs().into_iter().flatten() {
                if let Some(d) = dependents.get_mut(r.node) {
                    d.push(i);
                }
            }
        }
        let mut stack: Vec<NodeId> = ids.to_vec();
        let mut seen = vec![false; self.nodes.len()];
        while let Some(cur) = stack.pop() {
            if cur >= seen.len() || std::mem::replace(&mut seen[cur], true) {
                continue;
            }
            let slot = &mut self.nodes[cur];
            slot.dirty = true;
            slot.cache = None;
            slot.cache_secondary = None;
            stack.extend_from_slice(&dependents[cur]);
        }
    }

    /// Evaluate `id`, recursively evaluating (and caching) any upstream
    /// dependency whose cache is stale. Returns the node's output value.
    /// CPU-only -- equivalent to `evaluate_with_gpu(id, None)`. Existing
    /// callers (tests included) don't need to change for Phase 5's GPU
    /// path to exist.
    pub fn evaluate(&mut self, id: NodeId) -> Result<Value, GraphError> {
        self.evaluate_with_gpu(id, None)
    }

    /// Same as `evaluate`, but every node's `compute` call is offered
    /// `gpu` -- nodes with a GPU-accelerated path (currently just
    /// Ordered Dither, see `gpu::GpuAccelerator`) use it when available
    /// and fall back to their CPU implementation otherwise. Passing
    /// `None` here is identical to calling `evaluate`.
    pub fn evaluate_with_gpu(&mut self, id: NodeId, gpu: Option<&dyn GpuAccelerator>) -> Result<Value, GraphError> {
        self.eval_output(id, 0, &mut HashSet::new(), gpu)
    }

    /// The real evaluator, aware of which of a node's outputs is being
    /// asked for (`output_index` -- `0` is every node's primary output,
    /// what `compute` returns; `1` is a node's secondary output if it
    /// has one, what `compute_secondary` returns). Both outputs are
    /// always computed and cached together in one pass whenever a node
    /// is (re)evaluated, regardless of which one was actually
    /// requested -- `compute_secondary` returns `None` for every node
    /// kind except `Sensor`, so this is a cheap no-op match for
    /// everything else. Requesting `output_index != 0` on a node kind
    /// with no secondary output falls back to the primary value rather
    /// than erroring, so a stale/mis-saved `InputRef.output` degrades
    /// gracefully instead of panicking.
    fn eval_output(
        &mut self,
        id: NodeId,
        output_index: usize,
        visiting: &mut HashSet<NodeId>,
        gpu: Option<&dyn GpuAccelerator>,
    ) -> Result<Value, GraphError> {
        if id >= self.nodes.len() {
            return Err(GraphError::InvalidNode(id));
        }

        if !self.nodes[id].dirty {
            if output_index != 0 {
                if let Some(v) = &self.nodes[id].cache_secondary {
                    return Ok(v.clone());
                }
            }
            if let Some(v) = &self.nodes[id].cache {
                return Ok(v.clone());
            }
        }

        if !visiting.insert(id) {
            return Err(GraphError::Cycle);
        }

        let input_refs = self.nodes[id].kind.input_refs();
        let mut resolved_inputs = Vec::with_capacity(input_refs.len());
        for r in input_refs {
            match r {
                Some(input) => resolved_inputs.push(Some(self.eval_output(input.node, input.output, visiting, gpu)?)),
                None => resolved_inputs.push(None),
            }
        }

        visiting.remove(&id);

        // A panic inside one node's code becomes an error on that node
        // instead of taking the whole app down.
        let kind = &self.nodes[id].kind;
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let p = kind.compute(&resolved_inputs, gpu);
            let s = kind.compute_secondary(&resolved_inputs, gpu).transpose();
            (p, s)
        }));
        let (primary, secondary) = match run {
            Ok(r) => r,
            Err(e) => {
                let msg = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown error".to_owned());
                return Err(GraphError::Node { node: id, source: NodeError::Crashed(msg) });
            }
        };
        let primary = primary.map_err(|source| GraphError::Node { node: id, source })?;
        let secondary = secondary.map_err(|source| GraphError::Node { node: id, source })?;

        let slot = &mut self.nodes[id];
        slot.cache = Some(primary.clone());
        slot.cache_secondary = secondary.clone();
        slot.dirty = false;

        Ok(if output_index != 0 {
            secondary.unwrap_or(primary)
        } else {
            primary
        })
    }
}
