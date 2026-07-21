//! Phase 5 (started): a standalone, compute-only wgpu context used to
//! accelerate specific `dither-graph` node operations. Implements
//! `dither_graph::GpuAccelerator` (see that trait's doc comment for the
//! overall design) -- `dither-graph` itself never depends on wgpu or
//! knows this file exists; this is purely the app-side half of the seam.
//!
//! Deliberately independent of eframe's own rendering backend: this
//! creates its own `wgpu::Instance`/`Device`/`Queue` targeting no
//! surface at all (a "headless"/compute-only context), so it works the
//! same regardless of whether eframe itself is using wgpu or glow to
//! render the UI, and there's no shared-device lifetime/threading
//! concern with the render loop. `GpuContext::new()` returns `None` on
//! any failure along the way (no adapter available, device request
//! rejected, ...) rather than panicking -- the whole app already treats
//! "no GPU available" as a normal, fully-supported configuration, since
//! every GPU-accelerated node has an identical-output CPU fallback (see
//! `dither_graph::gpu`).
//!
//! Only Ordered Dither is accelerated so far -- it's the first node
//! this crate implemented a shader for because it's embarrassingly
//! parallel (each output pixel only needs its own luminance and the
//! tiled pattern value at that position; no dependency on neighboring
//! pixels the way error-diffusion or blur/convolution have), making it
//! the simplest correct compute shader to write and verify. This is
//! genuinely unverified against a real compiler/GPU this round (the
//! sandbox this was written in has neither) -- wgpu's exact API surface
//! for a couple of details (`ComputePipelineDescriptor`'s `entry_point`
//! type, whether `cache` is a required field) has shifted across
//! versions, so if `cargo build` flags either of those, it's a small,
//! mechanical fix, not a design problem.

use dither_graph::{GpuAccelerator, PatternMatrix};
use wgpu::util::DeviceExt;

const ORDERED_DITHER_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    pattern_width: u32,
    pattern_height: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gray: array<f32>;
@group(0) @binding(2) var<storage, read> pattern: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_mask: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.width * params.height) {
        return;
    }
    let x = idx % params.width;
    let y = idx / params.width;
    // Same modulo tiling as `PatternMatrix::get` on the CPU side.
    let px = x % params.pattern_width;
    let py = y % params.pattern_height;
    let threshold = pattern[py * params.pattern_width + px];
    if (gray[idx] < threshold) {
        out_mask[idx] = 0.0;
    } else {
        out_mask[idx] = 1.0;
    }
}
"#;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    pattern_width: u32,
    pattern_height: u32,
}

pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuContext {
    /// Tries to acquire a GPU adapter/device for compute-only use.
    /// Blocking (`pollster::block_on`) is fine here -- this runs once,
    /// at startup or whenever the user first toggles GPU mode on, never
    /// per-frame.
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None)).ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ordered_dither_shader"),
            source: wgpu::ShaderSource::Wgsl(ORDERED_DITHER_SHADER.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ordered_dither_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ordered_dither_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ordered_dither_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Some(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }
}

impl GpuAccelerator for GpuContext {
    fn ordered_dither(&self, gray: &[f32], width: u32, height: u32, pattern: &PatternMatrix) -> Option<Vec<f32>> {
        if width == 0 || height == 0 {
            return Some(Vec::new());
        }
        let pixel_count = (width as usize) * (height as usize);
        if gray.len() != pixel_count || pattern.width == 0 || pattern.height == 0 {
            // Malformed input -- fall back to the CPU path rather than
            // guess at GPU semantics for a shape that shouldn't happen.
            return None;
        }

        let params = Params {
            width,
            height,
            pattern_width: pattern.width as u32,
            pattern_height: pattern.height as u32,
        };

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let gray_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gray"),
            contents: bytemuck::cast_slice(gray),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let pattern_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pattern"),
            contents: bytemuck::cast_slice(&pattern.data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_size = (pixel_count * std::mem::size_of::<f32>()) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_mask"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ordered_dither_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gray_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pattern_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ordered_dither_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ordered_dither_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // Manual ceiling division (not `div_ceil`) -- same MSRV
            // caution the rest of this codebase already follows (see
            // `dither-core/src/resize.rs`).
            let workgroups = ((pixel_count as u32) + 63) / 64;
            pass.dispatch_workgroups(workgroups.max(1), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        // Blocks until the GPU work above completes -- acceptable here
        // since this whole function already only runs when a node's
        // cache is dirty (see `dgraph::Graph`'s dirty-flag caching),
        // not on every UI frame.
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback_buf.unmap();

        Some(result)
    }
}
