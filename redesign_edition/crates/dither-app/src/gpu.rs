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
    /// Compiled image kernels (line contour, blur, ...), built on first use.
    kernels: std::sync::Mutex<std::collections::HashMap<&'static str, std::sync::Arc<Kernel>>>,
    /// Shader-node programs by code hash (compile errors cached too).
    custom: std::sync::Mutex<std::collections::HashMap<u64, Result<std::sync::Arc<Kernel>, String>>>,
    /// Human-readable adapter name, e.g. "Apple M2".
    pub adapter_name: String,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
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
        let adapter_name = adapter.get_info().name;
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
            kernels: std::sync::Mutex::new(std::collections::HashMap::new()),
            custom: std::sync::Mutex::new(std::collections::HashMap::new()),
            adapter_name,
        })
    }
}

// ---------------------------------------------------------------------
// Generic image kernels. Every kernel uses the same layout:
//   binding 0: uniform `U` (array of vec4<u32>; word 0 = dispatch stride)
//   bindings 1..=n: read-only storage inputs
//   binding n+1: read-write storage output
// Pixels travel as packed RGBA8 (`array<u32>`, little-endian r,g,b,a).
// ---------------------------------------------------------------------

const COMMON_WGSL: &str = r#"
struct U { v: array<vec4<u32>, 8> };
@group(0) @binding(0) var<uniform> u: U;
fn p(i: u32) -> u32 { return u.v[i / 4u][i % 4u]; }
fn pf(i: u32) -> f32 { return bitcast<f32>(p(i)); }
fn unpack(c: u32) -> vec4<u32> { return vec4<u32>(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u, c >> 24u); }
fn pack(c: vec4<u32>) -> u32 { return (c.x & 255u) | ((c.y & 255u) << 8u) | ((c.z & 255u) << 16u) | ((c.w & 255u) << 24u); }
"#;

const LINE_CONTOUR_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> modm: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

fn hash32(k: u32, seed: u32) -> f32 {
    var v = k ^ (seed * 0x9E3779B9u);
    v = v * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    let r = (w >> 22u) ^ w;
    return f32(r >> 8u) / 16777216.0;
}
fn lattice(ix: i32, iy: i32, it: i32, seed: u32) -> f32 {
    let k = (bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u) ^ (bitcast<u32>(it) * 83492791u);
    return hash32(k, seed) * 2.0 - 1.0;
}
fn sstep(v: f32) -> f32 { return v * v * (3.0 - 2.0 * v); }
fn vnoise3(x: f32, y: f32, t: f32, seed: u32) -> f32 {
    let x0 = floor(x); let y0 = floor(y); let t0 = floor(t);
    let fx = sstep(x - x0); let fy = sstep(y - y0); let ft = sstep(t - t0);
    let ix = i32(x0); let iy = i32(y0); let it = i32(t0);
    var acc: array<f32, 2>;
    for (var k = 0; k < 2; k = k + 1) {
        let a = lattice(ix, iy, it + k, seed);
        let b = lattice(ix + 1, iy, it + k, seed);
        let c = lattice(ix, iy + 1, it + k, seed);
        let d = lattice(ix + 1, iy + 1, it + k, seed);
        let top = a + (b - a) * fx;
        let bot = c + (d - c) * fx;
        acc[k] = top + (bot - top) * fy;
    }
    return acc[0] + (acc[1] - acc[0]) * ft;
}
fn rem(a: f32, b: f32) -> f32 { var r = a % b; if (r < 0.0) { r = r + b; } return r; }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p(1u); let h = p(2u);
    let idx = gid.x + gid.y * p(0u);
    if (idx >= w * h) { return; }
    let x = idx % w; let y = idx / w;
    let spacing = pf(3u); let thickness = pf(4u); let amount = pf(5u);
    let vertical = p(6u) != 0u; let invert = p(7u) != 0u; let dotg = pf(8u);
    let c = unpack(src[idx]);
    let l = 0.299 * (f32(c.x) / 255.0) + 0.587 * (f32(c.y) / 255.0) + 0.114 * (f32(c.z) / 255.0);
    var m = 1.0;
    if (p(11u) != 0u) {
        let mw = p(9u); let mh = p(10u);
        let mx = min(x * mw / w, mw - 1u);
        let my = min(y * mh / h, mh - 1u);
        m = modm[my * mw + mx];
    }
    var disp = (l - 0.5) * amount * m;
    let n_amount = pf(12u);
    if (n_amount != 0.0) {
        var along = f32(x); var across = f32(y);
        if (vertical) { along = f32(y); across = f32(x); }
        let n = vnoise3(along / pf(13u), across / spacing, pf(14u), p(16u));
        disp = disp + sign(n) * pow(abs(n), pf(15u)) * n_amount * m;
    }
    var coord = f32(y) + disp;
    if (vertical) { coord = f32(x) + disp; }
    var on = rem(coord, spacing) < thickness;
    if (on && dotg > 1.0) {
        var along2 = f32(x);
        if (vertical) { along2 = f32(y); }
        let phase = rem(along2, dotg) / dotg;
        let on_frac = clamp(0.15 + 0.85 * l, 0.05, 1.0);
        on = phase < on_frac;
    }
    var fg = 0u; var bg = 255u;
    if (invert) { fg = 255u; bg = 0u; }
    if (on) {
        dst[idx] = pack(vec4<u32>(fg, fg, fg, c.w));
    } else {
        dst[idx] = pack(vec4<u32>(bg, bg, bg, 255u));
    }
}
"#;

/// Helpers available to Shader-node code.
const SHADER_PRELUDE: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
fn W() -> i32 { return i32(p(1u)); }
fn H() -> i32 { return i32(p(2u)); }
fn T() -> f32 { return pf(3u); }
fn P(i: u32) -> f32 { return pf(4u + min(i, 7u)); }
fn pixel(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, W() - 1);
    let cy = clamp(y, 0, H() - 1);
    return vec4<f32>(unpack(src[u32(cy) * u32(W()) + u32(cx)])) / 255.0;
}
"#;

const SHADER_MAIN: &str = r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * p(0u);
    let w = u32(W());
    let h = u32(H());
    if (idx >= w * h) { return; }
    let x = i32(idx % w);
    let y = i32(idx / w);
    let o = clamp(effect(pixel(x, y), x, y), vec4<f32>(0.0), vec4<f32>(1.0));
    dst[idx] = pack(vec4<u32>(round(o * 255.0)));
}
"#;

const BOX_BLUR_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p(1u); let h = p(2u); let r = i32(p(3u)); let horizontal = p(4u) != 0u;
    let idx = gid.x + gid.y * p(0u);
    if (idx >= w * h) { return; }
    let x = i32(idx % w); let y = i32(idx / w);
    var sum = vec4<u32>(0u, 0u, 0u, 0u);
    for (var i = -r; i <= r; i = i + 1) {
        var sx = x; var sy = y;
        if (horizontal) { sx = clamp(x + i, 0, i32(w) - 1); } else { sy = clamp(y + i, 0, i32(h) - 1); }
        sum = sum + unpack(src[u32(sy) * w + u32(sx)]);
    }
    let n = u32(2 * r + 1);
    dst[idx] = pack((sum + vec4<u32>(n / 2u)) / vec4<u32>(n));
}
"#;

const MOTION_WGSL: &str = r#"
@group(0) @binding(1) var<storage, read> lp: array<f32>;
@group(0) @binding(2) var<storage, read> lc: array<f32>;
@group(0) @binding(3) var<storage, read_write> outv: array<vec2<f32>>;

fn sad(bx: u32, by: u32, x1: u32, y1: u32, dx: i32, dy: i32, w: u32, h: u32, step: u32) -> f32 {
    var s = 0.0; var n = 0u;
    var y = by;
    loop {
        if (y >= y1) { break; }
        let sy = u32(clamp(i32(y) + dy, 0, i32(h) - 1));
        var x = bx;
        loop {
            if (x >= x1) { break; }
            let sx = u32(clamp(i32(x) + dx, 0, i32(w) - 1));
            s = s + abs(lc[y * w + x] - lp[sy * w + sx]);
            n = n + 1u;
            x = x + step;
        }
        y = y + step;
    }
    return s / f32(max(n, 1u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = p(1u); let h = p(2u); let block = p(3u); let search = bitcast<i32>(p(4u));
    let step = p(5u); let bw = p(6u); let bh = p(7u);
    let bi = gid.x + gid.y * p(0u);
    if (bi >= bw * bh) { return; }
    let bx = (bi % bw) * block; let by = (bi / bw) * block;
    let x1 = min(bx + block, w); let y1 = min(by + block, h);
    var bestx = 0; var besty = 0;
    var best_cost = sad(bx, by, x1, y1, 0, 0, w, h, step);
    if (best_cost < 0.75 || search == 0) { outv[bi] = vec2<f32>(0.0, 0.0); return; }
    var st = max((search + 1) / 2, 1);
    loop {
        // Keep moving at this step size until nothing improves.
        var moves = 0;
        loop {
            let cx = bestx; let cy = besty;
            for (var k = 0; k < 9; k = k + 1) {
                if (k == 4) { continue; }
                let ox = k % 3 - 1; let oy = k / 3 - 1;
                let dx = clamp(cx + ox * st, -search, search);
                let dy = clamp(cy + oy * st, -search, search);
                if (dx == bestx && dy == besty) { continue; }
                let c = sad(bx, by, x1, y1, dx, dy, w, h, step) + 0.03 * f32(abs(dx) + abs(dy));
                if (c < best_cost) { best_cost = c; bestx = dx; besty = dy; }
            }
            moves = moves + 1;
            if ((bestx == cx && besty == cy) || moves >= 2 * search + 2) { break; }
        }
        if (st <= 1) { break; }
        st = (st + 1) / 2;
    }
    outv[bi] = vec2<f32>(f32(bestx), f32(besty));
}
"#;

impl GpuContext {
    fn kernel(&self, name: &'static str, body: &str, inputs: u32) -> std::sync::Arc<Kernel> {
        let mut cache = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = cache.get(name) {
            return k.clone();
        }
        let k = std::sync::Arc::new(self.build_kernel(name, format!("{COMMON_WGSL}\n{body}"), inputs));
        cache.insert(name, k.clone());
        k
    }

    fn build_kernel(&self, name: &str, src: String, inputs: u32) -> Kernel {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        for b in 1..=inputs + 1 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: b <= inputs },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(name), entries: &entries });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(name),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pl),
            module: &module,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Kernel { pipeline, layout }
    }

    /// Compile (once per distinct code) the Shader node's program.
    fn custom_kernel(&self, code: &str) -> Result<std::sync::Arc<Kernel>, String> {
        use std::hash::{Hash, Hasher};
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        code.hash(&mut hs);
        let key = hs.finish();
        if let Some(r) = self.custom.lock().ok().and_then(|c| c.get(&key).cloned()) {
            return r;
        }
        let src = format!("{COMMON_WGSL}\n{SHADER_PRELUDE}\n{code}\n{SHADER_MAIN}");
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let k = self.build_kernel("custom_shader", src, 1);
        let r = match pollster::block_on(self.device.pop_error_scope()) {
            Some(e) => Err(e.to_string()),
            None => Ok(std::sync::Arc::new(k)),
        };
        if let Ok(mut c) = self.custom.lock() {
            if c.len() > 32 {
                c.clear();
            }
            c.insert(key, r.clone());
        }
        r
    }

    /// Run kernel `name` over `threads` invocations. `words` is the uniform
    /// (word 0 is overwritten with the dispatch stride); `inputs` are the
    /// read-only buffers; returns the `out_bytes`-sized output. `None` on
    /// any GPU error (the caller falls back to the CPU).
    fn run(&self, name: &'static str, body: &str, words: Vec<u32>, inputs: &[&[u8]], out_bytes: u64, threads: u32) -> Option<Vec<u8>> {
        if threads == 0 || out_bytes == 0 {
            return None;
        }
        let k = self.kernel(name, body, inputs.len() as u32);
        self.run_kernel(&k, name, words, inputs, out_bytes, threads)
    }

    fn run_kernel(&self, k: &Kernel, name: &str, mut words: Vec<u32>, inputs: &[&[u8]], out_bytes: u64, threads: u32) -> Option<Vec<u8>> {
        if threads == 0 || out_bytes == 0 {
            return None;
        }
        let groups = (threads + 63) / 64;
        let gx = groups.min(65_535);
        let gy = (groups + gx - 1) / gx;
        words.resize(32, 0);
        words[0] = gx * 64;
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("u"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let in_bufs: Vec<wgpu::Buffer> = inputs
            .iter()
            .map(|data| {
                let padded: Vec<u8> = if data.is_empty() { vec![0u8; 4] } else { data.to_vec() };
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("in"),
                    contents: &padded,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
            .collect();
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }];
        for (i, b) in in_bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        }
        entries.push(wgpu::BindGroupEntry { binding: in_bufs.len() as u32 + 1, resource: out.as_entire_binding() });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(name), layout: &k.layout, entries: &entries });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(name) });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(name), timestamp_writes: None });
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &readback, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        if pollster::block_on(self.device.pop_error_scope()).is_some() {
            return None;
        }
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range();
        let result = data.to_vec();
        drop(data);
        readback.unmap();
        Some(result)
    }

    fn blur_pass(&self, pixels: &[u8], w: u32, h: u32, r: u32, horizontal: bool) -> Option<Vec<u8>> {
        let words = vec![0, w, h, r, horizontal as u32];
        self.run("box_blur", BOX_BLUR_WGSL, words, &[pixels], (w as u64) * (h as u64) * 4, w * h)
    }
}

impl GpuAccelerator for GpuContext {
    fn line_contour(
        &self,
        buf: &dither_core::Buffer,
        spacing: u32,
        thickness: u32,
        amount: f32,
        vertical: bool,
        invert: bool,
        dot_spacing: u32,
        modulation: Option<(&[f32], u32, u32)>,
        noise: dither_core::dither::effects::LineNoise,
    ) -> Option<dither_core::Buffer> {
        let (w, h) = (buf.width, buf.height);
        if w == 0 || h == 0 {
            return None;
        }
        // Same parameter clean-up as the CPU version.
        let spacing_f = spacing.max(2) as f32;
        let thickness_f = (thickness.max(1) as f32).min(spacing_f);
        let (mod_data, mw, mh, has) = match modulation {
            Some((m, mw, mh)) if mw > 0 && mh > 0 && !m.is_empty() => (m.to_vec(), mw, mh, 1u32),
            _ => (vec![1.0f32], 1, 1, 0),
        };
        let words = vec![
            0,
            w,
            h,
            spacing_f.to_bits(),
            thickness_f.to_bits(),
            amount.to_bits(),
            vertical as u32,
            invert as u32,
            (dot_spacing as f32).to_bits(),
            mw,
            mh,
            has,
            noise.amount.to_bits(),
            noise.length.max(1.0).to_bits(),
            (noise.time * noise.speed).to_bits(),
            (1.0 + noise.spike.clamp(0.0, 1.0) * 5.0).to_bits(),
            noise.seed,
        ];
        let out = self.run(
            "line_contour",
            LINE_CONTOUR_WGSL,
            words,
            &[buf.pixels.as_slice(), bytemuck::cast_slice(&mod_data)],
            (w as u64) * (h as u64) * 4,
            w * h,
        )?;
        Some(dither_core::Buffer { width: w, height: h, pixels: out })
    }

    fn motion_search(&self, prev: &[f32], cur: &[f32], w: u32, h: u32, block: u32, search: i32, step: u32) -> Option<Vec<[f32; 2]>> {
        if w == 0 || h == 0 || prev.len() != cur.len() {
            return None;
        }
        let block = block.max(1);
        let bw = ((w + block - 1) / block).max(1);
        let bh = ((h + block - 1) / block).max(1);
        let words = vec![0, w, h, block, search as u32, step.max(1), bw, bh];
        let out = self.run(
            "motion_search",
            MOTION_WGSL,
            words,
            &[bytemuck::cast_slice(prev), bytemuck::cast_slice(cur)],
            (bw as u64) * (bh as u64) * 8,
            bw * bh,
        )?;
        let f: Vec<f32> = out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Some(f.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
    }

    fn custom_shader(&self, buf: &dither_core::Buffer, code: &str, params: &[f32; 8], time: f32) -> Option<Result<dither_core::Buffer, String>> {
        let (w, h) = (buf.width, buf.height);
        let k = match self.custom_kernel(code) {
            Ok(k) => k,
            Err(e) => return Some(Err(e)),
        };
        let mut words = vec![0, w, h, time.to_bits()];
        words.extend(params.iter().map(|v| v.to_bits()));
        let out = self.run_kernel(&k, "custom_shader", words, &[&buf.pixels], (w as u64) * (h as u64) * 4, w * h)?;
        Some(Ok(dither_core::Buffer { width: w, height: h, pixels: out }))
    }

    fn box_blur(&self, buf: &dither_core::Buffer, radius: u32) -> Option<dither_core::Buffer> {
        let (w, h) = (buf.width, buf.height);
        if radius == 0 || w == 0 || h == 0 {
            return Some(buf.clone());
        }
        let horiz = self.blur_pass(&buf.pixels, w, h, radius, true)?;
        let out = self.blur_pass(&horiz, w, h, radius, false)?;
        Some(dither_core::Buffer { width: w, height: h, pixels: out })
    }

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
