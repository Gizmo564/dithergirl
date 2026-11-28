# Dither app — design roadmap toward a Dither Boy–class tool

This document evaluates where the app stands relative to
[Dither Boy](https://studioaaa.com/product/dither-boy/) (the commercial
tool this is an open-source alternative to), works out how to reproduce
the target aesthetic in the two reference images (flowing contour /
scanline dithering that melts with luminance, in a duotone palette), and
lays out concrete new algorithms, nodes, and program improvements with a
prioritized plan.

It's grounded in a look at Dither Boy's feature set and the standard
literature on dithering/halftoning (sources at the end).

---

## 1. What we're aiming at

**Dither Boy**, in its own words, ships:

- **63 dithering algorithms**: 15 error-diffusion, 5 ordered, 8 pattern
  dithers, 17 glitch effects, 16 "special" effects, plus a bespoke
  "Epsilon Glow" and *temporal* effects that animate a dither.
- A **stackable, reorderable effects pipeline** (we already have this —
  it's our node graph).
- **Full color**: built-in palettes, automatic palette extraction from an
  image, and shareable user palettes.
- **Video + animation** with a timeline editor and live preview.
- **CMYK halftone** (added v6).
- **Vector (SVG) export** for print and embroidery, plus PNG/JPG.
- Named effects: **Epsilon Glow, JPEG Glitch, Chromatic Aberration**.

The core design philosophy they state is worth internalizing: *turn a
dithering algorithm from a compression tool into a "granular, editable,
malleable effect."* That is exactly what our node graph + modulation +
curve system is for — we should lean into it as our differentiator (an
open, node-based pipeline is arguably more flexible than their fixed
stack).

### The reference-image look

Both images are the same recipe with different palettes:

- **Contour / iso-luminance banding**: brightness is quantized into a few
  bands and the *edges* between bands read as flowing lines (topographic
  "contour map" of the face / figure).
- **Luminance-warped horizontal waves**: a strong sine displacement whose
  phase/amplitude is driven by local brightness, giving the "melting,
  dripping" horizontal distortion and the wavy scanlines in flat areas.
- **Duotone palette**: two colors (cyan/black, cream/green) mapped from
  dark→light.

We can *approximately* build this today (Modulated Diffuse + Domain Warp
driven by a Sensor + Duotone), but the signature "clean contour lines"
need a dedicated node (see §3 and §4).

---

## 2. Gap analysis — have vs. need

| Capability | Status | Notes |
|---|---|---|
| Node/effect pipeline, reorderable | ✅ Have | Node graph is more flexible than a linear stack |
| Error diffusion | ⚠️ Partial | Have Floyd–Steinberg + a few kernels; need the full named family + serpentine |
| Ordered / Bayer | ✅ Have | Bayer, clustered-dot, blue-noise pattern generators |
| Pattern dithers | ✅ Have | Stripes, checker, custom pattern expr |
| Palette-aware dithering | ❌ Missing | We quantize to grayscale/levels, not to an arbitrary palette with error diffusion |
| Palette extraction / built-in palettes | ⚠️ Partial | Have extraction nodes; no built-in retro palette library or import/export |
| Halftone (CMYK, angled screens) | ❌ Missing | Big signature feature |
| Contour / iso-line rendering | ❌ Missing | Needed for the reference look |
| Flow-field / streamline dithering | ❌ Missing | High-impact "wow" algorithm |
| Video + timeline + live preview | ✅ Have | (video_edition) load/scrub/render + Curve keyframing |
| Temporal / keyframed effects | ✅ Have | Curve node + per-time modulation |
| Chromatic aberration / glow / JPEG glitch | ❌ Missing | Named DB effects; easy wins |
| Vector (SVG) export | ❌ Missing | DB differentiator for print/embroidery |
| GPU acceleration | ⚠️ Partial | Only Ordered Dither has a GPU path |
| Preview performance | ⚠️ Partial | Rebuilds the whole engine each edit; preview downscale added |

---

## 3. Recipes for the target look (with today's nodes + what's missing)

**A. "Melting contour face" (image 1), buildable-ish now:**

```
Video Frame In ─► Grayscale ─► Levels (crush contrast)
   ─► Modulated Diffuse (fine line_scale) ──────────────┐
   ─► Domain Warp (amount high, horizontal)             │
        ▲ Sensor[Brightness] ─► (mod_amount)            │
   ─► Duotone (black → cyan) ─► Video Frame Out ◄────────┘
```

This gets the wavy melt + duotone. What it *doesn't* nail is the crisp,
even **contour lines** — Modulated Diffuse gives moiré scanlines, not true
iso-luminance contours. That's the gap the **Contour Lines** node (§4)
fills.

**B. "Topographic figure" (image 2):** same as A but the flat-area
horizontal ripples come from a low-frequency **Domain Warp** on a
**Contour Lines** output, and the concentric rings are the Contour node's
banding following the rounded forms. Palette = cream/green duotone.

The missing pieces are consistent across both: **Contour Lines**,
**palette-aware output**, and a slightly richer **displacement-by-
luminance** than Domain Warp's single sine.

---

## 4. New dithering algorithms & nodes to add

Ordered roughly by impact-to-effort for the target aesthetic.

### 4.1 Error-diffusion family (high value, low effort)
We have the kernel-matrix infrastructure already. Add the standard named
kernels as presets on the Error Diffusion node: **Floyd–Steinberg,
Jarvis–Judice–Ninke, Stucki, Atkinson, Burkes, Sierra (3), Sierra-2,
Sierra-Lite, Stevenson–Arce**. Also add:
- **Serpentine scanning** (boustrophedon): alternate row direction each
  line to kill the diagonal "worm" artifacts. One boolean, big quality
  win.
- **Threshold jitter / noise** on the diffusion threshold for a grainier
  look.

### 4.2 Palette-aware dithering (high value) ❗
Right now dithering is grayscale/level-based. The single most important
color feature: a **Palette Dither** that, per pixel, finds the *nearest
color in an arbitrary palette* and diffuses the (RGB) quantization error —
this is what makes dithering to a Game Boy / CGA / Riso palette look
right. Pair with:
- A **built-in palette library** (Game Boy, CGA, PICO-8, Riso inks,
  1-bit, Teletext, gradient-map duotones).
- **Palette import/export** (hex lists / .gpl / .hex) and the existing
  extraction nodes.

### 4.3 Contour / Iso-luminance Lines node (high value for the look) ❗
Quantize luminance into N bands and render only the band boundaries (or
map bands through a repeating gradient). Params: band count, line
thickness, smoothing, and a "fill vs. line" mode. This is the missing
ingredient for both reference images. Cheap to implement (band index +
edge detect on the band field).

### 4.4 Flow-field / streamline dithering (high "wow")
Trace short strokes/dots along the image's gradient direction (or a
noise flow field), spacing them by local darkness. Produces the
"hand-drawn engraving / topographic" look and animates beautifully with
the Curve node. Higher effort (needs gradient + streamline integration)
but a signature differentiator.

### 4.5 Halftone screens, incl. CMYK (high value, medium effort)
We have a clustered-dot pattern; extend to a proper **Halftone** node:
variable dot size by local density, adjustable **screen angle** and
frequency, dot shape (circle/line/diamond/cross). Then a **CMYK Halftone**
that separates into C/M/Y/K and screens each at the classic angles
(15°/75°/0°/45°) — Dither Boy's headline v6 feature.

### 4.6 Riemersma (space-filling-curve) dither (medium)
Diffuse error along a **Hilbert curve** instead of scanlines — no
directional artifacts, a distinctive organic texture. Self-contained
algorithm; a nice "algorithm you won't find elsewhere" flex.

### 4.7 Void-and-cluster blue-noise matrix generator (medium)
Generate high-quality blue-noise threshold matrices (void-and-cluster
method) for the Ordered Dither node — smoother, more organic than Bayer.

### 4.8 Character / ASCII dither (medium, popular)
Map luminance blocks to characters (or arbitrary glyph tiles) by density.
Very shareable output; pairs with palette + duotone.

### 4.9 Named "effect" nodes (easy wins, match DB)
- **Chromatic Aberration** (per-channel offset — we have ChannelShift;
  add a radial-scaled variant).
- **Epsilon Glow / Bloom** (threshold bright areas, blur, add back) —
  designed to sit *after* a dither so the lit dots bloom.
- **JPEG Glitch** (re-encode blocks / DCT corruption).
- **Scanline/CRT** (we have basic Scanlines; add curvature + phosphor).

---

## 5. Program / architecture improvements

### 5.1 Vector (SVG) export ❗
A real Dither Boy differentiator (print + embroidery). For 1-bit / dot
outputs, emit SVG circles/paths instead of pixels. Scales infinitely,
plotter/laser friendly. Medium effort; huge for the target audience.

### 5.2 Preview performance (persistent engine) ❗
Today `reevaluate` rebuilds the whole `dgraph::Graph` from scratch every
edit, discarding the dirty-flag cache the engine was designed around. Keep
the engine resident and only `set_kind` on changed nodes so unchanged
branches stay cached. Combined with `Arc`-wrapping cached `Value`s (avoid
deep-cloning image buffers on every edge) this is the biggest interactive
speedup available. (Preview-downscale is already in.)

### 5.3 Threaded video render + progress bar
Video render currently blocks the UI thread. Move it to a worker thread
with a progress bar and cancel button; keep the live preview responsive.

### 5.4 Palette & preset ecosystem
Built-in palettes (5.2), plus **node-group presets** ("save this subgraph
as a reusable node") and a shipped preset library that reproduces classic
looks (incl. the two reference images) so new users get instant results —
Dither Boy's onboarding strength.

### 5.5 Undo/redo + node search
Graph edit history, and a searchable node-add menu (the library is now 79+
nodes).

### 5.6 GPU expansion
Extend the wgpu path beyond Ordered Dither to the per-pixel-parallel nodes
(error diffusion is sequential, but blur/quantize/halftone/warps
parallelize well).

### 5.7 Color-managed pipeline
Dither in linear light (gamma-correct) as an option; matters for
perceptually even error diffusion and palette matching.

---

## 6. Prioritized plan

**Tier 1 — biggest look value, lowest effort**
1. Contour / Iso-luminance Lines node (§4.3) — unlocks the reference look.
2. Palette-aware Dither + built-in palette library (§4.2).
3. Full error-diffusion kernel set + serpentine (§4.1).
4. Persistent-engine preview + Arc cache (§5.2).

**Tier 2 — signature features**
5. Halftone + CMYK Halftone (§4.5).
6. Flow-field / streamline dither (§4.4).
7. SVG vector export (§5.1).
8. Threaded video render + progress (§5.3).

**Tier 3 — breadth & polish**
9. Riemersma + void-and-cluster blue noise (§4.6, §4.7).
10. Character/ASCII dither (§4.8).
11. Named effects: Bloom/Epsilon Glow, JPEG Glitch, Chromatic Aberration (§4.9).
12. Node-group presets, undo/redo, node search, GPU expansion (§5.4–5.6).

**Per-time modulation rollout** — essentially complete. Geometric params
are now Curve-modulatable on: Blur, Mosaic, Perspective Skew, Quantize,
Kuwahara, Downscale, Upscale, Block Displace, Slice Glitch, Voronoi, Tile,
and Displace (strength). The only ones deliberately left are params where
a single-scalar multiply isn't meaningful (Pixel Sort's two thresholds,
Channel Shift's directional pixel offsets, Crop's rectangle bounds) — if
wanted, those need bespoke handling rather than the shared
`modulation_scalar` path.

---

## Sources
- [Dither Boy — Studio AAA](https://studioaaa.com/product/dither-boy/) (feature set, 63 algorithms, CMYK halftone, video timeline, vector export)
- [The Art and Science of Dithering — Albumentations](https://albumentations.ai/blog/2025/02-the-art-and-science-of-dithering/)
- [Riemersma dither — CompuPhase](https://www.compuphase.com/riemer.htm)
- [Halftoning Methods — UT Austin (Bevans)](https://users.ece.utexas.edu/~bevans/projects/halftoning/methods.html)
- [Blue-noise mask / void-and-cluster (IS&T)](https://www.imaging.org/common/uploaded%20files/pdfs/Papers/1999/RP-0-93/1786.pdf)
- [`makeworld/dither` — algorithm reference (Go)](https://pkg.go.dev/github.com/makeworld-the-better-one/dither/v2)
