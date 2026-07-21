# Dither

A standalone macOS desktop app for image dithering. Phases 0-3 from the
planning doc (`dither-app-planning-doc.md`, next to this folder) are
confirmed working -- `cargo build --workspace` succeeded clean (only
pre-existing cosmetic warnings) as of the last round. This round (Round 3)
adds a batch of Phase 3 expansion work plus the start of Phase 4:

- Cleaned up every `egui::Panel` deprecation warning.
- 4 new node types (Invert, Downscale, Upscale (Nearest), Blend).
- A "Node Library" panel in the Node Editor -- browse every node's
  description and ports before adding it to the canvas.
- A "Pattern scale" slider in Presets mode, so dither patterns stay visible
  on high-resolution images instead of shrinking to near-invisibility.
- **Phase 4 has started:** Presets mode and the Node Editor now share one
  graph evaluation (no more two separate code paths), and there's a real
  Save Project / Open Project flow.

None of Round 3's changes have been compiled yet -- see "Known risk areas"
for what's new and unverified. Everything through Round 3 (Phase 0-3's
core) is confirmed working via your last `cargo build --workspace`.

**Round 4 (this round)** responds to your node-editor usability feedback
and expands the node system a lot further:

- **View controls** for the canvas: Zoom In/Out/Reset buttons, with zoom
  clamped to a sane range -- a discoverable, reliable fallback for
  "the canvas isn't scrollable" and "zooming resizes the nodes weirdly."
  See "Canvas navigation" below for the full story on what that's about.
- **10 new node types**, covering everything you asked for: multi-level
  grayscale dithering, a clustered-dot halftone pattern, a custom math
  expression node, color nodes for duotone (non-black-and-white) dithering,
  and 4 glitch/randomness nodes. Full list below.
- **The Node Library is now a real drag-and-drop carousel**: each card is
  a small mockup of the actual node (colored title strip, real port names
  with color-matched dots), and you can drag a card straight onto the
  canvas instead of only clicking "Add."

**Round 5 (this round)** responds directly to your feedback that Round 4's
navigation fix didn't actually work, plus more node requests:

- **Canvas navigation, take two**: since the drag-to-pan gesture apparently
  isn't working at all (not just a trackpad-ambiguity issue), the toolbar
  now has explicit Pan Left/Right/Up/Down buttons that write straight to
  `pan_zoom.pan` -- no gesture handling involved, so this is guaranteed to
  work regardless of whatever's wrong with the drag gesture itself. Zoom
  range is also tightened (`0.4x-2.5x` -> `0.6x-1.6x`) to reduce (not
  eliminate -- see below) the node-layout-deformation-at-zoom issue.
- **Fixed the oversized Image Input carousel card**: every card in the
  Node Library now has a fixed size instead of sizing itself to content,
  so no card (regardless of template, port count, or description length)
  can end up taller than the rest. The description text also moved from
  always-visible inline text to a hover tooltip.
- **A Split node** and **a Composite node**, the "one output to two blocks"
  and "two paths into one" nodes you asked for.
- **8 more image-processing nodes** researched from general node-based
  compositing tools (Blur, Sharpen, Edge Detect, Brightness/Contrast,
  Gamma, Hue/Saturation/Value, Vignette, Flip/Rotate) plus 2 pattern
  generators (Checkerboard, Gradient) -- full list below.

**Round 6 (this round)** traced the actual `egui_node_editor` library
source for the first time (previous rounds relied on docs.rs/web search),
which explains several things definitively instead of guessing at them:

- **Found the real reason drag-to-pan "just selects"**: it only works with
  a *middle-mouse-button* drag, confirmed straight from the library's own
  code. A left-button drag on empty canvas starts a box-selection instead
  -- not a bug, and not fixable here short of forking the library. The
  toolbar hint text now says so plainly instead of implying it should work.
- **Fixed the pan buttons' icons not rendering** -- they were Unicode arrow
  characters outside whatever glyph range egui's default font embeds;
  swapped for plain text labels (Left/Right/Up/Down).
- **Fixed dropped nodes landing in the corner instead of under the
  cursor** -- found and used the exact screen-to-graph coordinate formula
  the library itself uses when placing a node from its own right-click
  menu.
- **Added hover tooltips on canvas nodes**, not just carousel cards --
  found a real extension point (`top_bar_ui`) in the library for this.
- **5 new pattern nodes**: Stripes Pattern, Pattern Expression (a custom
  pattern from a formula), Pattern Warp and Domain Warp (deform a pattern
  or an image with a sine wave -- the "deforming checkerboards" ask), and
  Scanlines.
- **5 new type-crossing nodes**: Pattern Preview and Image To Pattern
  (see/make Pattern data as/from an Image), Number, Color To Scalar, and
  Scalar To Color -- plus Blend's mix and Vignette's strength now accept
  an optional Scalar override input, so Scalar is actually wireable
  in the graph, not just a demo type.

**Please run `cargo build --workspace` again.**

**This folder is the project root** -- `Cargo.toml` and `crates/` live
directly here (this was originally nested one level deeper; it's since
been flattened).

## Important: Phase 3 is the highest-risk change so far -- read this first

The sandbox this was written in has no Rust toolchain and no network access
to install one, so nothing past Phase 0/1 has actually been compiled. Phase
0/1 (`dither-core` + `dither-app`) *is* confirmed working -- you already
built it. Phase 2 (`dither-graph`) was written carefully and is a smaller,
self-contained crate, but is still unverified.

**Phase 3 carries extra risk beyond the usual "unverified code" caveat: it
required bumping `eframe`/`egui` from 0.27 to 0.34**, because `egui_node_editor`
(the node-editor library, chosen last session for being native to the
Rust/egui ecosystem) has no version compatible with 0.27 -- even its oldest
release needs egui 0.30+. That's a real jump across a UI framework's minor
versions, on top of integrating an unfamiliar third-party crate whose exact
API I confirmed piece-by-piece from its docs.rs pages rather than from
hands-on use. Concretely, this means:

- Everything in `dither-app` that touches `egui`/`eframe` directly (not just
  the new node editor code) is now at risk of needing small fixes, even
  though it worked fine on 0.27 -- version bumps across a UI framework this
  actively developed sometimes rename or reshape widget APIs.
- The `egui_node_editor` integration in `node_editor.rs` is new code against
  an API I've only read documentation for, not compiled against. Several
  specific method/field names were confirmed via docs.rs (see the risk list
  below for which ones weren't).

Expect this to take more than one round of "paste me the error, I'll fix it"
compared to Phase 0-2. That's normal for a change this size -- just flagging
it up front rather than downplaying it.

### Round 2: the 3 errors from your first `cargo build --workspace`, fixed

Your first build of Phase 3 turned up exactly 3 compile errors (plus some
non-blocking deprecation warnings), all fixed now:

1. `impl eframe::App for DitherApp` was missing `ui` -- eframe 0.34 renamed
   the `App` trait's per-frame method from `update(&mut self, ctx, frame)` to
   `ui(&mut self, ui: &mut egui::Ui, frame)`. Fixed by renaming the method in
   `app.rs` and deriving `ctx` via `top_ui.ctx().clone()` at the top.
2. `main.rs`'s `run_native` closure returned `Box<dyn App>` directly, but
   eframe 0.34's `AppCreator` expects
   `Result<Box<dyn App>, Box<dyn Error + Send + Sync>>`. Fixed by wrapping in
   `Ok(...)`.
3. `node_editor.rs`'s `bottom_ui` match wasn't exhaustive --
   `EditorNodeTemplate::OrderedDither` wasn't listed in the catch-all arm
   alongside `Grayscale`/`RandomThreshold`. Fixed by adding it.

The deprecation warnings (`TopBottomPanel`/`SidePanel::show` vs.
`show_inside`, `SidePanel::min_width`) are still there -- they're warnings,
not errors, so left alone for now to keep this round's diff focused.

**Two new things were also added this round, both unverified like the rest
of Phase 3:**

- **A new "Modulated Diffuse" algorithm + two presets** (`Modulated Diffuse`
  and `Modulated Diffuse (Fine)`), inspired by the reference images you sent
  -- see "New: Modulated Diffuse" below for what it is and isn't.
- **Presets now seed the Node Editor.** Clicking any preset in Presets mode
  now also rebuilds the Node Editor tab's graph to match -- see "New:
  presets seed the Node Editor" below.

### Round 3: expanded Node Editor + Pattern scale + Phase 4 start

Everything below is new this round, on top of the confirmed-working Phase
0-3 base:

**Deprecation cleanup.** Every `egui::Panel` warning from the last build
(`TopBottomPanel`/`SidePanel` -> `Panel::top/bottom/left/right`,
`.show(ctx, ...)` -> `.show_inside(ui, ...)`, `.min_width()` ->
`.min_size()`) is fixed, confirmed against egui 0.34's actual docs.rs page
for `Panel` (not inferred). `eframe::App::ui` now receives its `Ui`
directly from eframe and threads it down into `presets_ui` and
`NodeEditorScreen::ui`, rather than each panel re-deriving a `Context` and
showing itself at the "top level" -- this is the same `show_inside`
pattern `node_editor.rs` already used successfully.

**4 new node types** (`dither-graph`'s `NodeKind`, wired into the editor):

- **Invert** -- flips black/white (RGB channels only, alpha untouched).
- **Downscale** -- shrinks by an integer factor via box-filter averaging.
- **Upscale (Nearest)** -- grows by an integer factor via nearest-neighbor
  (deliberately blocky, no smoothing -- smoothing would erase a dither
  pattern `Downscale` was used to coarsen).
- **Blend** -- the graph's first multi-image node: cross-fades two Image
  inputs (`a`, `b`) by a mix amount, e.g. to combine two different dither
  styles' outputs.

Downscale/Upscale are also what backs the new Pattern scale slider (see
below) -- they're genuinely useful on their own in the Node Editor too,
chained around any dither node to coarsen its pattern.

**Node Library panel** ("node carousel"). Node Editor mode now has a
scrollable left-side panel listing every node template with a one-line
description and its input/output port names (color-coded to match the
wire colors), each with an "Add to Canvas" button. This is the "carousel"
functionality you asked for -- I built it as a browsable list rather than
a literal swipeable carousel widget, since a list shows every node's ports
at a glance without needing to swipe through them one at a time, but the
goal (see what a node does and connects to before committing to adding
it) is the same. The right-click canvas finder still works too, for
anyone who prefers it.

**Pattern scale slider** (Presets mode sidebar, 1x-32x). High-resolution
source images were diffusing/thresholding at native pixel scale, so the
dither pattern could shrink to near-invisible fine grain -- exactly the
problem you flagged. This slider now dithers at a downsampled resolution
and blocks the result back up with nearest-neighbor, so the pattern reads
as coarser and stays visible. Implemented as two graph nodes (`Downscale`
right after Image Input, `UpscaleNearest` right before Image Output)
spliced into whatever preset chain is loaded -- not a separate code path,
see Phase 4 below.

**Phase 4 has started: Presets mode and the Node Editor are unified.**
Previously, clicking a preset called `dither_core::apply_preset()` *and
separately* called `load_preset()` to keep the Node Editor tab in sync --
two code paths that could drift apart (e.g. a feature like the scale
slider only reaching one of them). Now `DitherApp::apply()` only calls
`load_preset()`, evaluates the graph once, and reads the result straight
back out for Presets mode's own preview/export. Presets mode is now
genuinely just a curated one-click front end onto the same graph engine
the Node Editor uses.

**Save Project / Open Project.** New buttons in the top bar. Save writes
the current graph -- every node's template, position, and parameters, plus
every connection and the source image's file path -- to a `.json` project
file (`project.rs` has the format). Open rebuilds the graph from that file
and reloads the source image from its saved path (pixel data itself isn't
embedded in the file, only re-read from disk on open). This is the first
real piece of Phase 4's "Save Project" goal from the original roadmap --
not yet done: a dedicated `.ditherproj` extension/icon, or storing images
inline for portability if the source file moves.

**Please run `cargo build --workspace` again and send back whatever errors
come up -- there's a lot of new surface area this round, so don't be
surprised if it takes another round or two.**

### Round 4: canvas navigation, 10 new nodes, drag-and-drop carousel

#### Canvas navigation

`egui_node_editor`'s canvas (like every editor in this family) already
supports panning by dragging empty canvas space and zooming with the
scroll wheel -- but on a Mac trackpad, a two-finger scroll gesture reads
as *zoom* by default rather than pan, which is almost certainly what "the
canvas isn't scrollable" was running into. Separately, node widgets in
this style of editor are laid out by egui's normal immediate-mode layout
at whatever size the zoom transform scales the node to -- at zoom levels
far from 1.0, that layout math visibly stops looking right (spacing and
wrapping breaks down). That's an inherent quirk of how these node editors
render, not something introduced by our code, and not something fixable
without replacing the rendering approach entirely.

Two changes address this within that constraint:

- **Zoom In / Zoom Out / Reset View buttons** in a new toolbar at the top
  of the Node Editor tab -- a discoverable way to navigate that doesn't
  depend on the right trackpad gesture.
- **Zoom is clamped to `0.4x..=2.5x`** (`self.state.pan_zoom.zoom`), so it
  can't reach the extreme values where node layout visibly falls apart.
  This mitigates the widget-resize problem; it can't fully eliminate it.

This relies on `GraphEditorState` having a public `pan_zoom: PanZoom {
pan: Vec2, zoom: f32 }` field -- confirmed via a web search that surfaced
this library family's actual struct definition, not fetched directly from
`egui_node_editor`'s own docs page (which didn't return readable content
this round), so slightly lower confidence than the "verified from docs.rs"
tier elsewhere in this file. If `pan_zoom` doesn't exist or is named
differently, this is an easy, localized fix once the compiler points at it.

#### 10 new node types

Covering everything from your list -- multi-bit/grayscale dithering, a
different pattern-generation family, custom per-pixel math, color for
non-black-and-white dithering, and glitch/randomness:

- **Quantize (N-level)** -- multi-level ("grayscale"/N-bit) error-diffusion
  dithering. Same kernel-based diffusion as Error Diffusion, but
  quantizing to a chosen number of levels instead of forcing pure
  black/white -- `levels = 2` reproduces plain binary dithering exactly.
- **Clustered-Dot Pattern** -- a halftone-style Pattern generator (feeds
  Ordered Dither exactly like Bayer Pattern does), where thresholds grow
  outward from the matrix center instead of dispersing like Bayer's
  crosshatch -- the "growing blob" look of real halftone screens. A
  simplified construction (rank-by-distance-from-center), not an
  angled-screen print halftone, but the same qualitative look.
- **Math Expression** -- runs a user-typed formula over every pixel's
  luminance. Variables: `l` (luminance), `x`/`y` (normalized position).
  Functions: `sin cos abs sqrt floor ceil min max pow clamp`. Backed by a
  small hand-written parser in `dither_core::dither::expr` rather than a
  third-party expression-eval crate -- deliberately, since that parser's
  entire implementation is visible and reviewable in one file, versus
  integrating an unfamiliar crate's API blind (the same reasoning as
  everything else in this project that can't be compiler-checked before
  being handed off).
- **Solid Color** -- a constant color (no inputs), for feeding Duotone or
  future color-consuming nodes.
- **Sample Color** -- extracts a color from an image: either the average
  color of the whole thing, or a nearest-pixel sample at a normalized
  point you choose.
- **Duotone** -- the "dual-tone dithering" node. Maps a black/white (or
  grayscale) dither mask through two colors -- shadow color at luminance
  0, highlight color at luminance 1 -- so any dither pattern in this app
  can come out in two colors of your choosing instead of only black and
  white. Its two color inputs are optional: wire a Solid Color or Sample
  Color node in to override, or just use the color pickers on the node
  itself.
- **Channel Shift** -- classic "RGB split" glitch: shifts each color
  channel by its own pixel offset.
- **Pixel Sort** -- sorts contiguous runs of pixels (within a brightness
  threshold band) by luminance, along rows or columns -- the well-known
  "pixel sorting" glitch look (after Kim Asendorf's technique).
- **Block Displace** -- datamosh-style glitch: randomly displaces
  fixed-size blocks of the image, seeded for reproducibility.
- **Noise Overlay** -- adds random per-pixel luminance noise, seeded.

All ten are Image -> Image (or -> Pattern / -> Color, per the list above)
and slot into the graph exactly like every existing node -- chain a glitch
node or two before any dither node, for instance, to distort the source
before it's dithered.

#### Drag-and-drop carousel

The Node Library panel's cards are no longer plain text -- each one now
renders as a small mockup of the real node (a tinted title strip using
the node's primary port color, plus its actual input/output port names
next to color-matched dots, same colors the real canvas wires use), and
you can drag a card straight onto the canvas instead of only clicking
"Add" (still there as a no-drag fallback). Built on egui 0.34's own
drag-and-drop API (`ui.dnd_drag_source` / `ui.dnd_drop_zone`), confirmed
directly against egui's own drag-and-drop demo source rather than
inferred -- higher confidence than the pan/zoom item above.

One scope note: a dropped node lands at the same running fallback
position the "Add" button already used (nudged slightly each time),
*not* precisely under wherever you dropped it. Computing the exact
graph-space position under the cursor would mean depending on
`egui_node_editor`'s pan/zoom transform math, which isn't confirmed from
its docs -- landing near the drop point via the existing safe fallback
was the lower-risk trade-off.

One more thing: the project file format bumped to **version 2** this round
(`ProjectNode` gained many new required fields for the 10 new node types).
Any `.json` project you saved in Round 3 won't open in this build -- it'll
fail with a clear "unsupported version" error rather than silently
misreading it. Given this app is still pre-1.0 and under active
development, that's an acceptable trade-off versus writing migration code
for a format that's likely to keep changing for a while yet; worth
revisiting once the node system settles down.

New files this round, alongside the ones from Round 3: `dither-core/src/
dither/{quantize,halftone,expr,glitch,color}.rs` (one module per feature
area above -- quantize = multi-level dithering, halftone = clustered-dot
matrix, expr = the math parser, glitch = the 4 glitch nodes, color =
Duotone/Sample Color/average-color helpers).

**Please run `cargo build --workspace` again and send back whatever comes
up.**

### Round 5: real pan buttons, fixed carousel cards, Split/Composite + 10 more nodes

#### Canvas navigation, take two

Round 4 shipped Zoom In/Out/Reset buttons on the theory that the built-in
drag-to-pan gesture was just hard to discover (or ambiguous on a
trackpad). Your feedback was that panning "still doesn't work" -- which
means either the library's drag-to-pan genuinely doesn't fire in this
version/setup, or something else (possibly the `dnd_drop_zone` wrapper
Round 4 added around the canvas for the carousel's drag-and-drop) is
eating the drag gesture before the canvas sees it. Rather than keep
guessing at which, the toolbar now has explicit **Pan Left / Right / Up /
Down** buttons alongside Zoom, each one directly mutating
`self.state.pan_zoom.pan` on click. This doesn't depend on any pointer
gesture at all -- ours or the library's -- so it's guaranteed to work
regardless of what's actually wrong with dragging. If you want, once
this build is confirmed working we can go back and actually track down
why drag-to-pan itself doesn't fire; for now the buttons are the reliable
path.

Zoom's clamp also tightened from `0.4x..=2.5x` to `0.6x..=1.6x`. This is
still damage control, not a fix, for the node-widget-layout-at-zoom
problem described below -- just a narrower range where it's less bad.

#### Fixed the oversized Image Input carousel card

The Node Library's cards previously sized themselves to their content
(title strip + port list + description text), so a template with a
longer description or more ports would render taller than its
neighbors -- and something about that (most likely the always-visible,
variable-length description text wrapping unpredictably inside
`dnd_drag_source`'s inner `Ui`) was making the Image Input card render
much taller than the rest. Rather than chase that specific rendering
quirk, every card now gets a fixed footprint (`CARD_SIZE`, currently
210x92) via `Ui::allocate_exact_size` + `Ui::new_child`, so **no card's
size can depend on its content, its position in the list, or which frame
it's drawn on** -- the whole class of bug goes away, not just this one
instance of it. Port lists longer than 3 entries are truncated with a
"+N more" marker instead of growing the card, and the description text
moved from always-visible inline text to a hover tooltip on the card.

This uses `Ui::new_child`/`UiBuilder` (egui 0.34's child-`Ui`-with-a-
fixed-`max_rect` API), confirmed directly from egui 0.34.0's own docs.rs
pages for `Ui` and `UiBuilder` -- both methods and their signatures are
real and present in this version, same "verified from docs.rs" confidence
tier as the drag-and-drop API from Round 4.

#### Split and Composite: the two "combine/branch paths" nodes you asked for

- **Split** -- one image input, two identical outputs (`out_a`/`out_b`).
  Worth noting: this is a convenience node, not a required one. Looking at
  how connections are modeled (`InputRef` references a source node, not a
  "wire" with a consumer limit), a single output can already drive any
  number of input wires directly -- you can wire one node's output into
  several other nodes' inputs without Split at all. Split exists purely
  for visual/organizational clarity when a canvas gets crowded with wires
  crossing everywhere from one busy output.
- **Composite** -- two image inputs, one output, with a blend-mode dropdown
  (Add, Multiply, Screen, Difference, Max, Min, Average). This *is*
  required for "combine two paths into one": an input port can only carry
  one wire, so merging two branches needs an explicit node. The existing
  Blend node already covered a plain crossfade; Composite covers the rest
  of the common paint-program blend modes on top of that.

#### 10 more nodes from general node-based image tools

Researched from the kind of node you'd find in Blender's compositor,
TouchDesigner, or Substance Designer -- general image-processing building
blocks to combine with the dithering-specific nodes already here:

- **Blur** -- separable box blur (radius in pixels).
- **Sharpen** -- unsharp-mask sharpen (amount + blur radius).
- **Edge Detect** -- Sobel edge-magnitude detector, output as a grayscale
  image; useful for dithering just an image's outlines, or as a mask
  feeding Duotone.
- **Brightness / Contrast** -- straightforward adjustment before dithering.
- **Gamma** -- gamma correction.
- **Hue / Saturation / Value** -- HSV-space color adjustment.
- **Vignette** -- radial darkening toward the corners.
- **Flip / Rotate** -- flip horizontal/vertical, or rotate in 90-degree
  steps (rotation swaps width/height).
- **Checkerboard** -- a two-color checkerboard pattern generator, no
  inputs needed (useful for testing a chain, or as a Composite layer).
- **Gradient** -- a linear gradient between two colors, no inputs needed.

All ten are plain per-pixel or small-neighborhood loops in
`dither-core/src/dither/{filters,composite,generators}.rs`, same style as
every other algorithm in this project -- no new third-party dependencies.

One more format bump: projects saved in Round 4 (**version 2**) won't open
in this build -- the format bumped to **version 3** for the same reason as
last time (`ProjectNode` gained more required fields). Same trade-off as
before: a clear "unsupported version" error rather than migration code for
a format still actively changing.

**Please run `cargo build --workspace` again and send back whatever comes
up.** This is another large round (12 new node types across `dither-core`,
`dither-graph`, and `dither-app`), so budget for a few iterations same as
Round 4.

### Round 6: real answers instead of guesses, custom/deforming patterns, type-crossing nodes

This round's research was different from every prior one: instead of
docs.rs pages (often empty for `egui_node_editor` specifically) or web
search summaries, `egui_node_editor`'s actual source came back readable
from docs.rs's source-view pages this time (`ui_state.rs`, `editor_ui.rs`,
`traits.rs`). That let several things move from "best guess, flag as
moderate confidence" to "read the exact code and confirmed it directly" --
called out per item below.

#### Why drag-to-pan "just selects" (found, not fixed)

Straight from `editor_ui.rs`'s `draw_graph_editor_inside_zoom`:

```rust
if r.dragged() && ui.ctx().input(|i| i.pointer.middle_down()) {
    self.pan_zoom.pan += ui.ctx().input(|i| i.pointer.delta());
}
```

Panning only ever happens on a **middle-mouse-button** drag. A left-button
drag on empty canvas instead starts `ongoing_box_selection` (a marquee
selection box) -- exactly the "just selects" behavior you saw. Most
trackpads have no middle button at all (no combination of taps/clicks
maps to one on macOS by default), so for a trackpad user this gesture is
realistically never going to fire. This isn't a bug in this app's code,
and there's no reasonable fix on our side short of forking the library to
change what gesture starts a pan -- so the toolbar's hint text now says
this plainly instead of implying drag-to-pan should just work. The Pan
buttons remain the reliable path; scroll-to-zoom is unrelated and, as you
found, does work correctly already.

#### Pan button icons

Last round's Left/Right/Up/Down buttons used Unicode arrow characters
(U+2190 etc.) that didn't render. The near-certain cause: egui's default
embedded font doesn't include that glyph range, so the buttons showed
empty boxes. Swapped for plain ASCII text labels ("Left", "Right", "Up",
"Down"), which every font can render.

#### Dropped nodes now land where you drop them

Also found directly in `editor_ui.rs`, in the code that places a node
created from the library's own right-click "add node" menu:

```rust
self.node_positions.insert(
    new_node,
    node_finder.position.unwrap_or(cursor_pos) - self.pan_zoom.pan - editor_rect.min.to_vec2(),
);
```

That's the exact formula for converting a screen position into the
graph-space coordinates `node_positions` stores: `graph_pos = screen_pos
- pan_zoom.pan - editor_rect.min`. Using that same formula for a carousel
drop (instead of the running fallback position from Rounds 4-5) is what
makes a dropped card land under the cursor. Two details worth flagging:
`editor_rect` is captured as `ui.max_rect()` immediately before calling
`draw_graph_editor` on the same `ui`, matching what the library computes
for itself internally; and the formula deliberately does *not* divide by
`pan_zoom.zoom` -- reading the same source confirmed that node placement
in this library isn't scaled by zoom at all. "Zoom" here only swaps in a
larger `Style` (bigger fonts/spacing) via `show_zoomed`, not a true
coordinate-space transform -- which is also *why* zooming visibly
deforms node layout instead of cleanly scaling it (documented as a
suspected-but-unconfirmed limitation in Round 4; now confirmed).

#### Hover tooltips on canvas nodes

`NodeDataTrait` (found in `traits.rs`) has a `top_bar_ui` hook -- default
no-op, called in each node's title row on the actual canvas, right
alongside the node's name. Overriding it to show a small "(i)" label with
`.on_hover_text(description)` puts the same blurb the carousel already
had directly on placed nodes, answering the hover-tooltip request without
guessing at an unofficial API.

#### 5 new pattern nodes ("custom and deforming patterns")

- **Stripes Pattern** -- a line/stripe threshold Pattern at any angle
  (0=vertical, 90=horizontal, anything else=diagonal), with a phase
  offset to shift the lines. Feeds Ordered Dither like Bayer does.
- **Pattern Expression** -- the Pattern-generator equivalent of Math
  Expression: types a formula (vars `x`/`y`, same function set) evaluated
  over each cell of a small tileable grid -- the "custom pattern" node.
- **Pattern Warp** -- deforms an *existing* Pattern (Bayer, Stripes, a
  custom expression, whatever's wired in) by sampling it back from a
  sine-displaced coordinate. This is the "deforming checkerboards" ask
  applied to pattern data specifically.
- **Domain Warp** -- the same sine-displacement idea applied to a full
  Image instead of a Pattern -- run a Checkerboard or Gradient generator
  through this for a wavy/deformed version, or use it on a photo for a
  heat-shimmer look.
- **Scanlines** -- literal CRT-style scanlines (darkens every Nth row or
  column), distinct from a Pattern-based approach -- a direct Image
  filter.

#### 5 new type-crossing nodes

You asked for more ways to cross different input/output types. Since
Pattern, Color, and Scalar didn't have much to convert between yet:

- **Pattern Preview** (Pattern -> Image) -- renders any Pattern's
  threshold grid as a visible grayscale image at a size you choose, so
  you can actually *see* what a pattern generator or Pattern Warp
  produces instead of only judging it by its dithered output.
- **Image To Pattern** (Image -> Pattern) -- the reverse: downsamples a
  photo's luminance into a small block-averaged threshold grid, i.e.
  "make a custom dither screen out of this picture."
- **Number** (-> Scalar) -- a constant number source.
- **Color To Scalar** (Color -> Scalar) -- extracts a color's luminance.
- **Scalar To Color** (Scalar -> Color) -- builds a grayscale color from
  a number.

None of these were useful without something to actually plug a Scalar
into, so **Blend's `mix` and Vignette's `strength` both gained an
optional Scalar override input** (`mix_input`/`strength_input`) --
unwired, they behave exactly as before (using the slider value); wired,
whatever's connected overrides the slider, using the same
optional-input-with-fallback-default shape `Duotone`'s Color inputs
already established. That's what makes Number/Color To Scalar actually
demonstrate cross-type wiring in practice rather than being conversions
with nowhere to plug in.

One more format bump: projects saved in Round 5 (**version 3**) won't
open in this build -- bumped to **version 4**, same reasoning and
trade-off as every prior bump.

### Round 7 bugfix: `warp_scale` field collision (from your `cargo build` report)

Your compiler output showed 7 duplicate-field errors, all one root cause:
Round 6 reused the field name `warp_scale` for Pattern Warp/Domain Warp's
new "distortion scale" parameter, not realizing `ModulatedDiffuse` already
had its own field with that exact name. Fixed by renaming only the new
one to `distort_scale` everywhere it's used (struct declaration,
defaults, the on-canvas UI, save/load, and the two `reevaluate()` arms
that build `PatternWarp`/`DomainWarp`), leaving `ModulatedDiffuse`'s
original `warp_scale` untouched. Verified via `Grep` that every remaining
`warp_scale` reference belongs to `ModulatedDiffuse` and every
`distort_scale` reference belongs to `PatternWarp`/`DomainWarp`, with no
overlap. This project's `EditorNodeData` struct is now 50+ fields across
7 rounds of additions with a deliberate field-reuse convention (see the
Round 6 section above) -- worth grepping for a name before adding a new
field to it, since this is exactly the kind of collision that convention
risks.

### Round 7: displacement warp, real color dithering, chunk sampling, scanline fix

Four requests this round, three concrete fixes/features plus a proposal
list (below) for you to pick from:

- **Scanlines redesigned with a thickness control.** The old
  `scanlines()` only ever drew single-pixel-wide lines
  (`coord % spacing == 0`) -- on anything but a small/zoomed-in image
  that reads as faint speckling, not a scanline look, which is almost
  certainly why it "didn't work as expected." It now takes both
  `spacing` (distance between line starts) and `thickness` (how many of
  those pixels are actually darkened, clamped to `spacing` so lines
  can't overlap into a solid fill) -- `dither_core::dither::filters::scanlines`.
- **Displace Image / Displace Pattern** (new nodes) -- warps one
  Image/Pattern using a second Image/Pattern's brightness as a
  displacement map, the effect you described ("warps the section up or
  down, or closer/farther apart, thicken/thin"). The two work
  differently because Image and Pattern data have different shapes:
  - **Displace Image** is the classic Photoshop-style Displace filter --
    the map's *red* channel pushes pixels horizontally, its *green*
    channel pushes them vertically, both centered on mid-gray (no push).
    See `dither_core::dither::filters::displace`.
  - **Displace Pattern** can't split into red/green (a Pattern is one
    scalar per cell), so it instead reads the map's local *gradient*
    (a finite difference between neighboring cells) -- flat regions of
    the map don't move anything, areas where the map is changing quickly
    push cells apart along that slope, which is what produces the
    bulging/thickening/thinning look near the map's edges rather than a
    uniform diagonal shift. See `dither_core::dither::patterns::displace_grid`.
  - These are deliberately separate from Round 6's Pattern Warp/Domain
    Warp, which deform by a fixed sine formula -- Displace is driven by
    whatever second image/pattern you feed it instead, so the warp shape
    itself can come from a photo, a generated pattern, anything.
- **Color Dither** (new node) -- real *color* dithering, as requested.
  Every dithering node up to now (Error Diffusion, Quantize, Ordered
  Dither, ...) reduces to grayscale/luminance first and only re-adds
  color afterward via Duotone. Color Dither instead runs the same
  error-diffusion quantization algorithm independently on R, G, and B,
  each channel diffusing its own error to its own neighbors, so the
  output keeps real hues. `levels` controls tone-steps *per channel*
  (2 = each channel pure on/off, an 8-color output). See
  `dither_core::dither::quantize::color_dither`.
- **Sample Color's chunk/block averaging.** Point-sampling used to read
  exactly one nearest pixel, which the request called out as a problem
  ("pixel-chunk color extraction instead of only specific pixel") -- a
  single noisy or anti-aliased pixel right at the sample point could
  dominate the result. Added a `Chunk radius` field: `0` keeps the old
  single-pixel behavior, anything higher averages a
  `(2*radius+1)`-square block centered on the sample point instead. See
  `dither_core::dither::color::sample_color_chunk`.

Format bump again: projects saved in Round 6 (**version 4**) won't open
in this build -- bumped to **version 5** (new fields: `scanline_thickness`,
`sample_chunk_radius`, `displace_x_strength`, `displace_y_strength`,
`displace_amount`).

**Please run `cargo build --workspace` again and send back whatever comes
up.**

#### Proposed nodes for you to approve or reject (not yet built)

You asked for 10-20 more node ideas to pick from, grounded in real,
named techniques rather than invented ones. None of these are built yet
-- say which ones (if any) you'd like added and they'll go in next round.

**Color/palette**
1. **Yliluoma Positional Dithering** -- Joel Yliluoma's arbitrary-palette
   ordered dithering algorithm: picks a weighted mix of N palette colors
   per pixel using a Bayer threshold matrix, tuned to look better than
   naive nearest-color ordered dithering against a small/odd palette.
2. **Palette Extract (k-means or median-cut)** -- derives an N-color
   palette from an input image automatically, output as a `Palette`
   value (the wire type already exists in `dgraph::Value` but nothing
   produces one yet) -- feeds a future palette-aware dither node.
3. **Palette Quantize** -- maps every pixel to its nearest color in an
   explicit palette (from Palette Extract, or a small hand-typed list),
   no dithering, just posterization to real colors.
4. **Blue Noise Dither** -- ordered dithering against a blue-noise
   threshold texture instead of Bayer's crosshatch -- much less
   visually structured/repetitive than Bayer at the same coarseness.
5. **Hue Rotate** -- rotates every pixel's hue by a fixed angle,
   distinct from HSV Adjust's shift-toward-a-target behavior.
6. **Color Balance** -- classic shadows/midtones/highlights color
   grading, split by luminance range rather than a single global shift.

**Region / chunk sampling**
7. **Palette From Region** -- like Sample Color's chunk mode, but
   outputs multiple dominant colors from a region instead of one
   average -- a simple built-in "extract a palette from part of an
   image" tool.
8. **Mosaic / Cell Average** -- like Downscale but keeps the original
   resolution, filling each cell with its average color (the "big flat
   color blocks" look, distinct from Downscale+Upscale's blockiness).
9. **Kuwahara Filter** -- an edge-preserving smoothing filter that
   flattens noise/detail within regions while keeping edges sharp,
   giving a painterly abstraction look; a widely-used real technique
   (Blender's compositor added one recently for the same reason).

**Warp / deform (building on this round's Displace)**
10. **Pinch/Bulge** -- a classic radial lens-distortion warp (pinch
    inward or bulge outward from a center point), no map input needed,
    just a center + strength + radius.
11. **Ripple** -- concentric circular waves from a center point (distinct
    from the existing Domain Warp's diagonal sine and Modulated
    Diffuse's scanline-shaped waves).
12. **Perspective Skew** -- a 4-corner perspective transform, useful for
    faking a "on a surface" look before dithering.

**Glitch / generative (extending Round 5's Channel Shift/Pixel Sort/Block Displace)**
13. **Slice Glitch** -- cuts the image into horizontal bands at random
    heights and offsets each band left/right independently -- a
    different, very common glitch-art look from Block Displace's 2D
    block jitter.
14. **Bit Crush** -- reduces color depth by literal bit-masking
    (`value & mask`) rather than even redistribution like Quantize --
    produces the harsher color-banding look of old/broken hardware.
15. **Voronoi Cells** -- fills the image with flat colors from randomly
    scattered seed points' nearest-neighbor regions -- a stained-glass/
    crystallized look, and a genuinely different pattern-generation
    technique from anything currently in the graph.

**Utility / organizational**
16. **Crop** -- crops to a fixed rectangle; currently there's no way to
    work on a sub-region of an image at all.
17. **Tile** -- repeats an image N times horizontally/vertically, useful
    for previewing whether a Pattern-derived dither actually tiles
    cleanly at full scale.
18. **Levels** -- remaps black/white/gamma input points to output points
    per channel, the standard "Levels" tool from photo editors, more
    flexible than the existing single-value Brightness/Contrast/Gamma
    nodes.
19. **Threshold (hard)** -- a plain hard black/white cutoff at a chosen
    luminance, with no dithering at all -- useful on its own or as a
    mask generator for Composite.
20. **Emboss** -- a directional edge-relief filter (distinct from Sobel
    Edge Detect's non-directional magnitude-only output), the classic
    "carved relief" look.

### Round 8: all 20 proposed nodes, Clean Up layout, Ctrl/Option-drag pan

You approved all 20 proposals -- all built this round, plus two more asks
from the same message (a "Clean Up" auto-layout button, and Ctrl/Option-
drag panning).

**All 20 nodes are in.** The `Palette` wire type (yellow) existed in
`dgraph::Value` since early on but nothing produced or consumed one until
now -- **Palette Extract** and **Palette From Region** (median-cut color
extraction, whole image or just a region) are the first nodes to output
one; **Palette Quantize** (nearest-color, no dithering) and **Yliluoma
Palette Dither** are the first to consume one. A few honesty notes on
what's an approximation rather than a textbook implementation:

- **Yliluoma Palette Dither** is a *simplified, greedy* version of
  Yliluoma's arbitrary-palette positional dithering algorithm, not a
  byte-for-byte port -- it builds each pixel's candidate-color mix by
  greedily adding one palette color at a time (whichever brings the
  running average closest to the target), rather than searching for an
  optimal proportion the way the original does. Visually similar for
  reasonable palette sizes, slower to converge to a truly optimal mix.
- **Blue Noise Pattern** approximates blue noise (blur white noise, then
  rank into an even `[0,1]` spread) rather than running true void-and-
  cluster generation -- meaningfully less structured than Bayer at the
  same size, but not as evenly separated as a proper blue-noise texture.
- **Perspective Skew** is a single-slider keystone shear (row-by-row
  horizontal shift), not a full 4-corner arbitrary perspective transform
  -- kept to one parameter instead of 8.
- **Color Balance** applies its shadows/midtones/highlights shift
  identically to R/G/B (3 sliders), not the 9-knob per-channel-per-range
  version some photo editors offer.
- **Levels** is likewise a single global black-point/white-point/gamma
  remap applied to all three channels, not per-channel.

Everything else (**Hue Rotate, Mosaic, Kuwahara Filter, Pinch/Bulge,
Ripple, Slice Glitch, Bit Crush, Voronoi Cells, Crop, Tile, Threshold
(Hard), Emboss**) is implemented as described in the proposal list
above. Following this project's established field-reuse convention,
most of these new nodes reuse existing `EditorNodeData` fields for their
parameters rather than adding new ones with duplicate meaning (e.g.
Pinch/Bulge and Ripple both reuse `warp_amount`/`sample_x`/`sample_y`;
Slice Glitch and Voronoi Cells both reuse `block_seed`) -- safe since
these fields are per-node-instance, and it's what kept a 20-node round
from ballooning `EditorNodeData` by 50+ fields. Only concepts with no
existing analog (Color Balance's 3 sliders, Crop's 4 corners, Bit
Crush's bit count, Threshold's cutoff, Perspective Skew's amount,
Palette Extract/Region's color count) got new fields.

Format bump again: projects saved in Round 7 (**version 5**) won't open
in this build -- bumped to **version 6**.

**"Clean Up" button**, next to "Reset View" in the toolbar: auto-arranges
every node into left-to-right columns by topological depth (Image
Input/generator-style nodes with no wired inputs land in column 0,
everything else lands one column past its deepest input), stacking each
column top-to-bottom in the editor's existing draw order so a repeat
clean-up is stable rather than shuffling nodes around on every click.
Also resets pan/zoom to default so the fresh layout starts fully
visible. Walks connections the same way `save_project` already does (by
port name via `ports()`), so it needed no new unverified library API.

**Ctrl/Option-drag pan.** Round 6 found (and documented) that
`egui_node_editor`'s own pan only triggers on a middle-mouse-button drag
-- a real library limitation, not fixable by changing what this app's
code does with the library's own interaction handling. This round works
around it a different way: rather than trying to make the *library*
recognize a new gesture, the app now reads raw pointer state itself
(position, modifiers, delta) once per frame and applies the pan
directly when Ctrl (or Option/Alt) is held during a left-drag over the
canvas -- entirely independent of what the library does with that same
drag. The trade-off: the library still sees an ordinary left-drag on
empty canvas and starts its own box-selection, so you may see a
selection-box outline flash for the duration of the drag. It selects
nothing (there's nothing under an empty-canvas drag) and clears itself
on release, so it's a harmless visual artifact rather than a functional
bug -- a small price for trackpad-friendly panning without forking the
library.

### Round 9: a universal Convert node, and Displace's map ports now take Image or Pattern

Two asks: "converter blocks that convert one input into a different
output... choose from a dropdown", and "maps should accept images or
patterns."

**New node: Convert.** One node, two dropdowns (From/To, any of Image/
Pattern/Color/Scalar/Palette -- 25 combinations including same-type
passthrough), rather than needing a dedicated node per type pair. The
existing single-purpose conversion nodes (Image To Pattern, Pattern
Preview, Color To Scalar, Scalar To Color) are all still there unchanged,
for anyone who'd rather have a fixed node on the canvas -- Convert is an
additional, more flexible option, not a replacement.

This needed something the app hadn't done before: a port whose *type*
changes after the node already exists on the canvas. `egui_node_editor`
0.10.0 has no dedicated "retype a port" call -- fetched `graph_impls.rs`
directly from its docs.rs source this round and confirmed the only way
is `remove_input_param`/`remove_output_param` followed by
`add_input_param`/`add_output_param` with the new type. Usefully,
`remove_input_param`/`remove_output_param` already drop any now-
incompatible existing connection as part of removing the port (it's
right there in the source: `self.connections.retain(...)` filtered to
exclude the removed port), so switching a Convert node's From/To after
it's already wired up safely disconnects the mismatched wire rather than
leaving something invalid dangling. This is `retype_input_port`/
`retype_output_port` in `node_editor.rs`.

**Displace Image's and Displace Pattern's "map" port** now uses the same
mechanism: a small "Map port type" dropdown lets you switch that one
port between Image and Pattern (defaulting to each node's original type,
so nothing changes unless you touch the dropdown). `compute()` on both
nodes was already only one step from handling either -- a Pattern fed
into Displace Image's map gets rendered to a same-size grayscale image
first; an Image fed into Displace Pattern's map gets downsampled into a
same-size grid first -- same conversions Convert itself uses elsewhere.

One caveat worth knowing: `add_input_param`/`add_output_param` always
*append* to a node's port list, so retyping a port that isn't already
the last one on its node would visually move it to the bottom. Every
port this is used on (Convert's only input, Displace's last input) is
already last, so it doesn't show up here -- just something to watch for
if this mechanism gets reused on a node with more ports later.

Format bump again: projects saved in Round 8 (**version 6**) won't open
in this build -- bumped to **version 7**.

### Round 10: customizable pattern generators (Stripes bands/spacing/thickness, plus shared invert/binarize/contrast on all five)

Ask: "make the patterns more customizable, like with the stripes have
options to make just pure black and white bands, adjust distance and
spacing, thickness, etc. and do the same sort of thing for all the
pattern generators."

**Stripes Pattern** got three new controls:

- **Pure black/white bands** (a checkbox) switches its output from the
  original smooth `0..1` ramp to a hard-edged step -- each band is fully
  black or fully white, no gradient between them.
- **Spacing** is the repeat distance between bands, in cells -- separate
  from the grid's overall `size` now, so the pattern can repeat several
  times across the grid instead of always fitting exactly one cycle
  (which is what "adjust distance between scan lines" was pointing at
  for Stripes specifically).
- **Thickness** is the on-band's width in cells (used in hard-edge mode
  -- there's no edge to place it against in smooth-ramp mode, so it's
  disabled there and the UI says so).

Under the hood: `stripes_matrix` in `dither-core`'s `patterns.rs` now
projects in absolute cell coordinates rather than normalizing by grid
size first, so `spacing`/`thickness` mean the same thing regardless of
`size`.

**All five pattern-generator nodes** (Bayer Pattern, Clustered-Dot
Pattern, Stripes Pattern, Pattern Expression, Blue Noise Pattern) got
the same three shared knobs, since Bayer/Clustered-Dot/Blue Noise don't
have a "spacing between bands" concept the way Stripes does (they're
recursive/procedural constructions, not a repeating line pattern) but
still needed *some* way to become "pure black and white" and more
adjustable in general:

- **Invert** flips every threshold value (`1 - v`).
- **Pure B/W** binarizes the whole matrix at a **Threshold** cutoff --
  the general-purpose hard-edge option for generators that are
  inherently graded (this is how Bayer/Clustered-Dot/Blue Noise get a
  "pure black and white" mode even though they don't have bands to make
  crisp).
- **Contrast** pushes every value toward (>1.0) or away from (<1.0) the
  middle before the binarize step, so you can sharpen the transition
  without fully committing to a hard cutoff.

This is one new function, `apply_pattern_adjustments` in `patterns.rs`,
called from all five nodes' `compute()` after building their own raw
matrix -- one shared implementation rather than five copies of
invert/threshold logic drifting apart. All four new fields default to
"no change" (`invert: false, binarize: false, threshold: 0.5,
contrast: 1.0`), so existing projects render identically once
reopened.

Format bump again: projects saved in Round 9 (**version 7**) won't open
in this build -- bumped to **version 8**.

### Round 11: a new Bars image generator (Round 10 didn't fully solve the "clean bars" ask)

Feedback on Round 10: Stripes Pattern's spacing/thickness controls
still weren't giving clean, solid bars at arbitrary spacing across the
image -- "the lines are segmented and the spacing is super limited."

That's a real architectural limit, not a bug to tune away. **Stripes
Pattern outputs a `Pattern`**, dither-graph's small tileable threshold-
matrix type -- the same shape Bayer/Clustered-Dot/Blue Noise use, built
for feeding Ordered Dither. Its `size` is the *matrix* dimensions (a
handful to a few dozen cells), and Round 10's `spacing`/`thickness` are
also in matrix cells. To see it as a picture at all, something (Pattern
Preview, or Convert to Image) has to resample that small matrix up to
the canvas size -- which is exactly what segments/aliases fine spacing
or odd angles: you're stretching a coarse grid, not drawing bars
directly.

**New node: Bars.** An `Image`-source generator (same family as
Checkerboard and Gradient), not a Pattern -- it rasterizes every output
pixel directly against the full canvas, so `spacing`/`thickness` are
exact pixel counts with no upper limit and no resampling seam. Controls:
canvas size, angle, spacing (pixels between bar starts), thickness
(on-band width in pixels), edge softness (0 = pure hard black/white
edge; >0 anti-aliases each edge over that many pixels, useful mainly at
non-0/90 angles where a hard per-pixel step would otherwise stair-step),
and the two colors. `dither_core::dither::generators::bars` is the
implementation -- one function, evaluated per-pixel, no grid to tile.

Worth knowing: **Checkerboard already worked this way** (full-resolution,
exact pixel `cell_size`, no tiling artifacts) -- if solid checkerboard
squares are what you're after, that node already does it; nothing new
needed there. Bars is the missing counterpart for solid line bars.
Stripes Pattern itself is unchanged and still exists for its actual job
-- feeding Ordered Dither a threshold matrix -- Round 10's spacing/
thickness/hard-edge controls are still useful there, just not as a
substitute for a real image generator.

Format bump again: `ProjectNode` gained one new field, `bars_softness`
(everything else Bars needs reuses existing fields: canvas size,
colors, angle/spacing/thickness). Projects saved in Round 10
(**version 8**) won't open in this build -- bumped to **version 9**.

### Round 12: Color Grid and Mask, two new nodes applied together

Two asks in one message, both implemented in full this round.

**New node: Color Grid.** Image -> Image. Samples color at a regular
grid of points across the image (`interval` pixels apart, each point
averaged over a `sample radius`-pixel block -- the same block-average
sampling `Sample Color`'s `chunk_radius` already does, reused here),
then recolors the whole image area by area: every output pixel takes
the color sampled from whichever grid cell it falls under. That's the
"outputs a color that varies depending on the pixel requested and
outputs the color for the radius/area it falls under" part. Two more
controls tie it back to the source image, per the request: `brightness
mix` modulates the sampled color by the *source* pixel's own
luminance (0 = sampled color untouched, 1 = fully multiplied by the
source's brightness, so shadows in the original darken the recolored
result and highlights keep the sampled color at full strength), and
`opacity` blends the recolored result back against the original image
(0 = unchanged, 1 = fully replaced). `dither_core::dither::color::
color_grid` is the implementation -- one grid of cached sample colors,
looked up per output pixel, no separate node needed for the sampling
step vs. the recoloring step.

**New node: Mask.** `(Image, Image, Image|Pattern) -> Image`. The
standard mask compositing operation: two image inputs (`a`, `b`) plus
a third `mask` input whose brightness controls the per-pixel blend --
bright mask paints through `b`, dark mask keeps `a`, gray blends
smoothly between them. An `Invert mask` checkbox flips it. The `mask`
port is switchable between Image and Pattern (a "Mask port type"
dropdown), reusing the exact same port-retyping mechanism Displace's
"map" port already established in Round 9 -- a mask can come from a
photo, a generated Bars/Checkerboard/Gradient image, or a Pattern
(Bayer, Stripes, Pattern Expression, ...) converted on the fly, same as
Displace's map. `dither_core::dither::color::mask_blend` is the
implementation; this is functionally different from the existing
`Composite` node (fixed global blend modes: Add/Multiply/Screen/...)
and `Blend` (a single global mix scalar) -- Mask is the only one of the
three where the blend amount varies per pixel, driven by a third image.

Both nodes reuse existing `EditorNodeData` fields where the parameter
shape matched (`sample_chunk_radius` for Color Grid's sample radius,
`blend_mix` for its opacity, `map_is_pattern` for Mask's switchable
port) -- only three genuinely new fields needed adding:
`color_grid_interval`, `color_grid_brightness_mix`, `mask_invert`.

Format bump again: projects saved in Round 11 (**version 9**) won't
open in this build -- bumped to **version 10**.

### Round 13: Phase 5 (GPU acceleration) and Phase 7 (animated GIF support), both started

You asked to apply the roadmap's next 2 phases; confirmed that meant
Phase 5 and Phase 7 (there's no Phase 6 in this project's numbering --
it was never used). Both are large, open-ended roadmap items rather
than single features, so both are honestly scoped as **started**, not
complete -- same convention this README already uses elsewhere (Phase
3/4 were both introduced as "started" too, and grew over several
rounds).

**Phase 5: GPU acceleration, started -- Ordered Dither only.**
`dither-graph` gained a new seam for this without giving up its
headless/hardware-agnostic design: a `GpuAccelerator` trait
(`dither-graph/src/gpu.rs`) that `dither-app` implements using a
standalone, compute-only `wgpu` context (`dither-app/src/gpu.rs`) --
its own `Instance`/`Device`/`Queue`, independent of whatever backend
eframe itself uses to render the UI. `Graph::evaluate` gained an
`evaluate_with_gpu(id, Option<&dyn GpuAccelerator>)` sibling (the
original `evaluate` still exists unchanged, calling it with `None`, so
nothing that already used `Graph::evaluate` -- including every
existing test -- needed to change). `NodeKind::compute` now takes that
same optional accelerator; only `OrderedDither`'s arm actually looks at
it, every other one of the 70+ node kinds ignores the parameter
entirely.

Ordered Dither was picked as the first (and, this round, only)
accelerated operation because it's embarrassingly parallel -- every
output pixel depends only on its own luminance and the tiled pattern
value at that position, unlike error-diffusion's or blur's neighbor-
dependent kernels -- making it the simplest correct compute shader to
write. The WGSL shader does exactly what the existing CPU function
does (same modulo-tiled pattern lookup, same `<` comparison), so
results should be pixel-identical whether the GPU path ran or not --
every method on `GpuAccelerator` returns `Option` specifically so any
GPU-side failure (no adapter, device lost, ...) transparently falls
back to the CPU function rather than erroring the node or the graph.
There's a new "GPU acceleration" checkbox in the Node Editor toolbar,
automatically disabled if no GPU adapter was available at startup.

Genuinely unverified this round -- there's neither a Rust toolchain nor
a GPU in the sandbox this was written in. `wgpu`'s exact API surface for
a couple of details (`ComputePipelineDescriptor`'s `entry_point` type,
whether `cache` is required) has shifted across versions; if your
`cargo build` flags either, it's a small mechanical fix, not a design
problem -- paste the error and it'll get fixed fast.

**Phase 7: animated GIF support, started -- Node Editor mode only.**
Image Input can now load a `.gif` file: every frame gets decoded (via
the `gif` crate directly, composited onto a full-canvas buffer per
frame since GIF frames are often smaller than the overall canvas) and
stored on the node, with a new frame scrubber in its controls to
preview how any individual frame dithers through the current graph.
"Export Animated GIF..." runs *every* decoded frame through the
current graph in turn and re-encodes the results as a new animated
GIF, preserving each frame's original display delay exactly (kept in
GIF's own native hundredths-of-a-second unit throughout, never
converted to milliseconds and back).

Scope note: this is Node Editor mode only. Presets mode has its own
separate, simpler Open Image/Export Image flow (`app.rs`, predates
Phase 4's unification of the two modes' *evaluation* logic, but never
had its own multi-frame concept) -- extending that to GIFs too is
future work, not done this round. GIF frame data is also deliberately
*not* saved in project files (same policy this app already has for a
plain image source's pixel data -- only paths are saved); reopening a
project with a GIF source needs the file reloaded.

Also honest about what's *not* handled: GIF's disposal methods beyond
"leave the previous frame's pixels in place" (`Background`/`Previous`)
aren't implemented, so a GIF that specifically relies on either for its
visual effect may not decode pixel-perfectly -- it'll still decode into
a valid, playable frame sequence, just not always an exact one. This
covers the overwhelming majority of real-world GIFs.

No project format bump this round -- neither phase touched
`ProjectNode`'s saved fields (GPU acceleration is a runtime toggle, not
per-node state; GIF frames are deliberately unsaved, as above).

### Round 14: Sensor nodes + per-pixel modulation

Two follow-up requests arrived mid-round: first, a way to modulate a
warp node's strength by some other per-pixel value (e.g. pinch harder
in dark areas), which meant adding "sensor" nodes that read a
per-pixel/per-area value plus math functions to reshape that reading;
second, a request to expand sensors beyond brightness and extend the
modulation mechanism to more nodes.

**Sensor node** (`dither_core::dither::sensors::SensorKind`) reads one
of seven measurable qualities from an image -- Brightness, Saturation,
Hue, Red, Green, Blue, or Edge Contrast -- normalized to `[0, 1]` per
pixel (`area <= 1`) or block-averaged over `area x area` pixels, same
"coarser but more stable" tradeoff Mosaic/Color Grid already use for
their own block sampling. Saturation/Hue are computed locally in
`sensors.rs` rather than reusing `filters.rs`'s private
`rgb_to_hsv`/`hsv_to_rgb` -- this codebase's established convention is
to tolerate small per-file duplicates of tiny helper math rather than
widen an existing function's visibility for one new caller.

**A dedicated Modulation wire type** (`dither_graph::Value::Modulation`,
`EditorDataType::Modulation` in the editor) carries this reading --
deliberately *not* Image, per feedback partway through this round: an
Image is lossy `u8` RGBA and reads as "a picture", while Modulation
stays `f32` end-to-end and reads as "a field of numbers meant to drive
another parameter". Sensor's own "image" input (what it reads from) is
still a normal Image -- only its output changed.

**Sensor has two outputs.** A follow-up request asked for the source
image back as a second port, splice-able directly without a separate
Split node just to keep the original image flowing alongside a
modulation reading branched off it -- which meant teaching the graph
engine about multi-output nodes for the first time (every node kind
before this had exactly one output; `Split`'s two ports were always
just the same single value fanned out under two names). `InputRef`
gained a real `output` index, `Graph::eval_output` now computes and
caches a node's primary (`compute`) and secondary (`compute_secondary`)
outputs together whenever it's (re)evaluated, and `resolve_input` in
the editor resolves a wire's output index from the upstream port's
actual add order in `build_node` rather than always assuming `0`.
Sensor's second output ("image") is its own source image passed
through unchanged, not a rendering of the reading itself -- for that,
`Convert` still turns a Modulation field into a viewable Image (or
vice versa) same as its other conversions. This is additive and
backward compatible: `compute_secondary` returns `None` for every node
kind except `Sensor`, and requesting a nonexistent secondary output
falls back to the primary value rather than erroring.

**Sensor Adjust** reshapes a sensor reading (or any Modulation field)
with gain, a gamma curve, box-blur smoothing, and invert, applied in
that fixed order so combining them stays predictable. It's not tied to
any one sensor kind.

**Modulation ports.** Pinch/Bulge, Ripple, and Noise Overlay each
gained an optional "modulation" Modulation input that per-pixel-
multiplies the node's own scalar (strength/amplitude/noise amount).
Staying optional was an explicit requirement: leaving it unwired
reproduces the exact old uniform behavior, and wiring the wrong type
in is a normal type-mismatch error, not a required connection. Vignette
was considered and rejected as a fourth candidate -- it already has
its own distinct global strength-override mechanism (`strength_input`),
and adding a second, different "override strength" input to the same
node would just be confusing. The resampling technique (nearest-
sampled, proportional to the modulation source's own resolution) is
the same one `color::mask_blend` already uses, duplicated per-file
(`filters.rs`, `glitch.rs`) rather than shared, per this codebase's
small-helper convention.

`ProjectFile` stays at version 11 (not a second bump within the same
round): `ProjectNode` gained `sensor_kind`/`sensor_area`/`sensor_gain`/
`sensor_gamma`/`sensor_invert` (Sensor Adjust also reuses `blur_radius`
for its smoothing radius); the modulation ports themselves are wires,
carried by `ProjectConnection`, not new saved scalar fields. v1-v10
project files are rejected outright by the version check rather than
guessed at.

### Round 15: per-parameter Modulation inputs, a Monitor node

Two requests this round: modulation inputs on more nodes' *individual*
parameters (not just one shared strength), each hidden behind a
collapsible drawer until clicked open; and a new Monitor node that
splices into a Modulation line and reports its min/max.

**Per-parameter Modulation.** `dither_core::dither::filters::gamma`,
`hue_rotate`, `threshold_hard`, `brightness_contrast`, `color_balance`,
and `levels` each gained one `Modulation` parameter per scalar argument
(9 new ports total across the 6 nodes), following the exact pattern
`pinch_bulge`/`ripple`/`noise_overlay` already established: an
`Option<(&[f32], u32, u32)>` that per-pixel-multiplies its own
parameter, `None` reproducing the old uniform behavior exactly. A
`mod_slice` helper in `dither-graph/src/node.rs` collapses the
now-repetitive `optional_modulation(...).as_ref().map(...)` boilerplate
at each of the 9 call sites. **Deliberately not every node with a
variable** -- see "what it deliberately doesn't do yet" below for which
kinds were left out and why (mostly: no obvious per-pixel-multiply
semantics for a geometric/structural parameter like a blur radius or a
block size).

**The collapsible drawer** turned out to only partially match what was
asked: the six nodes' `bottom_ui` now has a `CollapsingHeader` labeled
"Modulate", collapsed by default (egui persists its own open/closed
state per node id, no new `EditorNodeData` field needed), listing each
parameter's port name. But the Modulation *ports themselves* stay
present on the node's edge whether or not the drawer is open -- `Node`'s
port list in `egui_node_editor` is fixed at `build_node` time, and
actually adding/removing ports on every toggle (mirroring
`retype_input_port`'s remove-then-readd trick) risked silently
dropping a modulation wire the moment someone collapsed the drawer,
which felt like the wrong trade for a purely cosmetic feature. Worth
revisiting with a compiler in hand to verify the port-churn is safe.

**Monitor** (`dgraph::NodeKind::Monitor`) is a Modulation -> Modulation
identity node -- it doesn't touch the value passing through it at all.
Its `bottom_ui` instead reads a `monitor_range: Option<(f32, f32)>`
field on its own `EditorNodeData`, refreshed after every `reevaluate()`
call by a new pass that checks `dgraph::Graph::cached` (a new public
accessor exposing whatever `Graph` last computed and cached for a given
node id) for every Monitor node in the graph, computing min/max over
its `ModulationMap`'s data if present. `None` (shown as "(not
evaluated)") covers both "never wired into the active output's chain"
and "stale/dirty" -- `Graph::cached` deliberately returns `None` for
a dirty node rather than a stale number. `monitor_range` is transient,
not saved in `ProjectNode` (same treatment as GIF frame data).

**On "apply the rest of the remaining phases in the plan":** this
project's roadmap only ever numbered two phases as not-yet-done --
Phase 5 (GPU acceleration) and Phase 7 (there's no Phase 6) -- both
already started in Round 13. Everything else in "what it deliberately
doesn't do yet" below (preview downscaling, palette-aware dithering,
embedding source pixels in project files, and now the modulation-drawer
port-hiding and modulation-parameter coverage gaps from this round) are
known gaps, not formally numbered phases from the original planning
doc. Given how much this round already touched, none of those were
additionally started -- flagging them here rather than picking one
arbitrarily.

### Round 16a: node connectivity audit + a categorized carousel

You handed me a large batch (video I/O + keyframing, dynamic per-variable
port dropdowns, location-based modulation, math nodes, a meshing audit,
under-connected-node analysis, live-preview optimization, node-ordering
guarantees, and a categorized carousel). That's several rounds of work,
so I'm sequencing it and starting with the two lowest-risk, most
foundational pieces: the analysis (which tells me what to fix before
adding more nodes) and the carousel categories. The remaining features
are staged into their own rounds (see the task list).

**Carousel categories.** The Node Library was one flat scroll of all 74
nodes. It's now grouped into twelve collapsible sections
(`NodeCategory`), ordered roughly as a pipeline reads: Sources ->
Patterns -> Dither -> Color & Tone -> Palette -> Blur & Stylize ->
Distort & Warp -> Glitch -> Modulation -> Combine -> Utility -> Output.
`EditorNodeTemplate::category()` is an exhaustive match (adding a node
kind won't compile until it's filed), so the grouping can't silently
drift out of sync with the node set. Sections default to open; egui
remembers each one's collapsed state across frames.

**Meshing / connectivity findings (from a static audit of every node's
port types).** These are the honest results; the fixes for the first two
are the next round's work, not this one's:

- **Scalar and Modulation don't meet.** Numeric parameters take
  `Modulation` inputs, but the only constant-number source (`Number`)
  outputs `Scalar`, and the only spatial field source (`Sensor`) is the
  sole producer of `Modulation`. So today a modulation input can *only*
  be driven by a live sensor reading -- you can't feed it a constant, a
  simple computed value, or a hand-built gradient. This is the single
  biggest meshing gap. Round 16b closes it with (a) spatial modulation
  *source* nodes (linear / radial / noise fields that output
  `Modulation` directly, i.e. location-based values that change across
  the image) and (b) simple math nodes (add / subtract / multiply /
  divide / min / max / mix) that operate on `Modulation`, so signals can
  be combined and shaped before they drive a parameter.
- **Color and Scalar are near dead-ends.** `Color` is consumed only by
  `Duotone` (plus the `ColorToScalar` bridge); `Scalar` only by
  `ScalarToColor`. They're wired-in but have very few destinations --
  the math nodes above (and letting more nodes accept a `Color`/`Scalar`
  where it makes sense) is the fix, also 16b.
- **Everything else meshes as expected.** `Image` and `Pattern` are both
  richly produced and consumed; the Palette cluster (Extract/FromRegion
  -> Quantize/Dither) is self-contained and correct; the Modulation
  chain (Sensor -> SensorAdjust -> Monitor -> parameter) type-checks
  end to end.

**Node ordering / "apply in any order."** This already holds
structurally and I verified why: the graph is a DAG evaluated in
dependency order from each node's `input_refs()`, and every image-domain
node has the identical `Image -> Image` shape. So any chain of them can
be reordered freely (Blur then Levels vs. Levels then Blur, etc.) and
each still applies -- ordering is defined by how you wire the nodes, not
by any fixed global sequence. Nothing needed changing here; the concern
was already satisfied by the DAG design.

**Live-preview optimization (identified, staged to 16e).** Two concrete
wins, both real but invasive enough that I want the compiler in the loop
before shipping them:
  1. `Graph::eval_output` deep-clones a node's cached `Value` on *every*
     read, including the full RGBA `Buffer` -- so one upstream node
     feeding three downstream nodes clones its whole image three times
     per evaluation. Wrapping cached values in `Arc` makes those reads
     pointer-copies instead. This is the largest single perf cost in the
     current evaluator.
  2. There's no preview-resolution cap: dragging any slider re-runs the
     entire graph at full source resolution. A "preview at reduced size,
     export at full size" toggle would make live dragging dramatically
     smoother on large images.

### Round 16b: location-based modulation sources + simple math nodes

This closes the biggest meshing gap the 16a audit found -- that a
modulation input could only ever be driven by a live `Sensor`. Two new
nodes, both filed under the Modulation carousel category:

**Field** (no input -> Modulation) is a *location-based* modulation
source: it emits a `width x height` field whose value varies with pixel
*position*, in one of three shapes -- Linear (a ramp along an angle),
Radial (rings out from a center), or Angular (a pinwheel sweep). Each has
angle / phase / scale / center controls, and the repeat uses a symmetric
triangle wave so tiling stays seamless. Wire it straight into any
modulation port to drive that parameter differently across the frame (a
gradient of blur strength, a radial threshold falloff, a swept hue), with
no image needed. See `dither_core::dither::sensors::field_generate`.

**Mod Math** ((Modulation a, Modulation b) -> Modulation) combines two
modulation fields with a simple op -- add, subtract, multiply, divide,
min, max, average, or difference -- then blends the result back toward
`a` by a `mix` amount. Either input can be left unwired, in which case a
per-input constant slider stands in as a flat field. That single fallback
detail is what makes this also the bridge the audit called for: leave `a`
wired and `b` unwired to offset/scale one field by a constant, or feed a
constant into a modulation line that previously had no constant source.
The two inputs may be any size (including the `1x1` of a constant) --
each is nearest-sampled onto the output grid before the op, so a
hand-built Field and a full-resolution Sensor reading combine without you
matching their sizes. See `dither_core::dither::sensors::mod_math`.

Everything is wired end to end: `dither-core` functions (`field_generate`,
`mod_math`, plus the `FieldKind`/`ModOp` enums), `dither-graph`'s
`NodeKind::Field`/`NodeKind::ModMath`, and the editor's templates, ports,
category, inline UI, save/load, and re-evaluation. `Field` reuses the
image generators' `gen_width`/`gen_height` for its output size; the rest
are dedicated fields. Project format bumped to **v12** (new saved fields),
so v11 and earlier files are rejected by the version check rather than
loaded with silent defaults.

**What's still staged (not done this round).** 16c (dynamic dropdown
ports that actually show/hide per-variable modulation inputs on click),
16d (video I/O + keyframing), and 16e (the live-preview perf work) are
their own rounds. 16c in particular manipulates the exact
`add_input_param`/port-rebuild machinery this round just extended, so
it's deliberately held until this round compiles clean -- stacking two
unverified port-structure changes at once would make any build failure
much harder to pin down. Nothing here has been through `cargo build` yet.

### Round 16c: the Modulation drawer now actually shows/hides the ports

Round 15's "Modulate" panel was cosmetic -- it listed the ports but they
were always physically present on the node. This replaces it with a real
toggle. Each of the six per-variable-modulation nodes (Gamma, Hue Rotate,
Threshold Hard, Brightness/Contrast, Color Balance, Levels) now starts
with its Modulation input ports **hidden**, and a "> Modulation inputs
(show)" button at the bottom of the node adds them on click; clicking
again ("v Modulation inputs (hide)") removes them. This is done through
the same `add_input_param`/`remove_input_param` machinery the Convert and
Displace nodes already use to retype ports at runtime.

The one real hazard here -- silently dropping a wire when a port
disappears -- is handled explicitly: **hiding is guarded**. If any of the
node's modulation ports is currently wired, the toggle refuses to
collapse and sets a status message ("Disconnect the modulation wires
before hiding these inputs.") instead. So you can never lose a connection
by collapsing a drawer; you have to unwire it yourself first. Revealing
is always safe (it only adds ports).

Because the ports genuinely exist or not depending on this state, the
drawer's open/closed flag (`show_modulation`) is saved per node and
round-trips through the project file: on load, a node saved with its
drawer open has its modulation ports rebuilt before connections are
reapplied, so saved modulation wiring survives a save/reopen. Project
format bumped to **v13** for that one new field. The static `ports()`
table (used by the carousel preview and the save-connection walk) still
lists all the modulation ports as *available*; the save walk simply skips
any that aren't currently present, which -- combined with the collapse
guard -- means a hidden drawer never has a wire to skip anyway.

### Round 16d: generic modulation gating + wider coverage (batch 1)

Two things. First, the plumbing that decides which nodes *can* be
modulated is now generic: `build_node` and project-load append a node's
Modulation ports from a single shared block driven by
`EditorNodeTemplate::modulation_ports()`, instead of each node repeating
the gating. Adding modulation to a new node is now just: list its ports
in `modulation_ports()` and `ports()`, add the `Option<InputRef>` fields
+ core-function support, and wire `reevaluate`. That's what makes rolling
this out to every variable tractable.

Second, batch 1 of that rollout: **HSV Adjust** (hue / saturation /
value), **Sharpen** (amount), and **Bit Crush** (bits) now have hidden
modulation drawers just like the original six. Bit Crush's is a good
example of location-based modulation doing something visible -- a Field
or Sensor driving `mod_bits` makes some regions of the image coarser and
more banded than others.

Coverage is now 9 modulatable node kinds' worth of drawers plus the three
always-on warp/overlay ports. This is the first of several batches;
remaining variables (geometric ones like blur radius, crop, tile, warp
strength, seeds, and the rest of the tonal set) come in following rounds
until every variable is covered, compiling between each batch.

### Round 16d batch 2: Scanlines, Emboss, Domain Warp

Three more nodes got hidden modulation drawers: **Scanlines** (line
strength), **Emboss** (relief strength), and **Domain Warp** (warp
amount). Domain Warp shares its editor arm with Pattern Warp, so the
drawer is shown only for Domain Warp -- Pattern Warp works in the pattern
domain and has no per-pixel modulation.

Modulatable coverage is now 12 node kinds. Still to come (per the "every
variable" goal), in following batches: the geometric/structural
parameters -- Blur/Sharpen(done)/Kuwahara/Mosaic radius, Crop, Tile,
Downscale/Upscale factor, Channel Shift, Block Displace, Pixel Sort,
Perspective Skew, Voronoi, Displace strengths -- plus remaining tonal
ones (Quantize levels, Color Grid, Vignette, the generators). Those need
per-node handling (a per-pixel "blur radius" or "tile count" means
recomputing structure per region, not just a scalar multiply), so each
batch stays small and compile-checked.

### Round 16d batch 3: Color Grid, Modulated Diffuse

**Color Grid** (brightness mix + opacity) and **Modulated Diffuse** (line
scale + warp scale) now have hidden modulation drawers. Modulatable
coverage: 14 node kinds. Modulated Diffuse is a nice example -- driving
`mod_warp` with a brightness Sensor makes the moire lines bulge more where
the image is bright.

**On finishing "every single variable":** the remaining uncovered
parameters are almost all *geometric/structural* -- blur/kuwahara/mosaic
radius, crop bounds, tile counts, resize factors, displacement strengths,
pixel-sort thresholds, channel-shift offsets, seeds. These don't have a
clean per-pixel meaning (a "blur radius" that's different at every pixel
means rebuilding the blur kernel per pixel; a per-pixel "tile count" or
"seed" isn't well-defined). They can be done, but each needs a bespoke
spatially-varying algorithm rather than the uniform scalar-multiply the
tonal nodes use -- so they'll come as individually-designed additions, not
a blanket pass, and some may end up as "blend between two settings by the
field" rather than a true continuous parameter. The clean tonal/effect
set is now essentially complete.

### On Video I/O (16d) and live-preview perf (16e)

Both are still their own rounds and intentionally not folded into this
modulation work: video I/O + keyframing is a large feature (project-format
changes, a timeline UI, frame decode/encode), and the perf work
(`Arc`-wrapping cached values in the evaluator, plus a preview-resolution
cap) edits the core evaluation loop -- stacking either on top of an
unverified modulation batch would make build failures hard to isolate.
They're queued next once this compiles clean.

### Round 16e: live-preview downscale (done)

The interactive preview now has a **Preview quality** dropdown (Full /
Half / Quarter) in the Node Editor's preview panel. At Half or Quarter,
every Image Input's source is box-downscaled *before* the graph runs, so
a slider drag re-evaluates the whole graph on 1/4 or 1/16 the pixels --
the single biggest interactive-speed win, and exactly what makes the
per-frame cost of Round 16d's multi-frame work tolerable.

Crucially, this only affects the on-screen preview. `reevaluate_scaled`
takes a downscale factor; the live preview passes the dropdown's value,
but every export/one-shot path -- Export Image (via preset apply),
project load, and the animated-GIF frame export -- passes `1`, so
**saved output is always full resolution** regardless of the preview
setting. The panel says so when a reduced quality is selected.

What was *not* done here (deliberately): the deeper evaluator change of
`Arc`-wrapping cached values to avoid deep-cloning image buffers on every
graph edge. That touches the core `compute`/cache signatures across the
whole engine, and the preview downscale delivers most of the interactive
win at a fraction of the risk. It's noted as a future optimization rather
than attempted blind.

### Round 16d: video I/O + keyframing (needs a codec decision first)

This one isn't a silent batch -- it forks on a real dependency choice, so
it's called out rather than half-built:

- **True video files (mp4/mov)** require an actual video codec. In Rust
  that means linking **ffmpeg** (via `ffmpeg-next`/`video-rs`) -- a heavy,
  platform-specific native dependency that can fail to build on a given
  machine. Adding that blindly could break your `cargo build`, so it's
  not something to slip in without your say-so.
- **Codec-free path (recommended):** the app *already* has a frame-
  sequence pipeline -- the GIF support loads every frame, lets you scrub
  them, and re-runs each through the graph on export. Round 16d can build
  on that instead: load/export **PNG image sequences** (a folder of
  frames) and add **parameter keyframing** across the timeline (animate a
  node's value between keyframes; combine with the modulation system for
  "animated + spatially varying" effects). No new native dependency, and
  it reuses the frame-scrubber and export machinery already here.

The keyframing UI + data model is itself a sizable feature (a timeline,
per-parameter keyframes, interpolation, and save/load), so it's its own
focused round. 16e landed first precisely because that per-frame speed is
what makes rendering a whole sequence practical.

### Round 16d: true video processing (lives in the `video_edition/` fork)

Video processing is **not** in this stable app. It lives in a separate,
self-contained fork at **`video_edition/`** so the experimental video code
can't destabilize this known-good version. To use it:

```sh
cd video_edition
cargo run --release -p dither-app   # this copy has the Video panel
```

See `video_edition/README-VIDEO.md`. This directory (the stable app) has
had the video feature and its library split reverted out; it builds and
behaves exactly as it did before video was attempted.

The rest of this section describes how the video edition works.

In its Node Editor, the right-hand panel has a **Video** section:

1. **Load Video...** -- pick a clip; the app extracts its frames and loads
   the first one as your graph's source image.
2. **working frame** slider -- scrub to any frame to build/tune your graph
   on a representative moment.
3. Build your node graph as usual (it's applied to the loaded frame live).
4. **Render Video...** -- pick an output path; the app runs your exact
   graph over every frame and re-encodes to an `.mp4` (original audio
   preserved).

**No new build dependency.** Video uses the system **`ffmpeg`/`ffprobe`**
binaries by *shelling out* to them (`brew install ffmpeg`), not by linking
ffmpeg -- so nothing about your `cargo build` changes, and ffmpeg is only
ever touched when you actually load or render a video. If it's not
installed, the app just says so in the status line.

**It's your real graph, unchanged.** Rendering feeds each extracted frame
through the same evaluation path the live preview uses
(`set_primary_source_image` + a full-resolution render), so what you tuned
on one frame is exactly what every frame gets -- there's no separate video
code path to drift out of sync. Pair this with Round 16e's Preview quality
control to keep graph-editing snappy on big frames; the final render is
always full resolution.

(The earlier standalone `dither-video` CLI was folded into the app and is
no longer part of the build; `dither-app` still exposes a library face in
`lib.rs`, which is what made reusing the engine headlessly clean.)

Current limitation: the render runs on the UI thread, so the window is
unresponsive while a long clip encodes (the status line shows start/finish).
Backgrounding it with a progress bar is a natural follow-up.

### Next: keyframing / parameter curves over the video (planned, 16f)

The natural companion to video is animating parameters over time, which
fits the modulation system cleanly. The plan (its own round, so it lands
compile-checked): a **Curve** node that outputs a *time-based* Modulation
-- a value you shape with control points on a little graph spanning the
video's duration, so a parameter can ramp/ease/bounce as the video plays.
It works by injecting a "current time" (0..1) into evaluation: the app's
video render advances it per frame, and the working-frame scrubber sets it
while you're editing. Because
a Curve's output is just another Modulation, it plugs into any parameter's
modulation drawer and can be *combined* with the spatial Field/Sensor
fields via Mod Math -- i.e. "this parameter eases up over the video **and**
is stronger where the image is bright." That's the keyframing model you
described; it's queued as the next focused round on top of this video
foundation.

## Build & run

You'll need Rust installed (via [rustup](https://rustup.rs)) on your Mac.

```sh
# Run the GUI app
cargo run --release -p dither-app

# Run the whole workspace's tests, including the new dither-graph tests
# that prove the node engine reproduces the hardcoded presets
cargo test --workspace
```

First build will take a minute or two (egui/eframe pull in a fair number of
dependencies). Subsequent builds are incremental and much faster.

## What's here

```
dither_app/                    project root (this folder)
  Cargo.toml                    workspace manifest
  crates/
    dither-core/                 UI-agnostic library: Buffer type + algorithms
      src/
        buffer.rs                 the Buffer type (RGBA8 image data)
        dither/
          mod.rs                   Preset enum + apply_preset()
          error_diffusion.rs        generic kernel-based diffusion (Floyd-Steinberg,
                                     Atkinson, Jarvis-Judice-Ninke, Stucki, Sierra)
          ordered.rs                Bayer matrix generation + ordered dithering
          random.rs                 white-noise threshold dithering
          wave.rs                   NEW: Modulated Diffuse -- luminance-warped
                                     wavy scanline dithering
        presets.rs                 serializable preset descriptors (JSON export)
        resize.rs                  NEW: downscale_box (box-filter) / upscale_nearest,
                                     generic Buffer resizing used by the new
                                     Downscale/UpscaleNearest nodes
    dither-graph/                Phase 2: headless node graph engine
      src/
        value.rs                   the Value/PatternMatrix wire data types
        node.rs                    NodeKind (Image Input/Output, Grayscale,
                                     Bayer Pattern, Ordered Dither, Error
                                     Diffusion, Random Threshold, Modulated
                                     Diffuse, Invert, Downscale, Upscale
                                     Nearest, Blend) + compute()
        graph.rs                   Graph: add_node/set_kind/evaluate, with
                                     topological evaluation + dirty-flag caching
      tests/
        presets_via_graph.rs        proves graphs reproduce hardcoded presets,
                                     and that dirty-flag invalidation works
    dither-app/                  the GUI binary (eframe/egui)
      src/
        main.rs                    window setup, declares the app/node_editor/project modules
        app.rs                     Presets-mode UI: image load, preset list,
                                     Pattern scale slider, preview, image
                                     export, preset export, Save/Open
                                     Project buttons. apply() now reads its
                                     result from the Node Editor's graph
                                     evaluation (Phase 4 unification) rather
                                     than calling apply_preset() itself.
        node_editor.rs             Phase 3: the visual node editor screen.
                                     egui_node_editor owns the visual graph
                                     (positions, wires, widgets); this file
                                     rebuilds an equivalent dither-graph
                                     Graph from it and evaluates on change.
                                     load_preset() programmatically builds
                                     the node chain for any preset (now
                                     including scale nodes when Pattern
                                     scale > 1x). NEW: a Node Library panel,
                                     save_project()/load_project(), and
                                     primary_source_image() for Phase 4.
        project.rs                  NEW: the .json project file format
                                     (ProjectFile/ProjectNode/ProjectConnection)
                                     -- plain serde data, no editor-graph logic
  presets/                       placeholder + docs for the bundled presets folder
                                  (the real one is generated next to the built
                                  binary at runtime -- see presets/README.md)
```

## What it does right now

- Open a PNG/JPG/TIFF/BMP/WebP image.
- Click any of the 11 built-in presets (Floyd-Steinberg, Atkinson,
  Jarvis-Judice-Ninke, Stucki, Sierra, Bayer 2x2/4x4/8x8, Random Threshold,
  Modulated Diffuse, Modulated Diffuse (Fine)) to see a live black/white
  dithered preview next to the source.
- Export the result at full source resolution as PNG/JPG/TIFF/BMP.
- Export the *definition* of the selected preset (algorithm + parameters)
  as a standalone JSON file -- the seed of the real preset-sharing format
  Phase 4 will build on.
- On first launch, writes a `presets/` folder next to the executable
  containing a JSON descriptor for every built-in preset.
- A headless node graph engine (`dither-graph`) that can build
  Floyd-Steinberg, the Bayer ordered dithers, Random Threshold, and
  Modulated Diffuse by wiring together `ImageInput`, `Grayscale`,
  `BayerPattern`, `OrderedDither`, `ErrorDiffusion`, `RandomThreshold`,
  `ModulatedDiffuse`, and `ImageOutput` nodes, with per-node output caching
  and dirty-flag invalidation when an upstream node changes. Run
  `cargo test -p dither-graph` to see it prove itself against the
  hardcoded presets.
- A "Node Editor" tab in the GUI (toggle at the top, next to "Presets")
  with all twelve node types: right-click the canvas (or use the new Node
  Library panel on the left) to add a node, drag from a port to wire two
  nodes together, click "Load Image..." on an Image Input node to pick a
  source, click "Preview This Output" on an Image Output node to make it
  the active preview, and the result panel on the right updates live as
  you edit the graph. Error Diffusion nodes get a kernel dropdown; Bayer
  Pattern nodes get a matrix-size dropdown; Modulated Diffuse nodes get
  Line/Warp scale sliders; Downscale/Upscale nodes get a factor drag
  value; Blend nodes get a mix slider.
- **The Node Library panel**: browse every node's description and ports
  before adding it, with a one-click "Add to Canvas" per entry.
- **Clicking a preset seeds the Node Editor tab.** Every preset click in
  Presets mode rebuilds the Node Editor's graph to the equivalent node
  chain (Image Input -> [Downscale if scaled] -> the preset's algorithm
  node(s) -> [Upscale if scaled] -> Image Output, with your loaded source
  image already wired in), so switching to the Node Editor tab hands you
  an editable starting point instead of a black box.
- **Pattern scale slider** (Presets mode, 1x-32x) keeps dither patterns
  visible on high-resolution images by dithering at a downsampled
  resolution and blocking the result back up.
- **Save Project / Open Project** (top bar buttons): save the current
  graph -- nodes, positions, parameters, connections, and the source
  image's path -- to a `.json` file, and reload it later.

### New: Modulated Diffuse

Added in response to the reference images you sent (a holographic
scan-line face, a dot-matrix figure, a dot-matrix skull, and a screenshot
of Dither Boy's own "Modulated Diffuse X" style). Rather than trying to
reverse-engineer 4 different unknown rendering pipelines from images alone,
this implements one algorithm family matching the named style from the
actual Dither Boy screenshot: horizontal scanlines whose phase is warped by
local luminance, producing a wavy moire/interference look. Two of its real
parameters are exposed as live sliders in the Node Editor:

- **Line scale** -- how many pixels tall one wave cycle is (bigger = coarser,
  more widely-spaced lines). Two presets ship at different values: 6.0
  (`Modulated Diffuse`) and 3.0 (`Modulated Diffuse (Fine)`).
- **Warp scale** -- how far brighter pixels bulge the wave outward; this is
  what gives the pattern its "modulated" look rather than flat scanlines.

This is an original approximation of the reference images' aesthetic, not a
verified port of Dither Boy's actual algorithm or any specific rendering
technique -- worth a look once you can run the app, since matching a visual
style from static images without the source algorithm is inherently
approximate. If it's not close enough, the two sliders are a starting point
for tuning it, and this is exactly the kind of case the Node Editor's "load
as a graph" feature above is for.

## What it deliberately doesn't do yet (see the roadmap)

- Save Project doesn't embed the source image's pixel data, only its file
  path -- if the file moves, reopening the project rebuilds the graph but
  without a source image loaded. Also no dedicated `.ditherproj` file
  extension/icon yet, just `.json`.
- `dither_core::apply_preset()` (the original hardcoded per-preset
  functions) still exists and is still what every built-in preset's
  *algorithm* logic ultimately runs through inside the graph nodes
  (`ErrorDiffusion`, `OrderedDither`, etc. in `dither-graph` call straight
  into `dither_core::dither::*`) -- what Phase 4 unified this round is the
  *app-level* evaluation path (Presets mode no longer runs a separate copy
  of the pipeline), not the underlying algorithms themselves, which were
  always meant to live in `dither-core` either way.
- No color/palette-aware dithering -- everything reduces to a black/white
  mask via grayscale first (the "N-bit palette variants" from the preset
  list are future work).
- GPU acceleration (Phase 5) -- started, Ordered Dither only (see Round 13).
  Every other algorithm still runs on the CPU.
- No preview downscaling -- the preview currently dithers the full-resolution
  image (egui just displays it scaled down). Worth revisiting if you try a
  very large source image and the UI feels sluggish while clicking between
  presets.
- Animated GIF support (Phase 7) -- started, Node Editor mode only, no
  disposal-method support beyond "leave previous frame in place" (see
  Round 13).
- No dynamic port hiding -- the six nodes with per-parameter Modulation
  inputs (Round 15) always show those ports; only the *informational*
  "Modulate" panel collapses. Actually adding/removing ports on toggle was
  judged too risky to attempt without a compiler (risk of silently
  dropping existing wiring).
- Per-parameter Modulation inputs only cover 9 node kinds so far (Pinch/
  Bulge, Ripple, Noise Overlay, Gamma, Hue Rotate, Threshold Hard,
  Brightness/Contrast, Color Balance, Levels) -- geometric/structural nodes
  (Blur/Sharpen/Kuwahara's radius, Crop, Tile, Slice Glitch, Channel Shift,
  Block Displace, Perspective Skew, Voronoi Cells, Bit Crush) weren't
  extended this round; their parameters don't have an obvious "per-pixel
  multiply" semantics the way a color/tone adjustment's does, so each would
  need its own case-by-case algorithm change rather than reusing the
  existing `sample_modulation` pattern.

## Known risk areas if the build fails

**`dither-core` and `dither-graph`:** unaffected by the egui version bump
(neither depends on egui). `dither-core` is confirmed working. `dither-graph`
is still unverified from last session -- see the match-ergonomics/borrow-checker
notes that were already here if `cargo test -p dither-graph` fails; nothing
about this session's changes touched that crate.

**`dither-app` Presets mode (`app.rs`):** was confirmed working under egui
0.27. The version bump to 0.34 might have moved something even in this
already-working code -- egui's widget APIs (`egui::Image` sizing in
particular, via `ui.image((tex.id(), size))`) have shifted across versions
before. If Presets mode breaks, this is the first place to look, and it
should be a small, mechanical fix (the widget still exists, just possibly a
renamed method or changed argument type).

**`dither-app` Node Editor mode (`node_editor.rs`), new and highest-risk:**
built against `egui_node_editor` 0.10.0's API, confirmed via its docs.rs
pages rather than by compiling. Specific things I verified directly from the
docs (higher confidence) vs. inferred from the library's well-established
design pattern (lower confidence, since this crate is structurally similar
to the older `egui_node_graph` it's descended from, but I didn't confirm
every detail):

*Verified from docs.rs:*
- `Graph::add_input_param` / `add_output_param` exact signatures and
  argument order.
- `InputParamKind::{ConnectionOnly, ConstantOnly, ConnectionOrConstant}`.
- `NodeResponse`'s variants (used in the `match` in `NodeEditorScreen::ui`).
- `Node<NodeData>`'s fields and `get_input`/`get_output` methods.
- `GraphEditorState::draw_graph_editor`'s signature.
- The `DataTypeTrait`, `WidgetValueTrait`, `NodeDataTrait`,
  `NodeTemplateTrait`, `UserResponseTrait` trait definitions.

*Inferred, not directly confirmed -- most likely spots for a compile error:*
1. `GraphResponse`'s field name (used as `graph_response.node_responses` in
   `NodeEditorScreen::ui`) -- I didn't fetch `GraphResponse`'s own doc page,
   only inferred the field name from the established pattern in this
   ecosystem.
2. `OutputParam`'s `.node` field (used in `resolve_input` to trace a wire
   back to its source node) -- same situation, inferred rather than confirmed.
3. `NodeTemplateIter::all_kinds`'s exact method name/signature (used by
   `AllEditorNodeTemplates`) -- inferred from the trait's one-line description,
   not fetched directly.
4. `egui::ComboBox::from_id_salt` -- egui renamed `from_id_source` to
   `from_id_salt` at some point in its 0.28-0.30 range; betting this is the
   current name at 0.34, but didn't verify against egui's own changelog.
5. `CategoryType = ()` for `EditorNodeTemplate` -- relies on the crate
   providing a blanket `CategoryTrait` impl for `()` (its own docs suggest
   this is supported: "Use `()` if you don't need categories at all"), but
   I didn't confirm the impl exists.

If the build fails in `node_editor.rs`, paste the error and I'll fix it --
these are the kind of "wrong field name" or "wrong method signature" errors
that are quick to resolve once the compiler points at the exact line.

**Everything through Round 2 above (Phase 0-3's original scope) is now
confirmed working** -- `cargo build --workspace` succeeded clean. What
follows is new in Round 3 and *not yet compiled*.

**Round 3 risk, roughly lowest to highest confidence:**

- `resize.rs` (`dither-core`) and the `Invert`/`Downscale`/`UpscaleNearest`/
  `Blend` node kinds in `dither-graph`'s `node.rs` are plain, dependency-free
  Rust (no unfamiliar crate APIs) -- same low-risk category as last round's
  `wave.rs`.
- The `egui::Panel` deprecation fixes (`Panel::top/bottom/left/right`,
  `.show_inside`, `.min_size`) were confirmed directly against egui
  0.34.0's real docs.rs page for `Panel` this round, not inferred --
  same confidence tier as the "verified from docs.rs" list above.
  `egui::Frame::group(style)` (used by the new Node Library panel's
  per-node cards) was also confirmed the same way.
- Restructuring `app.rs`'s `ui()`/`presets_ui()` to thread eframe's `Ui`
  down through `show_inside` calls (instead of each panel re-deriving a
  `Context`) mirrors `node_editor.rs`'s already-proven pattern closely, but
  is new code in `app.rs` specifically -- if something in Presets mode's
  layout looks wrong, this is the first place to check.
- **Highest risk, new this round:** the Save Project / Open Project code
  in `node_editor.rs` walks `egui_node_editor`'s graph more deeply than
  anything before it -- specifically, `save_project()` assumes
  `self.state.node_positions.get(editor_id)` takes the `NodeId` key *by
  value* (matching how `graph.nodes`/`graph.outputs` are indexed elsewhere
  in this file, all confirmed working via `connect()`/`resolve_input()`),
  rather than by reference the way a plain `std::collections::HashMap`
  would need. If `node_positions` turns out to be a different container
  shape than `graph.nodes`, this specific line is the likely fix (probably
  just adding or removing a `&`). It also compares two `OutputId` values
  with `==` (`node.get_output(p).ok() == Some(output_id)`) to recover a
  connection's source port name, which assumes `OutputId: PartialEq` --
  a very safe bet for a slotmap-style key type, but not directly confirmed
  from `egui_node_editor`'s docs.
- The Node Library panel's "Add to Canvas" button calls the same
  `add_node_from_template` helper `load_preset()` already uses successfully
  (per the confirmed Round 2 build), just from a different call site, so
  it inherits that method's confidence level rather than adding new risk
  on its own.

**Round 3 above is now confirmed working** -- `cargo build --workspace`
succeeded clean. What follows is new in Round 4 and *not yet compiled*.

**Round 4 risk, roughly lowest to highest confidence:**

- All 10 new algorithms in `dither-core` (`quantize.rs`, `halftone.rs`,
  `expr.rs`, `glitch.rs`, `color.rs`) are plain, dependency-free Rust --
  same lowest-risk category as `wave.rs`/`resize.rs` before them.
  `glitch.rs` uses `rand::rngs::StdRng`/`SeedableRng`, which is part of
  `rand` 0.8's default feature set (already a `dither-core` dependency),
  so no new Cargo.toml entries needed there.
- The corresponding `NodeKind` variants and `compute()` arms in
  `dither-graph` follow the exact same shape as every existing node kind
  -- mechanical, low risk.
- `EditorNodeTemplate` gained a `Hash` derive this round (needed for
  `egui::Id::new((..., template))` in the Node Library's drag source IDs)
  -- a pure additive derive on an existing unit-only enum, essentially no
  risk of breaking anything that used it before.
- The drag-and-drop carousel (`ui.dnd_drag_source`/`ui.dnd_drop_zone` in
  the Node Library panel) was written against egui's own official
  drag-and-drop demo source, fetched and read directly this round rather
  than inferred -- same "verified from docs.rs" confidence tier as the
  highest-confidence items elsewhere in this file.
- **New this round, moderate confidence:** the canvas Zoom In/Out/Reset
  buttons write directly to `self.state.pan_zoom.zoom`/`.pan`, assuming
  `GraphEditorState` has a public `pan_zoom: PanZoom { pan: Vec2, zoom:
  f32 }` field. This came from a web search that surfaced this library
  family's actual struct source rather than a first-hand docs.rs fetch
  (which didn't return readable content for `egui_node_editor` specifically
  this round) -- solid but one step below the "confirmed from docs.rs"
  tier. If this field doesn't exist or is named/shaped differently, the
  view-control buttons are an isolated, easy fix (nothing else depends on
  `pan_zoom`).
- Every place that touches `EditorNodeData`'s many new fields (`bottom_ui`
  widgets, `user_data()` defaults, `build_node()` port wiring,
  `reevaluate()`'s `NodeKind` construction, and `save_project`/
  `load_project`'s field copies) is mechanical repetition of patterns
  already proven in Round 2/3 -- the risk here is a typo'd field name or a
  missed spot rather than an unknown API, which the compiler will catch
  immediately and precisely.

**Round 4 above is not yet confirmed (still awaiting your next build).**
What follows is new in Round 5 and *also not yet compiled* -- both rounds'
code will get checked together on your next `cargo build --workspace`.

**Round 5 risk, roughly lowest to highest confidence:**

- The Pan Left/Right/Up/Down buttons write to the same `self.state.
  pan_zoom.pan: Vec2` field the Round 4 Zoom buttons already use -- no new
  risk beyond what Round 4 already carries for that field's existence.
- All 12 new algorithms (`dither-core/src/dither/{filters,composite,
  generators}.rs`) are plain, dependency-free per-pixel/small-neighborhood
  loops -- same lowest-risk category as every prior round's new
  algorithms. `CompositeMode`/`FlipRotateMode` derive `Serialize`/
  `Deserialize` directly (dither-core already depends on serde for the
  project-file types elsewhere), rather than needing a mirrored
  editor-side enum like `KernelChoice` -- one less thing to keep in sync.
- The corresponding `NodeKind` variants, `input_refs()`, and `compute()`
  arms in `dither-graph`, and the `EditorNodeTemplate`/`EditorNodeData`/
  `EditorResponse`/`build_node`/`reevaluate`/save-load wiring in
  `dither-app`, all follow the exact same shape as every existing node --
  mechanical, same low-risk category as Round 4's equivalent bullet.
- **Split's two-output design relies on an assumption about `InputRef`**:
  that resolving an input wire only needs to know *which node* it came
  from, not *which named output port* on that node. This is true by
  reading `graph.rs`'s own `InputRef { node, output }` doc comment (`output`
  is explicitly called out as "a placeholder for Phase 2... so multi-output
  nodes... don't require changing this type when they arrive") and by how
  `resolve_input()` is written (it looks up `graph.outputs[output_id].node`,
  never a port name, to find the upstream engine node). So Split's two
  output ports both resolving to the same one engine node id is consistent
  with code already in this codebase, not a new assumption about
  `egui_node_editor`'s internals -- but it's still worth an extra look at
  Split's behavior specifically once this builds, since it's the first
  node in this project with more than one output port.
- **New this round, moderate-to-high confidence:** the fixed-size carousel
  cards use `Ui::new_child(UiBuilder)` and `Ui::allocate_exact_size`. Both
  were confirmed directly from egui 0.34.0's own docs.rs pages for `Ui`
  and `UiBuilder` this round (fetched successfully, unlike some docs.rs
  pages in earlier rounds) -- same "verified from docs.rs" tier as the
  drag-and-drop API. The one thing not fully verified: `Ui::layout()`
  returns `&Layout`, and the card-building code dereferences it
  (`*ui.layout()`) to pass an owned `Layout` into `UiBuilder::layout()`,
  which assumes `Layout: Copy`. That's true of every egui `Layout` in
  every version I'm aware of (it's a small struct of enums), but wasn't
  separately confirmed from docs.rs this round the way the method
  signatures were.

**Round 5 above is not yet confirmed (still awaiting your next build).**
What follows is new in Round 6 and *also not yet compiled*.

**Round 6 risk, roughly lowest to highest confidence:**

- The middle-mouse-button finding, the drop-position formula, and the
  `top_bar_ui` hook are all **the highest-confidence items in this entire
  project's risk history** -- each one is a direct quote from
  `egui_node_editor` 0.10.0's own source, fetched and read this round via
  docs.rs's source-view pages (`ui_state.rs`, `editor_ui.rs`,
  `traits.rs`), not inferred, not summarized by search, not carried over
  from an older assumption. This is the first round where that source was
  actually readable rather than returning empty content.
- The 5 new pattern algorithms (`dither-core/src/dither/patterns.rs`) and
  2 new filter functions (`filters.rs`'s `domain_warp`/`scanlines`) are
  the same plain, dependency-free per-pixel/per-cell loop style as every
  other algorithm in this project -- lowest risk category.
- The 10 new `NodeKind` variants, their `input_refs()`/`compute()` arms,
  and the corresponding `EditorNodeTemplate`/`EditorNodeData`/
  `EditorResponse`/`build_node`/`reevaluate`/save-load wiring all follow
  the exact same mechanical shape as every prior round's node batch --
  same low-risk category, verified this round by grepping every match
  arm (`ports()`, `label()`, `description()`, `build_node()`,
  `reevaluate()`, `bottom_ui()`) against the full list of 44 template
  variants to confirm none were missed -- a real check, not just "I
  wrote them all," since a missing arm would be a compile error the
  Rust compiler catches immediately regardless.
- **New this round:** giving `Blend` and `Vignette` a second, optional
  Scalar input required widening their `NodeKind` variants
  (`mix_input`/`strength_input` fields) and adding a small
  `optional_scalar()` helper in `dither-graph` that mirrors the
  established `expect_image`/`expect_pattern` shape. This touches two
  node kinds that already worked correctly in earlier rounds -- low risk
  since the change is additive (an unwired new port falls back to the
  existing behavior exactly), but worth a specific look if either node's
  output changes unexpectedly.
- The Pattern Warp/Domain Warp sine-displacement approach and the Image
  To Pattern block-averaging approach are original, uncomplicated
  algorithms (not ported from a named published technique like Floyd-
  Steinberg or Bayer), so "does it look good" is a matter of taste to
  confirm visually once this builds, same as Modulated Diffuse and the
  glitch nodes were in earlier rounds -- not a correctness risk, just
  flagging that the *aesthetic* result hasn't been seen yet, only reasoned
  about.
