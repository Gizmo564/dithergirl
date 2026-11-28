# dithergirl web demo

One self-contained file: open `index.html` in any modern browser (double-click it). No install,
no server, nothing is uploaded. To put it online, upload `index.html` to any static host
(GitHub Pages, Netlify, itch.io...).

17 of the desktop app's nodes: Image Input, Noise, Palette, Brightness/Contrast, Gradient Map,
Ordered Dither, Error Diffusion, Halftone, Line Contour, Blur, Pixelate, RGB Split, Pixel Sort,
Luma Mask, Shape Mask, Mask Merge, Output. Every effect node has an "effect mask" input.
Five templates under Graph. Export renders at full size (up to 2400 px).

## Features on the site

- A download button in the top bar picks the visitor's platform (Windows, macOS, Linux) from the latest GitHub release; the arrow beside it lists all of them.
- Your graph, settings and loaded image are saved in your browser (localStorage and IndexedDB) and come back next visit. Nothing is uploaded. File > Save project file / Open project file backs it up, and Start over clears it.

## Hosting

`wrangler.jsonc` here publishes this folder to dithergirl.0801564.xyz as a static Cloudflare Worker: run `npx wrangler deploy` in this folder.
