# Portfolio sculpture cover

The approved v32 fixed cover is integrated in the production sources. Copy is authored in
`content/portfolio/home.json` and rendered by `js/portfolio-blocks.js` at build
time, including the poster and navigation. The three phrase lines are:

```text
Building 3D generative systems,
from model design and training
to geometry processing.
```

`assets/css/hero-sculpture.css` contains the cover's isolated styles. Name, role
and affiliation retain the study's placement. The paragraph uses Manrope Regular
at 16 px desktop / 15 px mobile; the two 12 px chapter links keep 44 px hit targets.
Projects/Blog share the primary CTA row. A smaller underlined About me link sits
below the affiliation with its own 44 px touch target, using the existing desktop
pause before the practice statement. The Cover masthead keeps only the signature;
the fixed layout has no bottom chevron or automatic chapter scroll.

The bottom work-scope line reads `3D Generation · Geometry · Systems`, alongside
the `00 — Cover` folio. At 900 px and below, the shared footer aligns both labels
on one text baseline, with the work scope at left and the folio at right.

## Rendering and source

`js/hero.js` initializes the Three.js r180 WebGL scene. The small modules in
`js/hero-sculpture/` own the original procedural geometry, packed stone material,
contact shadows and deterministic surface refinement. The scene uses AgX tone
mapping, sRGB output, neutral studio lights, VSM shadows and 24,672 triangles.
Material metalness and clearcoat are zero. There is no ray tracing or model asset
download. Article viewers retain their existing r150 runtime; About uses the
static editorial portrait.

Refinement starts coarse before its first canvas frame and plays once over four
seconds, using GPU ancestor interpolation. There is no reverse scroll or replay.
Afterward, fine pointers move only the camera by ±0.22 / ±0.12 world units, with
0.19 per-frame damping and a 0.002 settling threshold. The geometry remains fixed.
The entrance is capped at 30 fps and uses a cached HDR/depth stage; finished
pointer frames use the original PBR material and cached shadows. Pixel count is
capped at 1.8 million, DPR at 1.25 (1 on phones). Both RAF and wake timers stop at
rest, in reading chapters, offscreen and in hidden tabs.

The lightweight `js/hero-loader.js` lets the cover paint before it starts the
renderer. A dedicated worker builds the geometry and textures and draws to an
OffscreenCanvas. The same bundle runs on the main thread when worker rendering
is unavailable or synchronous capture is requested with `?capture`. The loader
owns input, motion settings, chapter visibility and sizing. It skips the bundle
on reduced-motion, data-saving, manually paused and directly opened reading pages. A later reading-to-Cover return
loads the finished scene without replaying intro. Reduced-motion changes,
unavailable WebGL, blocked bundle downloads and context loss retain the original
responsive posters. Manual Motion is persisted separately as `portfolio-motion`.
About retains its static portrait throughout chapter navigation.

`npm run build:hero` bundles the pinned root `three` and `esbuild` versions into
`assets/js/hero-sculpture.js` and its linked license notice. These generated assets
are committed with their source so direct static checkout previews work. `npm run
build` regenerates them before the existing blog/static build. The bundled entry is
versioned by the site's existing HTML asset hashing; the entry has no runtime
module imports. Do not deploy the all-in-one experimental preview HTML.

## Fonts and assets

The accepted cover fonts are self-hosted under `assets/hero/sculpture/fonts/`
using explicit cover/shared family names. `site-theme.css` shares the same local
Manrope, Inter, IBM Plex Mono and Space Grotesk roles with the reading surfaces.
The portfolio uses a Noto Sans KR subset for the Korean name and venues, and
the Latin italic 500 face of Cormorant Garamond for the colophon. Regenerate
the Korean subset with the Google Fonts text parameter when adding new Hangul
to the portfolio. The blog has a separate local 600-weight subset for the language
button and loads the full Korean family independently.
Font sources are Google Fonts' Manrope, Inter, IBM Plex Mono and Space Grotesk;
the SIL Open Font License notices are retained alongside them:

- `manrope-OFL.txt`
- `inter-OFL.txt`
- `ibmplexmono-OFL.txt`
- `spacegrotesk-OFL.txt`
- `notosanskr-OFL.txt`
- `cormorantgaramond-OFL.txt`

The original scene posters are `poster-1440.webp`, `poster-768.webp` and
`poster-390.webp`. They depict the final surface and are selected by viewport.
The geometry, mineral texture and lighting are code-authored. The visual reference
was onformative's sculptural spatial composition; no reference mesh or image is used.

## Verification and publishing

Run `npm run build`, `npm run check:hero` and the affected home render check:
`node scripts/check-rendered-site.js --route=/`. The hero check covers the three
phrase lines, touch targets, intro once, gesture cues, idle rendering, pause,
responsive placement and static fallback. `node scripts/check-portfolio-chapters.cjs`
checks CTA timing and native input. `node scripts/check-navigation-motion.cjs`
checks history restoration with and without the back/forward cache.
`node scripts/check-portfolio-media.cjs` exercises deferred downloads, keyboard
playback, reduced motion, data saving and touch. `node scripts/check-portfolio-integration.cjs` checks
direct URLs, history, theme, saved filters/disclosures and lazy-load races.
Use existing content, asset and SEO
validation before publishing the static output with
`npm --prefix blogs run deploy:dist`.

Build release output from a clean checkout of the committed changes so local
drafts and unrelated metadata edits cannot enter the public artifact. Experiments
under `_workspace/` are not production inputs and should not be committed or sent
to B300 unless requested again.

If `gh-pages` contains already-published posts ahead of `main`, retain that
published tree and overlay only the rebuilt home HTML, home content JSON,
portfolio-block renderer and sculpture assets/source. Restamp deployment versions
and asset hashes across the resulting tree, then validate the actual release.
This preserves public content without committing unrelated local edits.
