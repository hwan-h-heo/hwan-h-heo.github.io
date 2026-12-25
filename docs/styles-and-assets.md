# Styles and static assets

## Stylesheet ownership

The deployed site has two independent style surfaces.

- [`portfolio-design-language.md`](portfolio-design-language.md) defines the
  visual grammar and review rules for portfolio-facing UI.
- `assets/css/portfolio.css` owns the home page reset, responsive `portfolio-shell`, and chapter content. The static build inlines minified home styles in template order, resolves relative font URLs and omits client renderers marked `data-source-only`. Keep that attribute on source-preview fallbacks only.
- `assets/css/project-detail.css` owns project-page layout and content components, including the project overview columns and responsive media treatments.
- `blogs/css/blog.css` owns the framework-free blog shell, responsive reading layout, and shared blog components.
- `blogs/css/typography.css` owns blog type and article reading styles.
- `blogs/css/sidebar.css` owns the blog sidebar.
- `blogs/css/post.css` owns generated post-only and rich-content components.
- `blogs/css/code-copy.css` and `blogs/css/scroll-progress.css` are loaded only when those post features are enabled.
- `blogs/editor/editor.css` is private to the local blog editor.
- `assets/css/site-icons.css`, `assets/js/site-icons.js`, and
  `assets/icons/site-icons.svg` provide the shared first-party SVG icon
  surface. Use `SiteIcons.render()` for generated markup and `SiteIcons.set()`
  for state changes; do not introduce icon-font classes or a second icon
  runtime.

Keep selectors in the narrowest stylesheet that owns the markup. Do not add a second
site-wide entry point or restore the retired `used.css`, `main.css`,
`project-legacy.css`, `blog_post_specific.css`, `blog_style.css`, or
`styles.css` paths.

Post link-copy controls are generated once by `blogs/build-static.js`. Do not
embed `copyButton` or `myshare_modal` markup in post Markdown; the content check
rejects those legacy copies. Hand-authored table-of-contents markup remains
supported for posts whose curated hierarchy differs from the generated heading
outline.

## Vendor files

`assets/vendor/` has no tracked runtime files. The portfolio, blog shell,
post interactions, and shared icons do not load a third-party UI framework or
icon font. Do not restore a site-wide vendor bundle for layout, components, or
utilities.

The 3D viewer is the separate exception for non-UI libraries. During a build,
the pinned packages under `blogs/node_modules/` are copied selectively into
`blogs/dist/vendor/three/` and `blogs/dist/vendor/tween/`. These generated files
are not authored deployment assets and must not be edited or committed.

KaTeX, Prism, Marked, and DOMPurify also come from the blog lockfile. The build
copies their browser files into `blogs/dist/vendor/`. The local editor serves
those same files from the installed packages so it can run before a build.

The site icon sprite contains only the selected upstream SVG paths needed by
the UI and has no runtime package dependency. Keep the accompanying MIT
license at `assets/icons/LICENSE.site-icons.txt`; when adding an icon,
regenerate the selected sprite with `scripts/build-site-icon-sprite.js` and
verify every `<use>` fragment against a real symbol.

The sprite generator intentionally takes an extracted upstream icon directory
instead of adding a package to the runtime dependency graph. To reproduce the
current 1.11.3 source set, use a temporary npm package extraction:

```bash
icon_tmp_dir="$(mktemp -d)"
npm pack bootstrap-icons@1.11.3 --pack-destination "$icon_tmp_dir"
tar -xzf "$icon_tmp_dir/bootstrap-icons-1.11.3.tgz" -C "$icon_tmp_dir"
node scripts/build-site-icon-sprite.js "$icon_tmp_dir/package/icons" assets/icons/site-icons.svg
npm run build
npm run check:legacy-ui
```

Keep the version in the sprite provenance comment aligned with the extracted
package and retain its matching `LICENSE.site-icons.txt`. The temporary package
is a maintenance input only; do not add it to either `package.json`.

## Media lifecycle

Post media belongs in `blogs/posts/<post-id>/assets/`. Project media belongs in
`projects/<project>/assets/`. Shared portfolio and runtime media belongs in
`assets/`.

### Sidebar navigation

`css/sidebar-nav.css` and `js/sidebar-controller.js` own the shared responsive
sidebar behavior for portfolio, project, blog index, search, and Labs pages.
Portfolio and project desktop sidebars switch between a 300px panel and a
persisted 72px icon rail. Public Blog, Post, and Labs surfaces use the 72px rail
as their only desktop state; mobile sidebars use an overlay drawer. The
portfolio home reserves the saved
sidebar width for sections below the full-width hero, so revealing the sidebar
does not reflow the page. Sidebar content briefly crossfades while the rail
changes width to keep labels from reflowing visibly. Keep page-specific sidebar
colors and Labs layout in the page's existing stylesheet instead of duplicating
the collapse logic.

### Blog cover previews

Keep each post's full-quality `cover` in `blogs/data/site-data.json`. The static
build generates a 960×600 WebP list preview under
`blogs/dist/assets/generated/blog-covers/`; generated previews are deployment
output and must not be edited or committed by hand.

Preview filenames contain a hash of the source bytes and rendering settings.
Replacing an image at the same source path therefore changes its preview URL,
even when the file modification time has not changed. The build adds
`coverPreviews` to the deployed copy of site data so client-side search uses the
same URLs; do not add that generated field to authored `site-data.json`.

Blog indexes, search results, archives and the featured writing list use
generated stills. Use `previewImage` to pick a frame for a GIF and
`teaserImage` for an intentional portfolio override. Keep the original
article media in place. A local `coverVideo` under the post’s assets directory
supplies a silent MP4 for hover and keyboard previews. Encode it with H.264,
4:2:0 chroma, fast start, even dimensions and a width up to 640 pixels.
Use the filename `cover-preview.mp4` for the smaller preview budget.

Playback begins after 220 ms of sustained hover or visible keyboard focus.
Leaving the card or viewport restores the still. Data saving and reduced
motion keep the still. Touch navigation opens the article directly.
The optional `animatedPreview` flag opts a visible card into autoplay on
devices with a fine pointer and hover support. Legacy GIF covers can play
on demand when no video is configured.

Both build modes report large files in the published output. Images and
cover previews have a 2 MiB warning threshold. Other videos have a 15 MiB
threshold. Run `MEDIA_REPORT=all npm run build` for the full list. Warnings
leave the media unchanged.

### Social sharing images

The build generates static 1200×630 JPEGs under
`blogs/dist/assets/generated/social/`, with filenames derived from source bytes
and rendering settings. Preserve the whole source artwork inside the frame.
Open Graph, Twitter and article structured data use the same generated image;
the head also declares its dimensions, MIME type and alternative text.

The portfolio uses `seo.socialImage` in `content/portfolio/home.json`, currently
the approved sculpture poster. Blog Home uses the configured featured post's
current cover; series and tag pages use their latest post's cover. Article
pages use `socialImage` when explicitly configured, otherwise their current
`cover` (or `previewImage` for a GIF still). Project pages use an explicit
project `socialImage`, their portfolio preview, their overview poster, then the
portfolio cover. Sources must be local assets. Generated images are deployment
output, not authored files.

An image URL changes automatically with its content. Social platforms may cache
the page metadata separately; an already shared card can require a platform
cache refresh after deployment.

Post and project content images preserve explicit alt text. During the build,
missing or placeholder alt text receives a heading-aware fallback and images
receive lazy-loading and asynchronous-decoding attributes. Prefer writing a
specific alt description in Markdown whenever the surrounding context alone is
not sufficient.

Run the following after replacing or removing media:

```bash
npm run audit:assets
npm run check:assets
npm run build
```

Run `npm run check:legacy-ui` after the build whenever shared markup, styles,
scripts, or icons change. The check scans authored runtime files and generated
output, while narrowly allowing the icon provenance/license and the editor's
initial-data API terminology.

The static asset audit is intentionally conservative: it reports a file only
when its filename appears nowhere in current tracked source. Generated output
and ignored editor drafts do not count as live references.

### Runtime ownership

The portfolio enters through `js/hero-loader.js`, `js/portfolio-chapters.js`,
and the shared block, project and blog-preview renderers. About uses a static
editorial portrait; there is no separate portrait WebGL runtime or blocking
page preloader.
The portrait preprocessing script writes depth-study output under
`_workspace/portrait-assets/`, outside the published asset tree.

`js/simple-model-viewer.js` owns the viewer's loaders, scene state and controls.
Its Shadow DOM markup lives in `js/model-viewer/template.js`; the isolated
styles live in `js/model-viewer/styles.js`. Keep changes to those presentation
modules independent of file loading, materials and persistence. The extracted
template produces the same markup and styles as the former inline method.

`js/hero-voxel.js` and `js/hero-wave.js` support the draft hierarchical-decoding
demo and its preprocessing documentation. They are not portfolio entry points,
and their lack of a home-page script tag does not make them unused code.
`assets/js/hero-sculpture.js` is generated by `npm run build:hero`; edit
`js/hero.js` or `js/hero-sculpture/` instead of refactoring the bundle.
