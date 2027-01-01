# Article figures

Each module describes a bilingual HTManimL scene. Use 1.2.2 for new exports.
Put a marker such as
`<!-- htmaniml:gwn -->` on its own line in both translations. The module name
starts with a post prefix registered in `build.mjs`. To preserve a reference,
add its file name, as in `<!-- htmaniml:gwn-sdf image-3.png -->`. A marker
can name multiple originals.

Choose the reading experience in `reading.cjs`.

- `still(2)` exports the second step as a zoomable picture. Choose a frame that
  shows the comparison in full.
- `auto()` plays the diagram once when it comes into view.
- `interactive` adds a timeline for an explanation that benefits from stepping
  backward. Write each step description in both languages. The timeline uses
  those descriptions for accessibility and the standalone player displays them.

Keep existing animated GIFs in the article as plain `<img>` elements.
The blog adds lazy loading and asynchronous decoding. If a diagram explains a
mechanism the GIF leaves implicit, reference the original in its marker as
in `<!-- htmaniml:flow-condition remote-58cb161215e2.gif -->`.

Pass a short caption and optional credit to `still` or `auto` only when the
original article included one. Uncaptioned originals are linked in a disclosure
at the end of the article. Keep technical labels in English in both versions.

From the repository root, install the site dependencies and Playwright
Chromium. Export only the figures that changed, then build the site.

```sh
HTMANIML_SKILL=/path/to/HTManimL/skills/htmaniml node scripts/htmaniml/build.mjs gwn gwn-sdf
npm run build
```

Omit the names to refresh all figures. The default skill path is
`../motion-deck/skills/htmaniml` relative to the repository root. Regenerate
all figures after changing either `--ed-paper` value in `assets/css/site-theme.css`.

Keep the editable module, `figures.json` and the four localized and themed
WebPs together. A live diagram also needs its HTML and player script.
Ordinary site builds consume these exports directly.

Check the article at `#figure-gwn` or the matching ID on desktop and mobile.
Verify both themes, still-image zoom, pause and replay, scrolling away, and
manual timelines. Under reduced motion or data saving, only the poster should
load until the reader presses play.
