# Portfolio Design Language

## Intent

The portfolio should read as a refined editorial-tech publication rather than a
developer dashboard, research index, or product landing page.

The target order is:

1. Refined
2. Understated
3. Aesthetic
4. Modern
5. Fancy

"Fancy" comes from a small number of signature elements, not from adding more
components. Keep these signatures:

- the immersive hero visual
- strong display typography
- numbered and indexed navigation
- restrained motion
- generous but bounded whitespace

Everything else should stay quiet enough to support the work.

## Source Of Truth

Portfolio tokens and shared portfolio components live in
`assets/css/portfolio.css`. The responsive chapter layout lives in `assets/css/portfolio-chapters.css`.
The shared palette, local font roles and reading masthead live in
`assets/css/site-theme.css`, with a pre-paint preference in `js/site-theme.js`.
Project-page rules live in `assets/css/project-detail.css`; `blogs/css/site-reading.css`
shares the sculpture backdrop and local type with the blog while preserving its native
content palette and reading components.
The shared responsive Labs sidebar lives in
`css/sidebar-nav.css`. Portfolio and project markup is framework-free; the
responsive `portfolio-shell` and the About/Project component layouts are owned
by these stylesheets rather than by generic framework utility classes.
Shared interface icons use the first-party SVG sprite and `.site-icon`
foundation documented in `docs/styles-and-assets.md`; component styles own
only their local size, color, spacing, and motion.

The build emits the complete Home, About, Project and selected-writing text and
links in the initial HTML. Portfolio Blog previews share one renderer between
the build and source-preview fallback; hydration only attaches image behavior
and must preserve existing links. Chapter selection preserves the document's
profile title. Keep the Korean alternate name beside the Latin name in About's
existing identity line, using its inherited type rather than a new label.
Portfolio and blog UI must remain framework-free at runtime. New components
should use semantic, component-owned class names rather than generic grid,
utility, or icon-font tokens; `npm run check:legacy-ui` enforces that boundary
in authored and generated files.

The blog has its own CSS surface because long-form articles need different
reading, code, math, and dark-theme rules. Do not copy values from
`blogs/css/blog.css` into the portfolio without mapping them to the system in
this document.

## Current Diagnosis

The portfolio home already has a coherent modern and editorial base:

- Manrope, Inter, and IBM Plex Mono have distinct roles.
- Near-black, slate, white, cool pale blue, and soft-neutral surfaces carry
  most of the design.
- Cards are unframed rows rather than floating panels.
- Hairlines and whitespace create structure.
- Radius and shadow are limited to media and utility controls.
- Project and blog previews share the same visual system while preserving
  content-specific hierarchy.
- Motion changes state without changing layout.

The main drift risks are:

- Generic layout helpers can obscure component ownership; keep new portfolio
  layout rules scoped to the shell or the component that uses them.
- Blog CSS retains older framework colors, shadows, radii, and tracking values.
- The shared dark sidebar has a surface-local cyan token.
- Direct hex and rgba values still exist in legacy or media-specific rules.

Treat the current portfolio tokens as canonical. Legacy values are not
precedent for new components.

## Color Grammar

### Surface roles

| Token | Role |
| --- | --- |
| `--color-page` | legacy paper alias; reading chapters use a transparent shared scrim |
| `--color-section` | cool pale-blue Projects surface |
| `--color-writing-section` | near-white soft-neutral Portfolio Writing surface |
| `--color-surface` | neutral component and media surface |

The accepted v32 home uses one dark-default reading scrim across Projects, Blog
and About. Light paper is an optional persisted theme. The older pale chapter
surfaces remain compatibility tokens for reusable preview rules.

### Neutral hierarchy

Use neutral color for almost all content:

| Token | Role |
| --- | --- |
| `--color-ink` | strongest interactive or editorial emphasis |
| `--color-heading` | titles and primary headings |
| `--color-text-strong` | emphasized body copy |
| `--color-text` | compact UI copy |
| `--color-text-body` | standard descriptions |
| `--color-text-soft` | metadata and tags |
| `--color-text-faint` | tertiary metadata and inactive icons |
| `--color-line` | standard structural hairline |
| `--color-line-soft` | repeated-row and image borders |
| `--action-underline-light` | low-contrast animated underline on light surfaces |
| `--action-underline-dark` | low-contrast animated underline on dark surfaces |

Do not create hierarchy by introducing another hue. Move up or down this
neutral scale first.

Readable metadata such as dates, categories, affiliations, and compact actions
must use at least the surface's `--color-text-soft` or `--blog-color-muted`
contrast. Reserve faint or subtle values for redundant folios, separators, and
inactive icons.

On the Portfolio home, chapter markers, numbered Project/Writing folios, and
row metadata should sit one neutral step above their surrounding separators.
Keep the type compact, but do not rely on low contrast to make it subordinate.
On light Portfolio surfaces, use `0.70rem` for chapter, index, eyebrow, and row
folio labels; use no less than `0.68rem` for compact detail and disclosure
labels. The dark Hero's out-of-flow margin notation remains
the contained exception and may stay smaller.
Within a featured Project, a meaningful detail label such as `CONTRIBUTION`
uses IBM Plex Mono `600` at `0.70rem` and `--color-text-strong`. Keep it neutral
rather than adding a second cyan signal beside the Project eyebrow, and use
compact tracking so the label reads as structure instead of faint metadata.

### Cyan roles

The three canonical cyan tokens are semantic:

| Token | Meaning | Allowed use |
| --- | --- | --- |
| `--accent-interactive` | active action or control | active navigation, small action icons, contact icons, control hover |
| `--accent-editorial` | quiet editorial emphasis | series/category labels, project type, accolades, card-title hover, inline-link hover underline |
| `--accent-dark-surface` | dark-surface contrast | hero CTA index, hero underline, hero subtitle, dark loading state |

Compatibility aliases remain for existing project and shared styles:

| Existing alias | Canonical role |
| --- | --- |
| `--accent-color` | `--accent-interactive` |
| `--accent-on-light` | `--accent-editorial` |
| `--accent-on-dark` | `--accent-dark-surface` |

Rules:

- Do not use bright cyan for paragraphs, names, institutions, dates, or tags.
- Do not use cyan as a large background or decorative wash.
- A compact component should normally have one persistent cyan signal.
- Inline links rest in `--color-link-muted`; their underline may become
  `--accent-editorial` on hover.
- Focus outlines use `--accent-line-strong` for accessibility.
- The sidebar's `--site-sidebar-accent` is a dark-surface local token. It must
  not leak into light page content.

## Typography

The typography system has three jobs:

| Family | Role |
| --- | --- |
| Manrope / `--heading-font` | names, project titles, commands |
| Space Grotesk | Portfolio-home chapter `h2` headings and matching Hero section-navigation labels |
| Inter / `--default-font` | descriptions, metadata, navigation, contact copy |
| IBM Plex Mono / `--mono-font` | indexes, categories, series names, small structural labels |

Rules:

- Use display weight and scale for hierarchy, not decorative type effects.
- Optically align Portfolio section headings with the copy beneath them: keep
  description blocks on the structural left edge and apply one shared, subtle
  leftward correction to large Manrope headings instead of adding per-section
  paragraph margins. The compact Projects credibility line is the deliberate
  exception: retain its small positive offset so its smaller glyphs align
  optically with the display heading above.
- Keep Portfolio section headings non-interactive. Put section-level navigation
  in a separate compact text action so headings retain one consistent chapter
  role.
- Let the Portfolio Blog description use up to 700 px at its existing type size,
  so the full desktop description occupies two lines. Keep “production engineering”
  together; allow the paragraph to reflow naturally on narrower screens.
- Keep letter spacing at `0` in new portfolio styles.
- Use uppercase mono labels sparingly and keep them short.
- Treat the Portfolio About standfirst as descriptive copy, not structure: use
  a high-contrast Cormorant Garamond italic rather than mono, with only a small
  optical size correction for its low x-height. This is a contained accent, not
  a fourth general-purpose text role.
- Limit small text to three levels: structural label, metadata, and action.
- Do not create a new font treatment for badges or tags.
- Keep body line height around `1.58` to `1.78`.
- Keep compact metadata around `0.72rem` to `0.84rem`.
- Use `text-wrap: pretty` for display titles where supported.
- Long-form blog `h4` headings use a short horizontal solid accent rule as an
  index mark, never a gradient or a repeated left-side rail.
- Long-form blog tables use a compact `4px` outer radius, hairline cell borders,
  and no shadow so their hierarchy comes from typography and rules.
- Long-form code blocks use the same compact `4px` editorial radius, a neutral
  hairline and faint wash, and a borderless copy control. Give every block a
  quiet mono `CODE` folio, extended to `CODE / LANGUAGE` when the Markdown fence
  identifies a language. Avoid floating copy buttons, card shadows, and
  utility-panel styling. Collapsible code uses unframed top and bottom
  hairlines, a `CODE /` folio, and a quiet text-only state marker instead of a
  rounded card shell.
- Interactive article embeds, including custom 3D viewers, stay within the
  reading column. Sidebar offsets belong only to standalone Labs surfaces and
  must never shift an embed inside article content.
- Normalize captioned article media into numbered folios such as `FIG. 01 /`.
  Keep the index in neutral mono type, the caption in muted body type, and media
  at a compact `4px` radius; source links retain the article link treatment.
  Fold legacy inline `figcaption` markup, emphasized caption lines, and isolated
  single-item caption lists into this same figure grammar during the static
  build. When one captioned legacy image has an explicit sub-100% width, keep
  the caption centered on a related, readable measure rather than letting it
  span the full article column. Keep ordinary explanatory paragraphs and
  multi-item lists in the body.
- Prefer tightly framed static renders for concept diagrams whose comparison
  or correspondence is clear in a single view. Keep motion for explanations
  where rotation, step order, or a changing solution carries the meaning.
  Render static variants from their source scenes and deliver them as WebP.
  If comparison labels become too small on phones, use a stacked source variant
  selected through `picture` at 600px; retain one shared caption.
- Long-form blockquotes act as editorial annotations because source content uses
  them for questions, theorems, summaries, and quotations. Use a faint neutral
  wash, one neutral hairline, and a short editorial-accent cap; do not add a
  quotation glyph, rounded card, shadow, or semantic label that may misclassify
  the content.
- Optional mathematical derivations in articles use native `details` elements,
  initially closed, with a descriptive `summary`, top and bottom hairlines,
  and a visible keyboard focus. Keep the content in the reading column and
  allow wide equations to scroll within the disclosure. Use article-local
  styles for an article-specific treatment. Short explanatory videos retain
  the numbered figure grammar, use a static poster and native playback controls,
  and load on demand. Articles may opt into muted playback while a video is in
  view; pause it offscreen, in hidden tabs, and inside closed disclosures.
  Honor manual pauses and keep playback manual under reduced-motion preferences.
- Keep original animated GIFs as native images with their source timing,
  aspect ratio and existing credits. A new diagram can replace one when it
  reveals an underlying mechanism, as with the conditional Gaussian in Flow
  Matching. Keep the original accessible in that case.
- HTManimL figures sit beside the question or equation they explain. Choose
  a single frame for a comparison. Play a change once in view when its timing
  matters. Reserve the timeline and step controls for mechanisms that reward
  pausing or reversing. Keep the first frame available without JavaScript.
  Stop playback offscreen and in hidden tabs. Respect explicit pauses,
  reduced motion, and data saving.
- Preserve the article’s existing figure titles, numbering and source credits.
  Leave uncaptioned diagrams unnumbered. Use English technical terms within
  diagrams in both languages. Keep step descriptions available to assistive
  technology and in the standalone player. Group links to uncaptioned sources
  in a collapsed list at the end of the article.
- Match the page’s paper color in posters and live diagrams. Preserve the
  original colors of photographic subjects.

The core editorial quality comes from scale, weight, alignment, and rhythm. It
does not depend on serif type beyond the contained About standfirst accent.

On the Portfolio Hero, use the approved monochrome sculpture composition. Keep
all identity copy left-aligned, with the small `00 / PORTFOLIO` folio outside the
name's flow. Separate name/role/affiliation from the three-line practice paragraph
with a larger vertical pause. Keep Projects / Blog as two compact numbered
chapter links below that paragraph. Put a small underlined `About me ↗` link
below the affiliation as part of the identity group. The cover masthead carries
only the signature; reading chapters retain their full navigation. The canonical cover
sizes, material, motion and responsive rules are specified below in Interaction
And Motion and implemented in `assets/css/hero-sculpture.css`.

## Layout And Spacing

- The hero may use viewport height; content sections should not.
- Standard sections use generous vertical padding but cap their width at large
  viewports.
- The career and CV index is subordinate to About. Its rules use the complete
  About shell width, while the expanded Experience and Education content uses
  the same full-width two-column measure before collapsing to one column.
- On wide Portfolio layouts, keep the About copy on a bounded reading rail and
  let the portrait rail absorb the remaining width. Center the portrait within
  that rail so the section balances across the shell instead of leaving unused
  space outside a fixed two-column grid. Treat the person's name as the portrait
  caption headline, clearly above role and affiliation.
  Right-align that caption to the portrait edge on wide layouts so it reads as
  a deliberate margin note, compensating for the source PNG's transparent right
  inset so the text follows the visible portrait rather than the image box;
  return it to left alignment in compact flow.
  Optically lift the wide-layout portrait figure to compensate for transparent
  image headroom; reset that lift when the figure returns to normal single-
  column flow.
- Give the About standfirst and portrait modest visual emphasis without turning
  either into a second hero: the standfirst remains a compact editorial lead,
  and the wide portrait stays near 300px rather than dominating its rail.
- On phone layouts, follow the About standfirst with the portrait, name, role and
  affiliation, then the biography and contact/profile links. Keep the portrait
  beside its identity caption in one compact row so the person is visible before
  the longer biography; size the image to its own grid column.
- Continue the Portfolio About `--color-page` surface through the home footer
  instead of ending on a contrasting strip. Treat the centered footer note as
  a closing colophon: reuse the About standfirst's Cormorant Garamond italic at
  a smaller but clearly readable scale and neutral contrast, without adding a
  divider. From `1600px` upward, let the About chapter's bottom padding grow
  gently from the standard `80px` to a maximum of `112px`, avoiding both an
  abrupt short ending and viewport-fitted empty space.
- Project and Portfolio-home Blog preview rows share their row spacing, media
  treatment, and interaction grammar; their column proportions and metadata
  order may differ to express artifact versus publication.
- On wide Portfolio layouts, the featured Project row spans the full project
  index measure: keep its media rail bounded and let its copy rail reach the
  shell's right edge so it aligns with the standard project rows below.
- Project and Portfolio-home Blog use complementary pale chapter surfaces:
  Projects stays on cool `--color-section`, while Writing uses the near-white
  soft-neutral `--color-writing-section`. Preserve balanced whitespace at the
  transition and do not add another divider.
- On the Portfolio home, the desktop gutter exposed while the auto-hidden
  sidebar returns at the Hero-to-Projects boundary must use `--color-section`,
  matching the Projects surface without a white transition strip.
- Fixed-format elements need stable dimensions or aspect ratios.
- A case-study overview may place one outcome-focused media figure between its
  overview copy and contributions when the result is the clearest proof of the
  work; do not repeat the same media later in the article. Keep its caption
  muted and italic, and underline only the linked destination text.
- Long-form blog posts use the same heading family, weight, spacing, and scale as
  project-detail titles. Above the title, render a neutral `SERIES /` label and
  an underline-free cyan series link ending in one quiet directional arrow so
  the hierarchy and destination are both explicit without adding a persistent
  rule beneath the text. The subtitle becomes an Inter regular editorial
  standfirst, with a muted neutral `TOPICS /` label and topics directly beneath
  it. Keep clickable topics in editorial cyan, non-clickable topics in a more
  legible neutral, and middle-dot separators in the faintest neutral so link
  state is clear without persistent underlines. Series and topic links reveal a
  restrained underline on hover and keyboard focus only. Render middle-dot
  separators outside the links and never underline them; do not repeat the
  directional arrow on individual topics.
  When a post has a companion slide deck, place a single quiet
  `Interactive slides ↗` link beside Topics. Let it wrap as one item.
  Link examples covering only one section within that section, with a
  descriptive title. Open slides in the article's language and current theme.
  Opening body paragraphs use the regular body treatment without a lead
  paragraph, drop cap, decorative initial, or separate container. Korean post
  titles use a Manrope-to-Noto Sans KR mixed
  script stack so Latin technical terms retain the heading character; use a
  matching title weight, looser line height, and less aggressive negative
  tracking than English. Protect ASCII hyphenated technical compounds such as
  `IO-Aware` from breaking internally in article titles. Allow a compound
  wider than the mobile reading column to wrap at its hyphens. Korean standfirsts keep words intact and use
  additional line height to offset the density of Hangul blocks.
  Treat structural mono labels as a locale-independent publication imprint:
  `SERIES`, `TOPICS`, `AUTHOR`, `PUBLISHED`, `READING`, `FEATURED`, and archive
  chapter labels remain English in every locale. Localize their accessible
  labels and reader-facing actions where useful, but do not mix translated and
  untranslated structural labels in the same composition.
  Place this copy beside
  a narrow margin note with separate author, publication-date, and reading-time
  rows. Keep the standfirst and margin note visually balanced, then let the body
  follow without opening cover media so posts with heterogeneous source imagery
  retain one consistent editorial rhythm. Lead with
  `Author / Hwan Heo` so ownership is visible before the reader reaches the full
  author note at the end of the article.
  Omit a decorative accent rule and a visible `Article Details` heading.
  On compact screens, turn
  the margin note into three inline metadata columns without a card border. The
  opening may be modestly wider and asymmetric; the article that follows
  returns to the standard reading measure. The
  masthead, utility row, and article share one uninterrupted page surface with
  no divider between title and body. Cover art remains for previews and social
  metadata rather than appearing behind the article title, while the utility
  row stays aligned to the body.
- Source articles should begin with a level-two section. When an article opens
  with summary prose, use `## Abstract`; when it explicitly offers a compact
  takeaway, use `## TL; DR`. Keep that opening as ordinary paragraphs rather
  than a blockquote or summary list so every article enters the reading flow
  with the same hierarchy.
- An implementation article may place one self-contained live figure before the
  opening section when that artifact is the subject of the article. Keep the demo
  on the dark Three.js surface, isolate it from the portfolio hero, and provide
  pause, reduced-motion, offscreen-pause, and static-fallback behavior. Use a
  responsive `16:9` frame that becomes `4:3` on compact screens; do not let its
  scripts or binary assets load on the portfolio home page. When pointer orbit
  helps establish that the artifact is a 3D scene, clamp it to a subtle authored
  envelope (currently ±10 degrees around the submitted view) and generate any
  visibility-culling assets against that complete envelope.
- Public Blog and Post pages are an independent publication without the
  portfolio masthead or sidebar. The home has a quiet `Hwan’s Blog` imprint in
  its existing utility row; posts show `Blog Home` there at every width. Search,
  theme and language remain in that one row. Keep a visible Portfolio link and
  a compact Labs disclosure (3D Viewer / Markdown Editor) in this same row on
  home, post, search and archive pages. Footer links are supplementary. On
  phones, destinations recede while the inline search field is expanded; Labs
  closes on Escape or outside interaction and preserves keyboard navigation.
  Below 768px, move the article's native Contents disclosure into the existing
  utility row. Its theme-aware, scrollable index opens beneath that row without
  changing the reading position or adding a navigation bar. Keep the utility row
  visible while the index is open; close it on section selection, outside
  interaction or Escape, returning keyboard focus appropriately. Search expansion
  takes priority over this control. Below 360px, use the shared list icon with a
  localized accessible name. From 768px to 1599px, retain the disclosure before
  the body. At 1600px and above, retain the
  persistent right-margin TOC after entering the body. Keep section links in
  both forms of the TOC free of underlines, including on hover and focus.
  Retain the focus outline and current-section marker. Do not add a reading
  progress edge or another navigation bar. Public Labs keep their existing
  72px icon rail; the publication does not load that rail's CSS or controller.
  The post search icon expands an inline field before navigating to results;
  opening search must not discard the reading context, and the Home label may
  recede to preserve input width on phones.
- The public Markdown Editor uses that same dark sidebar as its only persistent
  left rail. Keep browser and Drive draft utilities in a transient right-side
  `Draft tools` drawer, and omit repository publishing, existing-post loading,
  Blog Home curation, and portfolio-feature controls. The local authoring
  console on port `3030` keeps its dedicated left control rail and the
  `Blog Editor` name because it owns those repository operations.
- Blog home, archive, and search utility rows use borderless back links and
  underline-only search fields. Do not use pill containers for back navigation,
  search inputs, or result counts. Search, Tag, and Series pages continue the
  dark-cover and numbered-chapter grammar as `00 / SEARCH·TOPIC·SERIES INDEX`,
  `01 / RESULTS·ARTICLES`, and—when the configured archive boundary exists—
  `02 / FROM THE ARCHIVE`.
  Their cover is the same calm `#101011` ink without the obsolete photographic
  banner. Their preview rows use the Blog home hierarchy: series, title,
  subtitle, localized publication date, then tags. Home, series, tag and search
  listings share the preferred-language policy. The home, series and tag URLs
  determine the displayed language. Keep the same listing and active home tab
  when switching languages. Keep Korean words intact in archive introductions.
  Use the selected article language when
  available, otherwise retain the English original with a quiet `영문` note beside
  its date in Korean listings, including the Series tab. Search both the displayed
  metadata and the resolved article language's body. Opening an English-only
  fallback must preserve the reader's Korean listing preference. Do not expose a
  separate `Languages` field or add a badge. Link tags only when a generated tag
  archive exists; `Explore Series` links always open the series archive.
  Series and tag archives retain the current-right / archive-left media signature.
  Search results use relevance order across all dates, with one consistent
  copy-left / media-right layout and no chronological archive divider. Rank
  direct title and topic matches before subtitle and body matches; use recency
  only to break equal relevance. Replace the result subtitle with a short matching
  body excerpt when available, using the same muted description type. Highlight
  matching text in titles and excerpts with a faint native Blog accent wash,
  inherited ink and weight, and no new badge or panel. Keep excerpts bounded in
  text rather than visually clipping the matching passage. The build supplies a
  fingerprinted, cacheable plain-text index of published posts only; snippets
  never include embedded scripts, styles or source asset URLs. Keep the rows
  collapsing back to media-first rows on mobile. Wherever a mobile sidebar
  remains available, its scrim and panel must stack above any fixed utility bar.
- Do not add breadcrumbs before a long-form blog article; the original utility
  row provides the Blog Home return path.
- Close each article with an editorial author note containing a portrait, name,
  professional scope, and restrained `Email` and `LinkedIn` links in English in
  every locale. Leave whitespace between this signature and the series index.
  Keep the copyright footer subordinate.
- Preserve the paper surface under tables in both themes. Use horizontal rules,
  tabular numbers and the alignment the writer specified. Indicate overflow at
  the right edge and keep short row labels visible as the reader scrolls.
  Use Inter Bold for article emphasis and underline links in prose.
- On phones, hide the back-to-top control during downward reading. Show it
  briefly when the reader scrolls up and keep it available at the end.
- Author portrait cutouts use a small closed foreground mask to recover isolated
  missing pixels. Match the image underlay to its neutral source matte in both
  themes so transparent edges never read as a clipped second background.
- Use whitespace to group related content before adding borders or containers.
- Major narrative sections may have larger gaps than reference sections.
- Avoid equal full-page treatment for every section.

At 4K widths, increase content width modestly rather than scaling whitespace
with the viewport indefinitely. Existing 1500px and 1600px caps are the model.

## Surface And Border Grammar

The default component is unframed.

- Use `--color-line-soft` between repeated rows.
- Use `--color-line` for deliberate controls and contact rows.
- Media may use a 1px soft border and a maximum 8px radius.
- Avoid card shadows on portfolio and blog preview rows.
- Avoid nested cards and floating section containers.
- Avoid pill shapes for taxonomy; use inline text separated by a middle dot.
- Circular shapes are reserved for icon-only controls and portraits.
- Remove a border when whitespace already explains the relationship.
- In the desktop rail, Labs and post Contents use the same anchored-flyout
  grammar: align the flyout's top edge with its trigger, open it to the right of
  the rail, and keep only one flyout open. Treat both as transient navigation:
  close on outside click or Escape and restore focus. Labs uses a quiet
  `LABS / COUNT` heading plus short tool descriptions; it is a tool switcher,
  not a card grid or a second sidebar.

Shadows are acceptable only for transient or floating utility UI such as the
mobile sidebar toggle, tooltip, and scroll-to-top control.

## Content Hierarchy

### Blog home cover

The Blog home opens as a compact dark editorial cover, not a photographic
landing-page banner or a light newspaper masthead. Use the Portfolio Hero and
Three.js canvas base ink (`#101011`) so both homes share one branded dark stage;
do not derive the surface from the former source photograph's average color. Its
first role is to create a calm, dark contrast with the pale paper below; avoid a
brown, green-biased, blue-gray,
or saturated accent-colored cover. Keep the title and standfirst as static HTML,
omit the full-bleed background image, and let Featured supply the first content
image. The Hero copy uses the exact same content measure as Featured and Archive
below; do not create a narrower inset for the cover. On wide screens only, make
one visual stage from the Hero's left edge to the shared copy measure's right
edge. Let equal left and right edge regions meet at its midpoint, using the
hierarchical-decoding frame on the left and the generated asset stage on the
right, then bridge their seam with the centered sparse-representation pipeline.
The center visual may overlap the two edge regions; the edge regions themselves
must meet without a gap, and the right artwork must end with the copy measure so
the top-bar side retains dark tension. Scale all three against the Hero height
with dark space around them; they are background atmosphere rather than a
full-bleed collage. Cover them with a strong
deep-ink overlay that is darkest around the central copy and lower edge so the
text retains primary contrast. Reuse the Portfolio Hero name color
(`#efefeb`) for the Blog title, then step the standfirst and
publication folios down through the same neutral family instead of returning to
pure white or blue-gray. Hide all three images on compact layouts before they could
compete with the copy. Connect the cover to the numbered page chapters with one
quiet `00 / TECHNICAL WRITING · YEAR—YEAR` publication imprint so the section's
subject is immediately legible without adding a separate logo treatment. Use a
`WRITTEN BY / HWAN HEO` byline on its own following row, right-aligned to the
copy measure on wide screens and left-aligned on phone layouts. Keep Posts /
Series counts in the `02 ARTICLES` tabs instead of duplicating them in
the Hero. Use a single-line title on wide screens and a single-line standfirst
where the measure allows it. Keep the wide-screen utility search
compact enough that its left edge begins beyond the visible title text instead
of drawing a rule across the title's horizontal field. Below `768px`, reduce
Blog search fields to the search icon; activate the icon to expand the input
toward the left, following the post utility search interaction. Hide the shared
sidebar hamburger throughout compact Blog layouts because the Blog utility row
already supplies the relevant navigation and controls. Let the title wrap
naturally only when the compact viewport requires it. Do not add a vertical
divider or boxed rail between the title and standfirst. On compact layouts,
stack the standfirst and index beneath the title.
Search, theme, and language utilities use the cover's dark-surface contrast. The
treatment must stay compact: never exceed the former `330px` Hero footprint on
wide screens and keep the complete mobile cover within roughly `400px` at the
390px reference viewport. Balance the cover transition around the Hero edge:
the distance from the standfirst's bottom to the Hero edge must equal the
distance from that edge to `01 FEATURED`. Keep the wide reference at `64px` and
the compact reference near `48px`; the right-aligned publication-index row lives
inside the upper interval so the spacing carries hierarchy rather than reading
as empty padding.

Fade the home cover's background into the shared reading scene in both light
and dark themes. Group the cover color, artwork and ink overlay in one masked,
non-interactive backdrop; keep the title, standfirst and byline outside the
mask. Let the paint extend into the existing Featured gutter without changing
the Hero height or content positions. Use a sampled smoothstep opacity curve
with gentle entry and exit: `160px` deep with `88px` of bleed on wider screens,
`112px` deep with `72px` of bleed at `600px` and below. Let its nearly transparent
tail pass beneath the Featured folio without obscuring its copy. Reveal the
actual page backdrop instead of ending on an opaque
paper color, so the sculpture and theme tones meet without a second seam.
Keep the artwork stage at the original Hero height and fade its last `96px`
with the same curve, so extending the backdrop never enlarges the source
composition or leaves a separate artwork edge.

### Project and blog previews

Portfolio Project previews use this order:

1. Project folio and editorial type
2. Title
3. Two-line subtitle
4. Up to two representative technology tags
5. Institution and year, with one meaningful accolade in the same neutral
   metadata row when available

When a Portfolio project is explicitly marked `featured`, treat it as the
chapter's opening spread rather than another equal index row. On wide layouts,
use a media rail capped near `480px` beside a copy rail capped at `600px`. Keep
the featured media on the chapter's structural left edge. This restrained
asymmetry gives the copy enough room without making the feature feel like a
full-width hero; when wider canvases leave additional room, let that unused
space remain on the outer right.
Enlarge its title by only one restrained type step, keep its body copy close to
the standard project scale, and vertically center the copy
against the media. Give the copy the rhythm of a publication lead: a concise
service definition followed by one hairline-separated `Contribution` brief.
Do not repeat the service's output classes as a separate Capabilities row when
the definition already states them. The brief uses a small mono label and
compact prose rather than pills, icons, or a feature card.
Add a larger closing pause, then return every remaining Selected project to the
same full-width compact row used by the All index: a media rail capped at
`300px` on the right, copy aligned to the left and to the media's top edge, and
the common thumbnail border and overlay. Keep this orientation consistent in
both Selected and All rather than alternating it by row. The left-to-right
reversal separates the opening feature from the compact index without forcing
a direct size comparison on one media rail. This feature-to-index shift must
remain clear without a card surface, badge, background, two-column card spread,
or additional accent color. Below `768px`, stack projects media-first; signal
the flagship with its larger title, fuller editorial brief, and closing space
rather than a different surface.

The VARCO 3D flagship cover uses two aligned renders of Red Dragon Head.
Keep the full silhouette visible from the tips of the horns to the neck.
Use a 1290 × 750 frame with the model filling 95% of its height.
Hold the full geometry view for 1.1 seconds, then fade in the matching
textured render over 1.5 seconds once the card is visible. Fine-pointer hover
and keyboard focus reveal the geometry again. Keep the camera fixed and both
states free of labels. A tap opens the project. Skip motion under reduced
motion and retain the geometry alone when data saving is enabled.

For the compact project rows, fill the common `16 / 9.4` frame with a result
that reads at 300 px. Keep these covers at their original brightness in both
themes. Use the two rear views of the mechanical tiger from CaPa's ablation
study. Keep “Both from behind” above the pair so readers can identify the
extra face on the left as a Janus artifact. Label the corrected example on
the right “CaPa”.

Instant Pose pairs the initial and refined cameras on a dark background.
Deep SfM shows the reconstructed point cloud with camera poses. The 2D GS
Viewer cover shows the split render of the garden table, and Neural Rendering
uses the game scene without the HUD. Keep the original recordings available
on hover and keyboard focus for Deep SfM and 2D GS Viewer.

Portfolio-home Blog previews use a publication-first order:

1. Writing folio, series, and publication date in one compact mono line
2. A headline one type step larger than the Project preview title
3. A two-line editorial standfirst
4. A compact `Read post` text action with the boxed external-link icon

Keep both Portfolio Project and Blog preview titles at Manrope `650`. Their
scale, spacing, and content hierarchy distinguish them from body copy; avoid a
heavier display weight that competes with the Space Grotesk chapter headings.

Do not repeat technology tags or the publication date beneath Portfolio-home
Blog standfirsts. Keep the right-side Blog media rail narrower than the Project
media rail so the headline, rather than the thumbnail, carries the row.
Keep the headline free of a trailing destination icon; the explicit action owns
the Portfolio-home Blog preview's persistent external-destination signal. Open
Portfolio-to-Blog navigation in a new tab because the Blog is treated as an
independent publication brand rather than another Portfolio section.

The PCG/Muon writing cover uses a compact graphite saddle sculpture with muted
contour lines. Highlight two schematic update paths with visible iteration
markers: cyan for Muon and silver-white for PCG. Place a small readable label
beside each path, with the contours subordinate to the trajectories. Preserve
soft neutral lighting and keep the paths and labels inside the central `2:1`
crop for Portfolio previews and Blog Featured.

On the Portfolio home, use a complementary desktop orientation to mark the
transition from selected work into writing: Project previews place media on the
left and copy on the right, while Blog previews place copy on the left and media
on the right. Top-align Project copy with one small optical inset for a
consistent artifact-index scan without pinning the eyebrow to the media edge,
while vertically centering the larger Portfolio-home Blog headline stack
against its smaller media rail. On compact single-column layouts, return both
preview types to media-first order and top-align the copy without that inset.
Introduce both Portfolio preview groups with the Blog chapter-head grammar:
a short uppercase mono label, one flexible hairline, and the controls or action
that own the list. Projects keep the `Selected` and `All` filters with counts in
the section intro's right rail, balancing its compact title and description;
`PROJECT INDEX` and its hairline then provide a quiet pause immediately before
the rows. The Technical Blog intro mirrors that composition by keeping
`View all posts` in its right rail, using the boxed external-link icon and a new
tab for the independent Blog brand; `SELECTED WRITING` and its hairline then form
the quiet pause before the writing rows. On compact layouts, move both the
Project filters and Blog action beneath their complete intros. Do not assign
either Portfolio section a competing chapter number.

Give explicit Portfolio controls and collection actions such as `Selected`,
`All`, and `View all posts` the strong small-action weight. Set repeated
per-preview `Read post` actions one weight step lighter so they retain their
editorial cadence without competing with controls that change or leave the
section. The collection-level `View all posts` action may be one modest type
step larger than the compact filter tabs without approaching card-title scale.

Do not add a badge layer. Do not repeat the same classification in multiple
rows.

Preview rows are editorial reading surfaces, not full-row links. Only the media
and title are primary links; the title link may fill the horizontal line box it
occupies. Portfolio-home Blog previews add one compact `Read post` link to make
their publication role explicit; its repetition also supplies a restrained
editorial cadence, while the section-level `View all posts` action owns
collection navigation. Subtitles, tags, dates, organizations, and accolades
remain normal selectable text. Apply the same non-row-link rule to Blog home
featured, archive, and search rows.

On the Blog home, treat Featured and Articles as the two top-level publication
chapters: `01 FEATURED` and `02 ARTICLES`. Set both in the same short uppercase
mono grammar with a quiet trailing hairline. Posts and Series remain
unnumbered tabs within Articles; keep their counts and conventional active-tab
underline so the controls do not compete with the chapter folios. On compact
layouts, let the tab row move beneath the complete `02 ARTICLES` label and rule.
The Posts count represents every published Post, including the separately
presented Featured entry; exclude Featured only from the repeated Archive rows.
Within the Series tab, every article link uses the shared body sans stack at
weight `400`, regardless of the title's language. Latin text uses the same local
Inter face in mixed Korean titles and English titles, with Korean glyphs falling
back to Noto Sans KR Regular. Reserve the stronger display weight for series headings.
Non-featured preview media uses the system's compact `4px` radius, and its copy
begins at the media's top edge rather than being vertically centered. Keep its
tags and publication date as one compact metadata stack beneath the subtitle;
they should not read as separately spaced paragraphs.

Archive preview rows do not use per-item `P–NN` or `N–NN` folios. Start both
Featured and archive-row copy with `SERIES / NAME`, using a muted structural
label and separator before the editorial-accent series value. Follow with title,
subtitle, publication date, and tags in that order. Dates share the compact
mono treatment used by Featured, while archive rows use tighter vertical rhythm.
Only Featured closes with the restrained `Read post` action. Archive rows end
with their tags so copy never grows beyond the adjacent media merely to repeat
an action already available through the cover and title.

Use the Blog home Archive layout as a quiet era signature rather than a repeating
row pattern. Place media on the right for current writing, then return it to the
left from the post configured by `blogHome.archiveStartPostId` onward. The
current boundary begins with `Neural Rendering Beyond Photography`, marking the
shift from broader 3D generation and 3D AI writing into the earlier neural-
rendering body of work. This reverses the opening Archive spread from Featured,
then marks the archive with a single deliberate shift. Keep `02 ARTICLES` as
the tab-owning chapter so Posts and Series remain coherent, then insert one
`03 FROM THE ARCHIVE` folio immediately before the configured boundary Post.
Remove the final current row's bottom hairline at this boundary so it does not
double the new folio rule. Keep all text
left-aligned and reset to media-first stacked rows on the compact single-column
layout.

Featured titles and subtitles are never clipped with a line clamp. Let the
browser fit both through a small, bounded type-size adjustment after fonts load;
keep the copy stack's flex children from shrinking their line boxes. Reserve
16 px between the title and subtitle, reduced to 12 px on compact phones. The
tag row uses its actual tag font size for line-height, not the body font size.
On the side-by-side layout, the complete series-to-action copy stack must not
exceed the cover height. Keep the media-to-copy gutter between `32px` and `48px`
so longer headlines have room within the existing type-size limits.
If text still needs more room at the minimum readable
size, release the fixed copy height and preserve the full text instead of hiding
it or compressing its spacing. Give Korean feature titles
the full copy width, retain natural word boundaries with `keep-all`, and balance
both the title and subtitle across their natural line counts so a single
short word never remains as an isolated final line. Keep the Featured technology
tags one type step smaller than archive-row tags, and use flexible space above
`Read post` so its baseline closes exactly at the cover's bottom edge instead of
shrinking the upper hierarchy unnecessarily.
### Career and CV index

Career and CV use the same editorial index grammar as Papers and Talks rather
than introducing a titled Resume subsection or cards:

- Do not render a visible Resume heading. Follow the About profile directly
  with two full-width index rows: Document / Curriculum Vitae first, then
  Career / Experience & Education. Do not split Experience and Education into
  separate disclosures.
- Keep the Document row informational. Place two compact links together,
  `View CV` to `/cv/` and `Download PDF` to the existing PDF. On phones put
  both actions on a line below the document title.
- The CV uses the portfolio theme and returns to About. Keep the reading
  column and a quiet section index on desktop, collapsing to one column on
  smaller screens. The two-page print layout uses white paper and shows the
  geometry render of the VARCO 3D dragon.
- Use one opening hairline above Document and one inter-row hairline above
  Career. Leave the final Career disclosure open without a closing rule.
- Match the expanded career index's top inset to the Projects publication rows:
  use `1.25rem` on desktop and `1.15rem` at 767 px and below. Apply this space
  between the disclosure summary and the Experience/Education category labels;
  preserve the existing spacing inside the index entries.
- Within `.edition-site`, keep the expanded career index subordinate to the
  14 px About biography: entry titles use 14 px at weight 600, descriptions and
  bullet lists use 13 px / 1.7, affiliations use 12 px, and periods use 11 px.
  Use the same scale on desktop and mobile; keep the compact category labels
  and disclosure controls in their established index roles.
- equal Experience and Education columns
- period aligned separately from entry content
- neutral descriptions and metadata
- muted inline links with a visible underline
- one compact Curriculum Vitae download action

### Papers and talks

Use a shared index/table grammar. Do not introduce a separate card system.

- Papers use an index, copy, and action rail; talks use a date and copy rail.
- Repeated rows share the same hairline, vertical rhythm, title scale, and
  metadata hierarchy.
- Papers and Talks keep their count plus chevron as the complete disclosure
  signal; do not add a redundant View details / Close label. The single Career
  disclosure retains that explicit state label because it follows a non-
  collapsible Document row in a different chapter context.
- Publication actions and the compact CV Download link use the light-surface,
  left-origin underline grammar. Neither is rendered as a bordered button.
- Blog-home preview eyebrows show `SERIES / NAME`. The `post` category remains
  an internal data value, not visible metadata or a per-row folio.
- A post listed in multiple series keeps its primary series in preview labels
  and the article header. List the newest articles first below the author,
  keeping installment numbers in publication order. Mark the current article
  and initially collapse additional series. Include
  each article once per series and count it once in the overall total.
- Previous and next links follow publication dates across all public articles.
  Keep a missing translation in sequence and identify the language of the link.
  Omit the missing direction at either end. Unlisted articles may link outward
  to the public archive but must never appear in public reading lists.
- The Blog home featured row retains that series context beneath its indexed
  `Featured` label, but uses tighter type rhythm and a compact
  `1.9:1` media crop on desktop and tablet (`2:1` on mobile).
- Portfolio and Blog home technology tags share the same neutral inline text
  treatment and middle-dot separator. Preview tags do not use pills.
- Blog home preview metadata places publication date before tags; do not repeat
  language availability. Keep `Read post` exclusive to Featured.
- Portfolio home preview subtitles clamp at two lines but follow their
  natural height; they do not reserve an empty second line. Dense Blog archive
  rows follow their subtitle's natural height.
- Blog home archive rows mirror the Portfolio preview hierarchy and alignment,
  while retaining a more compact media rail for the denser archive context.
  Keep top-aligned copy, subtitle, date, tags, and action in one grid.
- Extend the numbered-navigation signature into preview eyebrows with quiet
  folio notation. Use `P–01` for portfolio projects, `W–01` for Portfolio-home
  writing. Keep the folio neutral and the adjacent editorial label accented;
  it is margin notation, never a badge or a separate metadata row. Blog-home
  archive rows are the exception: their shared `02 ARTICLES` chapter label
  provides the index, so individual Posts do not repeat a folio.

## Interaction And Motion

Motion should confirm an interaction, not advertise itself.

### Responsive editorial chapters

The v32 palette, typography and cover scene remain the visual foundation of the
authored home, project template and blog surfaces. Its reference sources remain
under `_workspace/2026-10-08-portfolio-editions/`. The rules below are canonical
for `.edition-site`. Above 900 px, restore the fixed desktop chapters: Cover
fills the viewport and Projects, Blog and About scroll independently between
the 96 px masthead and 38 px page folio. Explicit chapter links fade the outgoing
copy over 220 ms, select the incoming chapter after 240 ms, then reveal it over
440 ms with a 3 px translation. The scene and reading scrim stay in place between
reading chapters. Wheel and keyboard scrolling stay within the selected chapter;
they never automatically select another chapter. Inactive desktop chapters are
inert and hidden from the accessibility tree. Preserve each chapter's reading
position when revisiting it.

At 900 px and below, Cover, Projects, Blog and About form one native document
scroll. Every chapter remains fully visible in normal flow and accessibility
order. The previous chapter's ending and the next chapter's beginning can share
the viewport; scrolling never pins, replaces or crossfades whole chapters. Resize
across the breakpoint preserves the selected chapter, its reading offset,
Selected/All state and open disclosures without replaying the cover entrance.
Dark is the default reading surface; pale paper
is an optional reading theme. Keep the canvas and camera in place while paused,
without a second captured-image layer, crop, zoom or background swap. Fade in a
neutral charcoal reading scrim, hiding most detail behind the reading column and
retaining faint architectural detail at the outer margin. Do not invert lighting.
The portfolio removes the down-scroll cue and sidebar. Keep the cover's name,
role, three-line practice statement and unfilled Projects / Blog links, with a
secondary About link under the affiliation.

The fixed cover decouples refinement from page scroll. Play the original
four-second coarse-to-fine entrance once on a cover load, then hold the completed
surface permanently. Do not add an idle refinement loop, reverse it on scroll,
or replay it on chapter return or Motion on. Direct reading-chapter links begin
with a finished surface and do not play the intro on return to Cover.

After the entrance, retain the original published homepage's camera parallax:
normalized pointer coordinates translate the camera by at most ±0.22 world units
horizontally and ±0.12 vertically, looking at the same fixed target. Use the
original 0.19 damping per animation frame and 0.002 settling threshold. Do not
rotate the form or alter its support pose in response to the pointer. Pointer
leave eases back to the authored camera. The one-time entrance is capped at
30 fps; pointer easing uses the original display-frame cadence. Cancel all
RAF/timer work once settled. Touch input has no parallax. Motion off pauses 3D
only; re-enabling it never restarts refinement. Suspend the renderer in reading
chapters, hidden tabs and offscreen. Reduced motion, data saving and WebGL failure
retain the static fallback.

The intro uploads ancestor surfaces, endpoint normals and the refinement schedule
once and blends them in the vertex shader. It reuses the stage's cached HDR color
and depth while the moving form uses the lighter mineral material. The completed
form and its pointer response use the authored PBR materials. Keep finished-pose
contact/cast shadows cached until viewport geometry changes. Camera movement does
not invalidate these world-space shadows because geometry and lights stay fixed.
Use a 1024 px shadow map and at most 1.8 million visible pixels (DPR up to 1.25,
1 on phones). A persistently slow entrance may resolve directly to its final
still pose.

CTA hover/focus uses a left-to-right top rule: `scaleX` from a left origin over
480 ms with `cubic-bezier(.22,1,.36,1)`. Actual hover/focus retains the clearer
`#91c3cd` interactive role. Keep arrow movement within 2 px for direct interaction.
Reserve 4 px inside each cover CTA's right edge so the moving arrow stays within
the clipped link, without changing the full-width top rule or overall CTA width.

On an idle cover, reuse that same quiet Projects rule sweep after six seconds
without pointer, touch, scrolling, keyboard or focus activity. Show it for 1.4 seconds, then
rest seven seconds before repeating. Any interaction immediately clears the idle
cue; actual hover/focus takes priority. Use quiet cyan for the idle rule
(`#91c3cd` at 65% opacity), a subdued `#bed2d3` label and `#a8bdbe` index.
Keep the idle arrow movement within 1 px. Pause it outside Cover,
in hidden tabs and for reduced motion. This is a decorative cue, never a focus
change, live-region announcement or 3D animation. Use one quiet-period timeout
and one pulse expiry, with no per-frame polling or pointer-event timer churn.

On mobile, wheel, touch, keyboard scroll keys and scrollbar dragging move the root document.
Do not intercept gestures, add synthetic inertia or require another input at a
chapter boundary. Scroll-intent CTA hints are disabled in this mode. On desktop,
retain the quiet forward-link hint without intercepting scrolling or moving
focus; upward scrolling clears it. Direct hover and keyboard focus
retain the action rule; when they differ, the latest direct interaction owns the
color while the keyboard focus outline remains available.

On mobile, keep chapter separation in spacing and the existing indexed marker. Add 56 px
to the standard top padding for Blog and About. The cover copy scrolls naturally
with the document; its scene, poster and veil remain fixed to the viewport.
Size the WebGL camera and renderer from this fixed scene host, including short
landscape viewports where the cover copy requires more document height.

During continuous mobile scrolling, use subtle motion on the backdrop and chapter heading only. The charcoal scrim's
target follows a smoothstep across the first 72% of a viewport of scrolling after
the full cover copy fits, with a 480 ms opacity ease to soften fast wheel input.
It stays unchanged across Projects, Blog and About. On the first entry of each
heading, move its marker and title by just 6 px while fading from 70% to full
opacity over 500/600 ms. The body and media stay fully opaque. Trigger this once
near the viewport edge; reverse scrolling never restarts an entrance or hides
read content. Observe content size changes so filters, disclosures, font loading
and resizing update navigation anchors while preserving the current position.

On mobile, nearby chapter links use native smooth scrolling through the document. A distant
chapter selection uses the established 360 ms document crossfade when supported;
fall back to native smooth scrolling. Scroll updates the current index and hash
without pushing a history entry or moving keyboard focus. Explicit selection
moves focus to the destination heading. Motion off pauses 3D only. System reduced
motion disables decorative heading and backdrop transitions and uses immediate
navigation. Printing retains ordinary document flow and reveals all content.

Carry the original palette's semantic roles into the reading chapters. Keep the
sculpture and its background monochrome. Titles are off-white; emphasized copy,
body and metadata descend through distinct slate values. Project type and Blog
series labels use a muted cyan; active navigation, filter state, focus and action
feedback use a clearer cyan. Inline links rest in a quiet blue-gray. Folios,
dates, institutions and tags remain neutral. Do not flatten accent tokens to the
heading color or use cyan for entire paragraphs. Preserve the same roles in the
optional light tone with darker values appropriate to paper.

| Preview role | Dark | Light |
| --- | --- | --- |
| Heading / `--ed-ink` | `#e9ecef` | `#1e2b36` |
| Emphasis / `--ed-strong` | `#cfd8e0` | `#344553` |
| Body / `--ed-copy` | `#b2bfcb` | `#505f6b` |
| Metadata / `--ed-soft` | `#929fad` | `#596873` |
| Editorial / `--ed-editorial` | `#83afb9` | `#2f6d7d` |
| Interactive / `--ed-interactive` | `#78c8dc` | `#176b87` |
| Inline link / `--ed-link` | `#bdced4` | `#405f6b` |

Reserve `--ed-faint` for redundant decoration, and keep readable text at metadata
contrast or above. Map the original portfolio tokens to these roles within the
chapter, including separate standard and soft hairlines and tone-aware focus.

Projects and Blog share a 16 px gap between the chapter title and its description
on desktop and mobile.

Restore the compact editorial hierarchy: 36 px desktop / 30 px mobile chapter
headings, 23 px featured project titles, 19 px project titles, 22 px blog titles
and 14 px reading copy. Keep titles in medium/semibold weights and the About
standfirst near 20 px. Keep desktop blog media at 300 px and featured project
media at 420 px. Paper-backed diagrams remain intact as compact figure plates:
apply a scoped 0.72 brightness multiplier on dark surfaces (0.86 on hover/focus)
to the whole plate, including letterboxing. Mark these assets individually;
do not key out white pixels, invert, blend away or regenerate diagrams. Other
thumbnails keep their original image colors. Public detail views retain originals.
The static About cutout uses a dedicated editorial alpha mask eroded by a 4 px disk
at the original 1049 × 925 resolution, then lightly feathered. Keep the visible
RGB pixels intact and never expand the original alpha. This removes the source
matte's pale contour on charcoal without changing the face or adding a backing
plate. Keep the original portrait source unchanged. Depth-study output belongs
under `_workspace/portrait-assets/`; the fixed home uses only its static cutout.

Continuous mobile scrolling follows Cover → Projects → Blog → About. Hide each
chapter's Previous/Next CTA rail and the fixed page-number footer. Chapters end
with their actual content and flow into the next marker. Keep the closing
colophon, `A small collection of work, research, and ideas gathered along the way.`,
once at the end of About on mobile. Desktop fixed chapters retain their
Previous/Next rails, the same closing colophon in each chapter, and the 38 px
page-number footer from the fixed-chapter design.
The persistent chapter index, brand link, Escape, browser history and direct
hashes keep all chapters reachable. Retain the cover's bottom work-scope line
(`3D Generation · Geometry · Systems`) and `00 — Cover` folio. At widths of 900 px
and below, place them in one footer row with a shared text baseline, the work scope
at left and the folio at right. Use a 16 px minimum gap; let the work scope wrap
under text zoom while keeping the folio intact. Retain the cover gutters and the
work-scope line's bottom inset: 27 px on tablets and 10 px at 600 px and below.
Keep the functional
Motion toggle in the cover's upper-right header area with at least 44 px touch
height. On mobile, the current index changes as an incoming heading reaches the upper reading
area; keep a margin of 22% of the reading stage (up to 180 px) so tiny layout
adjustments around an anchor cannot flicker the index or hash.
Keep all mobile chapters in document and accessibility order; native keyboard focus and
browser Find can reveal future content. Restore cover focus after explicit
return, and preserve focus during ordinary scrolling. Freeze the
live renderer in place while reading, falling back to an embedded responsive
poster when required. Returning to the cover
resumes the existing scene without replaying its introduction. Preserve the
actual project/blog content, filters and disclosures. All project links use the native project routes generated by the common template.
Portfolio Blog links retain their new-tab behavior and use local article routes
so preview builds and deployed pages share the same navigation. This separation
is intentional: the Blog is an independent, information-dense reading destination
with its own theme preference. Do not merge its theme or tab policy with Portfolio.
Use ordinary same-tab navigation between the home, project pages and Blog.
Cross-document snapshots can prevent the destination from painting when
Chromium restores history without the back/forward cache. Keep the 360 ms
native root crossfade for theme changes within the current document.
Keep browser navigation, modified clicks, new tabs, anchors and history native;
never delay the link with an opacity timer or replace documents with fetched HTML.
Retain existing chapter fades for same-document navigation. Reduced motion and
unsupported browsers use ordinary document navigation without a fade.

The common project template follows the approved VARCO3D reference and extends the same dark-default palette,
header, navigation, typography and accent roles to long-form reading. Preserve
the actual project prose, contributions, metadata and original video pixels.
Use native document scrolling, a 720 px reading column and a quiet right-hand
metadata/contents column inside the 1180 px shell. Place the Projects link and
case study label on one line, 8 px below the fixed header. Leave 28 px after the byline on desktop and 24 px on compact
layouts. Keep the title at 40 px, section headings at 24 px and body at 15 px
with 1.75 line height. On phones use 28 px, 22 px and 14 px respectively. Metadata remains 10–12 px. Below 800 px, metadata follows
the overview figure in the single-column flow. The faint cover atmosphere is a
static image under a charcoal veil; do not run another 3D scene behind the text.
Pause the embedded showcase when offscreen, hidden or explicitly paused, and
start paused for reduced motion or data saving. Keep figure colors intact,
provide a quiet play/pause control, and preserve the optional light surface.
Previous/next project links use the compact 440 px rail. This layout is scoped to `.case-study` and applies to every generated project.
Retain authored image sizes within the reading rail, make video/iframe media
responsive, and contain wide equations and tables in native horizontal scroll.

For a result-led case study, place one figure directly after the opening
paragraph. An authored `figure[data-overview]` moves there at build time.
Use short underlined text controls to switch between recordings or renderings
that have different camera paths. Keep each view at the full reading width
and show all views when scripting is unavailable. Show an embedded demo's
local poster until the reader activates it. On compact screens, let readers
step through individual panels of a wide training sequence. Keep optional
derivations in a native disclosure with a descriptive summary.

CaPa uses the same turntable controls as VARCO 3D. Its 2:1 frame pairs
geometry and texture at the same camera angle. Use the four source images
as square selectors on one row, with the input label, drag hint and zoom
below them on compact screens. Keep the original 3D files offline.

Place the interactive 4:3 turntable after the first paragraph of the VARCO 3D
overview. Follow the controls with the paragraph on the 3D representation,
before project metadata on phones. Show one untextured mesh at a time
and keep the small model selector, drag hint and
2× zoom below it. At compact widths, place the hint and zoom below the
thumbnails. Use a five-column thumbnail grid on phones. Support pointer
and keyboard rotation, then panning when magnified. Start with a single static image. Once that image is visible and loaded,
fetch only the selected model’s rotation sheet at low priority. Under reduced
motion, data saving or 2G connectivity, wait for explicit rotation.
Request the full-resolution frame when the view settles.
For each model, use one fixed camera, magnification and vertical rotation
axis for the entire sweep. Match the 24 positions on the 6 × 4 preview sheet
to the 24 high-resolution stills, in 15° increments.
Keep source geometry out of the site.

For VARCO 3D, compare the original and quad remesh under one keyboard-accessible
divider. Keep the camera, zoom and split consistent across views. Use a hairline
and two small chevrons with the entire frame as the drag target. Place Original
and Quad remesh inside the upper corners of the frame in every mode, including
2× zoom. Hide each label when its side becomes too narrow. Keep the measured
face counts below the image. Keep topology and surface views flat.
In Topology, show the edges of both meshes. Use finer lines for smaller triangles
so the face stays legible at the default size. In Surface, hide both wireframes.
Baked and textured views use the supplied normals and tangent-space normal map.
Render both sides in all views and keep the studio colors intact in both themes.

### Cover material and compatibility rules

The home owns chapter navigation and its measured scroll ranges in
`js/portfolio-chapters.js`. Selected/All, disclosures and chapter reading position survive
reloads and detail return through session storage. A native project return restores
the departure link focus. History stores the navigation mode and relative chapter
offset so resizing does not confuse root document scroll with desktop section scroll.
The Blog is an independent publication: keep its original
utility row and editorial reading layout without the portfolio chapter masthead
or sidebar. Shared page backdrops, local fonts and compact type connect it to
the portfolio while the Blog retains its own original color system. Use
`Hwan’s Blog` in the home utility row and the existing Blog Home return on posts.
On phones, shorten `Blog Home` to `Blog` beside the left arrow; keep the destination
visible even for readers entering through a direct article link.
The post `Blog Home` return reveals a quiet neutral 1px rule beneath its text
label, using left-origin `scaleX(0)` to `scaleX(1)` over 480ms with
`cubic-bezier(.22,1,.36,1)`. Keep the arrow stationary and leave the line hidden
at rest. Keyboard focus reveals the same line with a visible focus outline;
reduced-motion preferences remove the transition.
Preserve the post utility row's scroll-away/reveal-on-up behavior. Dark remains
the portfolio default; the independent Blog defaults to light. Portfolio and Labs
must be reachable in this utility row, without
scrolling to the footer or introducing a second bar. Phone Contents reuses the
native disclosure in the utility row; intermediate widths keep it before the
article, and wide reading uses the existing right-margin index.
These indexes derive from the same generated heading tree with no duplicate IDs.

The Blog home, search and archives reuse the actual Portfolio sculpture render,
not just its background color. One decorative fixed pseudo-element uses the
existing responsive `assets/hero/sculpture/poster-{1440,768,390}.webp` frames
behind listing content and its footer. Keep those listing surfaces transparent.
Article pages use a plain paper or charcoal background throughout, with no scene
pseudo-element or poster download, to keep long-form reading distraction-free. Preserve
the home's original dark banner above this backdrop, including its hierarchical
decoding, sparse-inference and VARCO3D collage, typography and contrast overlay.
The banner remains dark in both reading themes; its original mobile layout hides
the collage below 768px. Let the same viewport-aligned sculpture frame appear
very faintly beneath the collage: a fixed decorative layer at 18% opacity, clipped
to the banner and beneath its original contrast overlay. Keep this dark banner
layer independent of the light reading veil. The shared sculpture remains visible
below the banner at its established reading strength.
Use a neutral charcoal veil in dark mode
and a warm paper veil in light mode: strongest beneath the reading column,
lighter at the outer margin so the form, architecture and shadows remain visible.
Keep the dark scene subordinate to reading: use a 96% charcoal veil near the
central copy, easing to 84% at the far edge. Phones use the portrait frame with
a 97.8–95% veil. Keep native document scrolling;
do not load the hero runtime, WebGL, animation or pointer tracking on the Blog.
The image is decorative, cannot intercept input and is omitted in print. Sticky
utility backing uses `--ed-header`. Search and archive openings adapt their text
and controls to the reading theme over the shared scene. Home banner controls
keep their light-on-dark treatment until the utility row scrolls onto content.
Blog content ink and syntax colors remain owned by `blogs/css/blog.css`,
`typography.css` and `post.css`, including the established green accent hierarchy.
Do not remap the whole Blog to Portfolio `--ed-*` tokens or replace its syntax hues.
Light article code blocks and tables stay at the page paper's brightness, with
a faint slate tint from the native Blog line color (30% line, 70% paper). Do not
mix white into panels: brighter rectangles interrupt the continuous reading
surface. Inline code, table headers and quotes use a 3% ink wash over this panel;
alternate table rows use just 1%. Keep rules soft with an 8% ink mix into paper.
Define these article-only surfaces in `site-reading.css`. Preserve the native
syntax hue hierarchy while adjusting text lightness for readable comments,
punctuation, language labels, literals and strings against these quiet surfaces.
Preserve dark component colors, caption and feedback ink colors;
copy-code hover uses the same light panel wash. Copy-link and its confirmation
surface use the light panel instead of white; hover and keyboard focus use the
muted panel with the native green accent. Dark keyboard focus matches dark hover.
Apply narrow fixes to actual
theme mismatches, such as unlabelled code blocks missing the dark text color.
Keep tables horizontally scrollable, with
4 px corners, soft rules and subtle alternate rows. Preserve article media source
pixels. In light articles, white-backed figures blend into paper with `multiply`;
the build marks local PNG/WebP/JPEG figures with opaque white corners and substantial
white space as `data-reading-surface="paper"`. Transparent cutouts, ordinary photos,
animated media, dark mode and enlarged dialog images keep their original display.
An authored `data-reading-surface="original"` opts out; `"paper"` can explicitly opt in.
Detection runs only at build time, with no reader-side image analysis or extra downloads.

Article images open in a native modal dialog on click, Enter or Space. Preserve
their authored inline sizes and responsive picture sources, and replace the
small hover enlargement with a zoom cursor and visible keyboard focus. Keep
existing image links, interactive controls and authored dialogs intact;
`data-image-lightbox="off"` opts an image or its container out.
The viewer uses a neutral charcoal backdrop in both reading themes, showing the
original image colors within the viewport. Keep the viewer unframed and without
panel shadows. Its zoom and close controls are small, borderless icons in the
upper margin with 44 px hit areas; reserve green for keyboard focus. Place the
caption beneath the image, using the article's small mono figure index and muted
sans-serif description, rather than a toolbar title. Keep this caption attached
to short images on phones as well as to larger desktop figures.
Offer actual-size viewing with native
scrolling for detailed plots and tall figures. Close by Escape, backdrop click
or the close control, lock background scrolling while open and return focus to
the originating image without changing the reading position.

The scrolled utility row keeps
native Blog text and control colors over the shared backdrop. Copy-link stays outside the left reading margin;
reset legacy sidebar positioning offsets explicitly when the rail is absent.

`js/site-theme.js` applies the theme before CSS paints, with independent preferences:
Portfolio home and project details use `portfolio-theme`, defaulting to dark;
the standalone Blog under `/blogs/` uses `blog-reading-theme`, defaulting to light.
The Blog preview chapter belongs to the Portfolio and uses its preference.
Migrate the former `site-theme` into the Portfolio only. Ignore the old mirrored
`blog-theme` for the new Blog preference so a prior Portfolio choice cannot
override its light default. Theme toggles, URL overrides, new tabs, storage events
and BFCache `pageshow` synchronize only within the relevant area. The cover itself
remains monochrome ink in either Portfolio reading theme.
User-initiated theme toggles reuse the 360 ms whole-screen crossfade across
Portfolio chapters, project details and Blog pages. Capture complete old/new
palettes by suppressing per-element CSS transitions only during the fade. Keep
the overlay non-interactive; rapid toggles resolve to the latest choice without
moving focus or reading position. Initial paint, stored-preference sync, hidden
tabs, reduced motion and unsupported browsers apply the theme immediately.
Manual 3D Motion is stored separately as `portfolio-motion`. It never suppresses UI
feedback or plays the entrance again.

The lightweight `js/hero-loader.js` avoids the WebGL bundle on reduced-motion,
data-saving and directly opened reading pages. Direct reading-to-Cover and a later
reduced-motion release initialize only the finished geometry. A bundle completing
after chapter departure does not create a renderer until Cover is active again.

The production portfolio hero is the approved v32 sculpture cover, replacing the
former Wave. `js/hero.js` and `js/hero-sculpture/` own its source; the build emits
`assets/js/hero-sculpture.js`. Its material and base cover styles are in
`assets/css/hero-sculpture.css`, with chapter layout in `portfolio-chapters.css`, while copy remains in
`content/portfolio/home.json`. Do not load old Wave or article-demo code on home.

The cover uses a monochrome stone environment informed by onformative's AI Sculpting
spatial studies. A deep flared aperture and an original uneven carved form replace
the earlier ribbon/spiral composition. Build atmosphere through the relative scale
of architecture and sculpture, raking neutral light, cast/contact shadows and
multiscale mineral surface variation. Keep metalness and clearcoat at zero; avoid
colored rim lights, polished floor reflections and screen-space grain. Texture is
part of the material and affects diffuse response, roughness and surface normals.

Place the name, role, practice paragraph and adjacent Projects / Blog in
the dark left margin as a readable editorial caption. Use real Manrope Regular
outlines for the moderate display name and practice statement: a CSS 400/500 request
must not silently fall back to the older 600/700-only font subset.
Keep role and affiliation in smaller Inter, and the out-of-flow folio in quiet mono.
Keep the name, role and affiliation in their existing layout. Place `About me ↗` immediately below the
affiliation, in 11.5 px muted text with a faint underline and a 44 px touch height.
It is a secondary profile link without a number or button frame. On desktop,
accommodate it within the existing pause before the practice statement, keeping
that statement and the primary chapter links in their established positions.
Its hover and keyboard focus share the primary CTA response: a 480 ms underline
sweep from left to right over the faint resting line, 300 ms accent color, a 1 px
lift and a 2 px rightward arrow motion. Keep only the selected Cover link highlighted,
including when focus and pointer target different links. Reduced motion keeps
the color and line feedback immediate, with no lift or arrow translation.
Allow a little more height on phones so the link and practice copy remain separate.
Set the practice paragraph at 16 px on desktop and 15 px on small phones,
with 1.72 line height and a bounded reading width. Use three canonical phrases:
`Building 3D generative systems,`, `from model design and training`, and
`to geometry processing.` Give each phrase its own line at standard viewport sizes, retaining
ordinary spaces in the accessible text. Allow phrases to wrap under text zoom;
do not shrink the font or force no-wrap to preserve the line count.
Keep decorative geometry clear of actual text/action bounds during pointer motion.
Projects / Blog are unfilled chapter links with small mono numbers, Space Grotesk
labels, a single resting top hairline and the established hover line/arrow response.
Keep these labels compact at 12 px, with short rules on a 264 px action rail that
shrinks to the available width. Use a 22 px gap.
Align each small number and label on the same vertical center; do not independently
baseline-align the number against a centered label or add an upward offset.
Do not add a surrounding button frame or a filled primary action. Keep at least
44 px touch height. On compact screens, move the spatial scene below the introduction
and retain both primary actions and the profile link in the first viewport. CTA hover or keyboard focus
may subtly emphasize the sculpture or architecture.
The cover masthead keeps only the signature at left, including on mobile. The
primary actions and the About identity link are already within the introduction;
do not duplicate them in the cover masthead merely to fill the upper-right space. Reading chapters
keep the full masthead navigation.

Place a quiet down-chevron link to Projects at the bottom center of the first
viewport, with a 44 px hit area. Keep it visible even when a compact cover exceeds
the viewport height. Reuse the first-party chevron icon and restrained vertical
pulse; disable the pulse under Motion off or reduced motion. Keep keyboard focus
visible and honor reduced motion for the native section scroll.

The carved form refines once on the first cover load over about four seconds,
then remains finished. Continuous chapter scrolling never reverses geometry.
The active rules for scheduling, parallax, pause and fallback are specified above.
Keep source organization and font licenses in `docs/hero-sculpture.md` aligned
with the reproducible build.

Canonical timing:

| Token or value | Use |
| --- | --- |
| `--motion-fast` / 180ms | small opacity or color response |
| `--motion-base` / 240ms | text color and compact UI state |
| `--motion-slow` / 360ms | icon movement and image transform |
| `480ms --ease-emphasized` | signature underline and arrow reveal |

Rules:

- Animate `transform`, `opacity`, color, and underline scale.
- Do not animate dimensions, padding, or grid tracks on hover.
- Keep movement within 1 to 4px.
- Treat the sculpture canvas as the spatial-motion exception: fine-pointer input
  may drive restrained damped camera parallax, while the finished surface stays fixed. Keep the authored object orientation fixed and stop rendering at rest.
- Keep About as the static editorial portrait specified above; it adds no
  independent WebGL scene or point-cloud controls.
- Respect `prefers-reduced-motion`.
- Keyboard focus must expose the same meaning as hover.

Project and blog preview rows have no row-level hover state. Their media and
title link regions respond independently:

1. Hovering or focusing the media link scales its image to `1.02` with a slight
   filter adjustment. A moving preview waits for 220 ms of hover or keyboard
   focus and keeps the still visible until playback starts. Respect reduced
   motion and data saving. Keep touch activation available for navigation.
2. Hovering or focusing the title link moves it to `--accent-editorial` and
   reveals its destination icon where that title owns the destination cue. Use
   the boxed external-link icon for `target="_blank"` and a simple directional
   arrow for same-tab links. Portfolio-home Blog headlines are the exception:
   they use color only because their separate `Read post` action owns a
   persistent boxed external-link icon and the light-surface underline motion.

On the Portfolio About contact/profile index, group Email, LinkedIn, GitHub and
Google Scholar beneath one `Contact & profiles` label, in that order. Use the
existing unframed row grammar in a two-column desktop grid and one column on
phones. Give each row one small service icon before the copy—Envelope, LinkedIn,
GitHub or Mortarboard—and one quiet trailing destination icon. Use the directional
arrow for Email and the boxed external-link icon for the external profiles. Keep
the icons neutral at rest and move them to the interactive accent on hover or
keyboard focus. Do not introduce a separate button group for these profiles.

Do not add a card lift, background fill, shadow, border-color flash, or summary
animation to this state.

Hero CTA and Selected/All share the left-origin action-rule language. The Hero
chapter index places that rule on its top edge; light-surface controls keep it
below the text. Line thickness may differ by surface: 2px on the dark hero, 1px
on light editorial controls. Animated lines use the neutral
`--action-underline-*` tokens rather than a full-strength accent.

Light-surface text actions such as the CV download and publication or talk
links use underline motion only. Do not translate their text or icons on hover.

## Responsive Rules

- Preserve the information hierarchy when columns collapse.
- Keep title, metadata, and tag text large enough to scan on mobile.
- Do not let labels or actions resize their container on hover.
- Use one-column project and blog previews below the existing mobile breakpoint.
- Keep image aspect ratio stable.
- Avoid viewport-scaled font sizes outside established `clamp()` ranges.
- On compact project pages, reduce breadcrumbs to the useful section ancestor
  when the full trail would compete with the sidebar control or title. Blog
  articles omit breadcrumbs entirely.
- On mobile, the floating sidebar toggle hides while scrolling down and returns
  when scrolling up or reaching the top. Keep it visible while navigation is
  open so the control does not sit over long-form headings and preview media.
- Blog-home back-to-top remains desktop-only, while long-form post pages keep
  the compact control available on mobile as an end-to-top reading affordance.
- Persistent long-form TOC and share controls are desktop-only reading rails.
  Anchor both to the shared reading-column tokens so they remain outside the
  article body; compact screens use the native Contents disclosure above it.

## Change Checklist

Before merging a visual change, confirm:

- The change uses an existing token or adds a clearly semantic token.
- Bright cyan indicates action or active state, not general emphasis.
- Project and blog previews still share one visual system while retaining their
  artifact- and publication-specific hierarchy.
- No new badge, pill, card surface, shadow, or divider was added unnecessarily.
- Small text still fits one of the three established roles.
- Hover and keyboard focus convey the same action.
- Motion uses the established duration and easing scale.
- The layout is checked at desktop, 390px mobile, and a wide viewport.
- `npm run build` and the rendered-site check pass.
