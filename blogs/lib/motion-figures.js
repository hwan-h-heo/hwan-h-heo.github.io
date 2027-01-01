const fs = require('node:fs');
const path = require('node:path');
const { escapeHtml } = require('./seo-utils');
const { render: icon } = require('../../assets/js/site-icons');

const reading = require('../../scripts/htmaniml/reading.cjs');
const figures = require('../../scripts/htmaniml/figures.json');

function renderMotionFigures(html, postId, language, assets) {
    const ko = language === 'kor';
    const lang = ko ? 'ko' : 'en';
    const tr = (en, kor) => ko ? kor : en;
    const seen = new Set();
    const sources = [];
    const rendered = html.replace(/<!--\s*htmaniml:([a-z0-9-]+)((?: +[a-zA-Z0-9_-]+\.(?:jpg|png|gif|webp))*)\s*-->/g, (_, name, files) => {
        if (seen.has(name)) throw Error('Duplicate figure ' + name + ' in ' + postId);
        seen.add(name);
        const dir = path.join(__dirname, '..', 'posts', postId, 'assets');
        const base = '/blogs/posts/' + postId + '/assets/' + name;
        const requireAsset = filename => {
            const file = path.join(dir, filename);
            fs.accessSync(file);
            assets?.add(file);
        };
        const originals = files.split(' ').filter(Boolean);
        const references = originals.map((filename, i) => {
            requireAsset(filename);
            const suffix = originals.length > 1 ? ' ' + (i + 1) : '';
            const label = tr('Original', '원본') + suffix;
            return `<a href="/blogs/posts/${postId}/assets/${filename}" target="_blank" rel="noopener">${label}</a>`;
        }).join(' · ');
        const { mode, pose = 1, caption, credit } = reading[name];
        const data = figures[name];
        if (data?.mode !== mode || data.pose !== pose) throw Error('Re-export ' + name + ' with scripts/htmaniml/build.mjs');
        const title = escapeHtml(data.title[lang]);
        const interactive = mode === 'interactive';
        const auto = mode === 'auto';
        const captions = interactive ? data.captions.map(step => step[lang]) : [];
        if (!title || (interactive && (!captions.length || !captions.every(Boolean)))) throw Error('Missing ' + lang + ' labels in ' + name);
        const suffixes = ['-' + lang + '-dark.webp', '-' + lang + '-light.webp'];
        if (mode !== 'still') suffixes.push('.html', '-player.js');
        for (const suffix of suffixes) requireAsset(name + suffix);
        const label = tr('Play', '재생');
        const next = tr('Next step', '다음 단계');
        const open = tr('Open in a new tab', '새 탭에서 크게 보기');
        const player = `${base}.html?lang=${lang}`;
        const attrs = interactive ? `data-captions="${escapeHtml(JSON.stringify(captions))}"` :
            auto ? `data-deck="${player}" data-steps="${data.steps}"` : '';
        const overlay = interactive ?
            `<button type="button" class="motion-surface" aria-label="${next}" tabindex="-1" hidden></button>` : '';
        const replay = auto ? `<button class="motion-once motion-play" type="button" aria-label="${label}" hidden>${icon('caret-right-fill')}</button>` : '';
        const cite = credit?.[1] ? `<a href="${escapeHtml(credit[1])}">${escapeHtml(credit[0])}</a>` :
            credit ? escapeHtml(credit[0]) : '';
        const byline = cite ? ` · ${cite}` : '';
        const links = references ? ` <span class="motion-originals">${references}</span>` : '';
        if (!caption && references) sources.push(`<li>${title}${links}</li>`);
        const labelRow = caption ? `<figcaption><span class="post-figure-index"></span><span class="post-figure-caption">${escapeHtml(caption)}${byline}${links}</span>${replay}</figcaption>` : replay;
        const controls = interactive ? `<div class="motion-bar" role="group" aria-label="${title}">
        <button type="button" class="motion-play" hidden>${icon('caret-right-fill')}<span>${label}</span></button>
        <input type="range" min="0" max="${(captions.length - 1) * 1000}" value="0" step="1" hidden aria-label="${tr('Animation timeline', '애니메이션 탐색')}">
        <button type="button" class="motion-prev" hidden aria-label="${tr('Previous step', '이전 단계')}" disabled>${icon('arrow-left')}</button>
        <span class="motion-count" hidden>1 / ${captions.length}</span>
        <button type="button" class="motion-next" hidden aria-label="${next}">${icon('arrow-right')}</button>
        <a class="motion-open" target="_blank" rel="noopener" href="${player}" aria-label="${open}" title="${open}">${icon('box-arrow-up-right')}</a>
    </div>
    <span class="motion-status visually-hidden" aria-live="polite"></span>` : '';
        return `<figure class="motion-figure post-media post-media--editorial" id="figure-${name}" data-mode="${mode}" data-motion-figure="${lang}"
    ${mode === 'still' ? '' : 'data-image-lightbox="off"'} ${attrs} aria-label="${title}">
    <div class="motion-stage">
        <picture>
            <source media="(prefers-color-scheme: dark)" srcset="${base}-${lang}-dark.webp">
            <img src="${base}-${lang}-light.webp" width="1280" height="720" loading="lazy" decoding="async" data-reading-surface="original" alt="${title}">
        </picture>
        ${overlay}
    </div>
    ${controls}
    ${labelRow}
</figure>`;
    });
    if (rendered.includes('htmaniml:')) throw Error('Unresolved motion figure in ' + postId);
    if (!sources.length) return rendered;
    return rendered + `<details class="motion-sources">
    <summary>${tr('Original figures', '원본 그림')}</summary>
    <ul>${sources.join('')}</ul>
</details>`;
}

// Both source audits need the files behind each marker before stripping HTML comments.
function collectMotionAssets(file, source, assets) {
    const language = /^content-(eng|kor)\.md$/.exec(path.basename(file))?.[1];
    if (!language || !source.includes('htmaniml:')) return;
    const postId = path.basename(path.dirname(file));
    renderMotionFigures(source.replace(/```[^]*?```/g, ''), postId, language, assets);
}

module.exports = { renderMotionFigures, collectMotionAssets };
