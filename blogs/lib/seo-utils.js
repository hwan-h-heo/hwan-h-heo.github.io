const { SITE_URL } = require('./site-config');
const { getPostSeriesIds, getPostLanguage, getPostLanguageNotice, getArchivedTagSet } = require('../js/site-data-client');
const { render: renderSiteIcon } = require('../../assets/js/site-icons');
const {
    getPostRoute,
    getSeriesRoute,
    getTagRoute
} = require('./site-routes');
const {
    getBlogCoverPreviewUrl,
    isAnimatedCover
} = require('../js/blog-cover-media');

const LANGUAGE_META = {
    eng: {
        htmlLang: 'en',
        hreflang: 'en',
        label: 'English',
        shortLabel: 'ENG',
        locale: 'en-US'
    },
    kor: {
        htmlLang: 'ko',
        hreflang: 'ko',
        label: 'Korean',
        shortLabel: 'KOR',
        locale: 'ko-KR'
    }
};

function escapeHtml(value) {
    return String(value || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function escapeXml(value) {
    return escapeHtml(value);
}

function stripHtml(value) {
    return String(value || '')
        .replace(/<br\s*\/?>/gi, ' ')
        .replace(/<[^>]+>/g, ' ')
        .replace(/&amp;/g, '&')
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/\s+/g, ' ')
        .trim();
}

function truncateText(value, maxLength = 160) {
    const text = stripHtml(value);
    if (text.length <= maxLength) {
        return text;
    }
    const truncated = text.slice(0, maxLength + 1).replace(/\s+\S*$/, '').trim();
    return truncated || text.slice(0, maxLength).trim();
}

function getLanguageMeta(lang) {
    return LANGUAGE_META[lang] || LANGUAGE_META.eng;
}

function getTextHtmlLang(value, lang = 'eng') {
    return lang === 'kor' && /[\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]/.test(String(value || '')) ? 'ko' : 'en';
}

function getPostTitle(post, lang = 'eng') {
    return post[`title_${lang}`] || post.title_eng || post.id;
}

function getPostSubtitle(post, lang = 'eng', options = {}) {
    const subtitle = post[`subtitle_${lang}`] || post.subtitle_eng || '';
    return options.truncate === false ? stripHtml(subtitle) : truncateText(subtitle);
}

function getPostLanguageRoute(post, lang = 'eng') {
    const resolvedLang = getPostLanguage(post, lang);
    return getPostRoute(post, resolvedLang);
}

function getPostCanonicalUrl(post, lang = 'eng') {
    return `${SITE_URL}${getPostLanguageRoute(post, lang)}`;
}

function getAbsoluteUrl(value) {
    const text = String(value || '').trim();
    if (!text) {
        return '';
    }
    if (/^https?:\/\//i.test(text)) {
        return text;
    }
    return `${SITE_URL}/${text.replace(/^\/+/, '')}`;
}

function isValidDateString(value) {
    return typeof value === 'string'
        && /^\d{4}-\d{2}-\d{2}$/.test(value)
        && !Number.isNaN(new Date(`${value}T00:00:00Z`).getTime());
}

function formatDate(value, lang = 'eng', options = {}) {
    const date = new Date(`${value}T00:00:00`);
    if (Number.isNaN(date.getTime())) {
        return '';
    }

    return date.toLocaleDateString(getLanguageMeta(lang).locale, {
        year: options.year || 'numeric',
        month: options.month || 'long',
        day: options.day || 'numeric'
    });
}

function formatShortDate(value, lang = 'eng') {
    const date = new Date(`${value}T00:00:00`);
    if (Number.isNaN(date.getTime())) {
        return '';
    }

    return date.toLocaleDateString(getLanguageMeta(lang).locale, {
        year: 'numeric',
        month: 'short'
    });
}

function getSeriesTitle(siteData, seriesId, lang = 'eng') {
    return siteData.series?.[seriesId]?.[lang] || siteData.series?.[seriesId]?.eng || 'Series';
}

function renderPostLanguageNotice(post, lang) {
    const notice = getPostLanguageNotice(post, lang);
    return `<span class="post-language-note" data-post-language-note${notice ? '' : ' hidden'}>${escapeHtml(notice)}</span>`;
}

function renderTags(post, siteData = null, lang = 'eng') {
    const archivedTags = siteData ? getArchivedTagSet(siteData) : new Set();
    return (post.tags || [])
        .map((tag) => {
            if (archivedTags.has(tag)) {
                return `<a class="post-tag" href="${escapeHtml(getTagRoute(tag, lang))}">${escapeHtml(tag)}</a>`;
            }
            return `<span class="post-tag">${escapeHtml(tag)}</span>`;
        })
        .join('<span class="post-tag-separator" aria-hidden="true">·</span>');
}

function getFeaturedPost(siteData) {
    const featuredPostId = siteData.blogHome?.featuredPostId;
    const configuredPost = featuredPostId
        ? (siteData.postById?.[featuredPostId] || siteData.posts.find((post) => post.id === featuredPostId))
        : null;
    if (configuredPost) {
        return configuredPost;
    }

    return siteData.posts.find((post) => post.category === 'post') || siteData.posts[0] || null;
}

function renderBlogCoverImage(post, title, options = {}) {
    const source = post.coverVideo || post.cover || '/assets/blog_bg.jpeg';
    const keepAnimated = post.animatedPreview === true && isAnimatedCover(source);
    const preview = getBlogCoverPreviewUrl(post, options.variant);
    const autoplaySource = keepAnimated
        ? ` data-autoplay-src="${escapeHtml(source)}"`
        : '';
    const animatedSource = !keepAnimated && isAnimatedCover(source)
        ? ` data-animated-src="${escapeHtml(source)}"`
        : '';
    const loading = options.eager ? 'eager' : 'lazy';
    const fetchPriority = options.eager ? ' fetchpriority="high"' : '';
    const alt = options.alt || `${title} cover image`;

    return `<img src="${escapeHtml(preview)}" data-blog-cover data-preview-src="${escapeHtml(preview)}"${autoplaySource}${animatedSource} alt="${escapeHtml(alt)}" loading="${loading}" decoding="async"${fetchPriority}>`;
}

function renderPostPreview(post, lang, siteData, options = {}) {
    const title = getPostTitle(post, lang);
    const subtitle = getPostSubtitle(post, lang, { truncate: false });
    const seriesTitle = getSeriesTitle(siteData, post.series, lang);
    const url = getPostLanguageRoute(post, lang);
    const tagsHtml = renderTags(post, siteData, lang);
    const layoutClass = options.mediaSide === 'right' ? ' post-preview-media-right' : '';

    return `
        <article class="post-preview${layoutClass}" data-post-id="${escapeHtml(post.id)}" data-post-category="${escapeHtml(post.category)}">
            <div class="post-card-link">
                <a href="${escapeHtml(url)}" class="post-card-cover" aria-label="${lang === 'kor' ? '글 읽기' : 'Read'} ${escapeHtml(title)}">
                    ${renderBlogCoverImage(post, title)}
                </a>
                <div class="post-card-body">
                    <div class="post-card-eyebrow post-series-context">
                        <span class="post-series-context-label">SERIES</span>
                        <span class="post-series-context-separator" aria-hidden="true">/</span>
                        <span class="post-series-context-value" data-post-series>${escapeHtml(seriesTitle)}</span>
                    </div>
                    <h3 class="post-title" lang="${escapeHtml(getTextHtmlLang(title, lang))}"><a href="${escapeHtml(url)}">${escapeHtml(title)}</a></h3>
                    ${subtitle ? `<p class="post-subtitle" lang="${escapeHtml(getTextHtmlLang(subtitle, lang))}">${escapeHtml(subtitle)}</p>` : ''}
                    <p class="post-meta">
                        <time datetime="${escapeHtml(post.date)}">${escapeHtml(formatDate(post.date, lang))}</time>
                        ${renderPostLanguageNotice(post, lang)}
                    </p>
                    ${tagsHtml ? `<div class="post-tag-row">${tagsHtml}</div>` : ''}
                </div>
            </div>
        </article>
    `;
}

function renderFeaturedPost(siteData, lang = 'eng') {
    const featuredPost = getFeaturedPost(siteData);
    if (!featuredPost) {
        return '';
    }

    const title = getPostTitle(featuredPost, lang);
    const subtitle = getPostSubtitle(featuredPost, lang, { truncate: false });
    const seriesTitle = getSeriesTitle(siteData, featuredPost.series, lang);
    const url = getPostLanguageRoute(featuredPost, lang);
    const tagsHtml = renderTags(featuredPost, siteData, lang);

    return `
            <article class="blog-feature-card" data-post-id="${escapeHtml(featuredPost.id)}">
                <div class="blog-feature-label">
                    <span data-feature-label>Featured</span>
                </div>
                <a class="blog-feature-cover" href="${escapeHtml(url)}" aria-label="${lang === 'kor' ? '글 읽기' : 'Read'} ${escapeHtml(title)}">
                    ${renderBlogCoverImage(featuredPost, title, { eager: true })}
                </a>
                <div class="blog-feature-copy">
                    <div class="blog-feature-meta post-series-context">
                        <span class="post-series-context-label">SERIES</span>
                        <span class="post-series-context-separator" aria-hidden="true">/</span>
                        <span class="post-series-context-value" data-feature-series>${escapeHtml(seriesTitle)}</span>
                    </div>
                    <h2 lang="${escapeHtml(getTextHtmlLang(title, lang))}"><a href="${escapeHtml(url)}">${escapeHtml(title)}</a></h2>
                    ${subtitle ? `<p class="blog-feature-subtitle" lang="${escapeHtml(getTextHtmlLang(subtitle, lang))}">${escapeHtml(subtitle)}</p>` : ''}
                    <div class="blog-feature-publication">
                        <time class="blog-feature-date" datetime="${escapeHtml(featuredPost.date)}">${escapeHtml(formatDate(featuredPost.date, lang))}</time>
                        ${renderPostLanguageNotice(featuredPost, lang)}
                    </div>
                    ${tagsHtml ? `<div class="post-tag-row">${tagsHtml}</div>` : ''}
                    <a class="blog-feature-read" href="${escapeHtml(url)}" aria-label="${lang === 'kor' ? '글 읽기' : 'Read'} ${escapeHtml(title)}">
                        <span data-feature-read-label>${lang === 'kor' ? '글 읽기' : 'Read post'}</span>
                        ${renderSiteIcon('arrow-right')}
                    </a>
                </div>
            </article>
    `;
}

function renderSeriesGroups(siteData, lang = 'eng') {
    const postsBySeries = {};
    siteData.posts.forEach((post) => {
        getPostSeriesIds(post).forEach((seriesId) => {
            if (!postsBySeries[seriesId]) {
                postsBySeries[seriesId] = [];
            }
            postsBySeries[seriesId].push(post);
        });
    });

    return Object.entries(postsBySeries)
        .sort(([, firstPosts], [, secondPosts]) => new Date(secondPosts[0].date) - new Date(firstPosts[0].date))
        .map(([seriesId, posts]) => {
            const seriesTitle = getSeriesTitle(siteData, seriesId, lang);
            const latestPost = posts[0];
            const itemsHtml = posts.map((post) => {
                const title = getPostTitle(post, lang);
                return `
                        <li data-series-post-id="${escapeHtml(post.id)}">
                            <a href="${escapeHtml(getPostLanguageRoute(post, lang))}" lang="${escapeHtml(getTextHtmlLang(title, lang))}">${escapeHtml(title)}</a>
                            <span class="post-meta-sm"><time datetime="${escapeHtml(post.date)}">${escapeHtml(formatShortDate(post.date, lang))}</time>${renderPostLanguageNotice(post, lang)}</span>
                        </li>
                `;
            }).join('');
            const seriesRoute = getSeriesRoute(seriesId, lang);

            return `
                    <article class="series-group" data-series-id="${escapeHtml(seriesId)}">
                        <div class="series-card-header">
                            <span class="series-card-kicker">Series</span>
                            <h3 class="series-title" lang="${escapeHtml(getTextHtmlLang(seriesTitle, lang))}">
                                <a href="${escapeHtml(seriesRoute)}">
                                    <span data-series-title>${escapeHtml(seriesTitle)}</span>
                                    ${renderSiteIcon('arrow-up-right')}
                                </a>
                            </h3>
                            <div class="series-card-meta">
                                <span data-series-count>${posts.length} items</span>
                                <span><span data-series-latest-label>Latest</span> <time datetime="${escapeHtml(latestPost.date)}">${escapeHtml(formatShortDate(latestPost.date, lang))}</time></span>
                            </div>
                        </div>
                        <ol class="series-post-list">
                            ${itemsHtml}
                        </ol>
                    </article>
            `;
        }).join('');
}

function getLanguageAlternates(paths) {
    const links = Object.entries(paths).map(([lang, route]) => ({
        lang,
        hreflang: getLanguageMeta(lang).hreflang,
        href: getAbsoluteUrl(route)
    }));
    if (paths.eng) {
        links.push({ lang: 'x-default', hreflang: 'x-default', href: getAbsoluteUrl(paths.eng) });
    }
    return links;
}

function getPostAlternates(post) {
    return getLanguageAlternates(Object.fromEntries(post.languages.map(lang => [lang, getPostLanguageRoute(post, lang)])));
}

function renderAlternateLinks(links) {
    return links.map(({ hreflang, href }) =>
        `    <link rel="alternate" hreflang="${hreflang}" href="${escapeHtml(href)}" />`
    ).join('\n');
}

function renderListingLanguageLink({ paths, language }) {
    const ko = language === 'kor';
    const other = ko ? 'eng' : 'kor';
    const label = ko ? 'Switch to English' : '한국어로 전환';
    return `<a id="lang-toggle-main" class="blog-home-language" href="${escapeHtml(paths[other])}" hreflang="${getLanguageMeta(other).hreflang}" aria-label="${label}" title="${label}">${ko ? 'A' : '가'}</a>`;
}

// siteData.posts is the published, newest-first list. Insert only the page being
// viewed when previewing an unlisted post, never its unlisted siblings.
function getReadingOrder(siteData, post) {
    const posts = siteData.posts;
    if (posts.some(entry => entry.id === post.id)) return posts;
    return [...posts, post].sort((a, b) => b.date.localeCompare(a.date));
}

function renderReadingTitle(entry, lang) {
    const notice = getPostLanguageNotice(entry, lang);
    const text = escapeHtml(getPostTitle(entry, lang));
    return notice
        ? `<span lang="en">${text}</span> <small class="post-language-note">${escapeHtml(notice)}</small>`
        : text;
}

function renderChronologicalPostNavigation(siteData, post, lang = 'eng') {
    const posts = getReadingOrder(siteData, post);
    const index = posts.findIndex(entry => entry.id === post.id);
    const ko = lang === 'kor';

    function card(entry, older) {
        if (!entry) return '';
        const label = older ? (ko ? '이전 글' : 'Previous post') : (ko ? '다음 글' : 'Next post');
        const icon = renderSiteIcon(older ? 'arrow-left' : 'arrow-right');
        return `
            <a class="post-nav-card is-${older ? 'older' : 'next'}" rel="${older ? 'prev' : 'next'}" href="${escapeHtml(getPostLanguageRoute(entry, lang))}">
                <span class="post-nav-kicker">
                    ${older ? icon : ''}<span>${label}</span>
                    <time datetime="${entry.date}">${formatDate(entry.date, lang, { month: 'short' })}</time>${older ? '' : icon}
                </span>
                <strong>${renderReadingTitle(entry, lang)}</strong>
            </a>`;
    }

    if (posts.length < 2) return '';
    return `<nav class="post-nav-grid" aria-label="${ko ? '발행일순 글 탐색' : 'Posts by publication date'}">
        ${card(posts[index + 1], true)}
        ${card(posts[index - 1], false)}
    </nav>`;
}

function renderSeriesNavigation(siteData, post, lang = 'eng') {
    const ko = lang === 'kor';
    const order = getReadingOrder(siteData, post);
    const groups = getPostSeriesIds(post).map(id => ({
        id,
        entries: order.filter(entry => getPostSeriesIds(entry).includes(id))
    })).filter(group => group.entries.length > 1);
    if (!groups.length) return '';

    const lists = groups.map(({ id, entries }, groupIndex) => {
        // Newest first, with stable installment numbers counted from the oldest post.
        const position = entries.length - entries.findIndex(entry => entry.id === post.id);
        const items = entries.map((entry, index) => {
            const current = entry.id === post.id;
            const info = current
                ? `<span class="reading-series-current">${ko ? '현재 글' : 'Reading now'}</span>`
                : `<time datetime="${entry.date}">${formatShortDate(entry.date, lang)}</time>`;
            const row = `
                <span class="reading-series-index" aria-hidden="true">${String(entries.length - index).padStart(2, '0')}</span>
                <span class="reading-series-title">${renderReadingTitle(entry, lang)}</span>
                ${info}`;
            return current
                ? `<li><span class="reading-series-row" aria-current="page">${row}</span></li>`
                : `<li><a class="reading-series-row" href="${escapeHtml(getPostLanguageRoute(entry, lang))}">${row}</a></li>`;
        }).join('');

        return `
            <details class="reading-series" data-series-id="${escapeHtml(id)}"${groupIndex === 0 ? ' open' : ''}>
                <summary>
                    <span class="reading-series-label">Series</span>
                    <strong>${escapeHtml(getSeriesTitle(siteData, id, lang))}</strong>
                    <span class="reading-series-position">${position} / ${entries.length}</span>
                    ${renderSiteIcon('chevron-down')}
                </summary>
                <ol reversed>${items}</ol>
            </details>`;
    }).join('');

    return `<nav id="post-series" class="post-series" aria-label="${ko ? '시리즈 목차' : 'In this series'}">${lists}</nav>`;
}

function serializeStructuredData(value) {
    return JSON.stringify(value).replace(/</g, '\\u003c');
}

module.exports = {
    LANGUAGE_META,
    escapeHtml,
    escapeXml,
    formatDate,
    formatShortDate,
    getAbsoluteUrl,
    getFeaturedPost,
    getLanguageMeta,
    getLanguageAlternates,
    renderAlternateLinks,
    renderListingLanguageLink,
    getPostAlternates,
    getPostCanonicalUrl,
    getPostSubtitle,
    getPostLanguageRoute,
    getPostTitle,
    getSeriesTitle,
    isValidDateString,
    renderChronologicalPostNavigation,
    renderFeaturedPost,
    renderPostPreview,
    renderSeriesGroups,
    renderSeriesNavigation,
    renderTags,
    serializeStructuredData,
    stripHtml,
    truncateText
};
