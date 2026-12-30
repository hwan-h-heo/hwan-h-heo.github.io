const { SITE_URL } = require('./site-config');
const { getBlogHomeRoute } = require('./site-routes');
const { isFromArchive } = require('./site-data');
const { render: renderSiteIcon } = require('../../assets/js/site-icons');
const { getPostSocialImage, renderSocialImageMetadata } = require('./social-images');
const {
    escapeHtml,
    getLanguageMeta,
    getLanguageAlternates,
    getSeriesTitle,
    renderAlternateLinks,
    renderListingLanguageLink,
    renderPostPreview,
    serializeStructuredData
} = require('./seo-utils');

function renderArchiveEntries(posts, siteData, language) {
    let archiveStarted = false;

    return posts.map((post, index) => {
        const fromArchive = isFromArchive(post, siteData);
        const fromArchiveHeading = index > 0 && fromArchive && !archiveStarted
            ? `
                        <div class="blog-home-era-break">
                            <h3>
                                <span class="blog-home-era-index" aria-hidden="true">02</span>
                                <span>From the Archive</span>
                            </h3>
                            <span class="blog-home-era-rule" aria-hidden="true"></span>
                        </div>`
            : '';

        if (fromArchive) {
            archiveStarted = true;
        }

        return `${fromArchiveHeading}${renderPostPreview(post, language, siteData, {
            mediaSide: fromArchive ? 'left' : 'right'
        })}`;
    }).join('');
}

function renderArchivePage(page, siteData) {
    const { language, archive } = page;
    const { posts, seriesId, tag } = archive;
    const ko = language === 'kor';
    const htmlLang = getLanguageMeta(language).htmlLang;
    const home = getBlogHomeRoute(language);
    const canonicalUrl = SITE_URL + page.path;
    const topic = seriesId ? getSeriesTitle(siteData, seriesId, language) : tag;
    const suffix = seriesId ? (ko ? '시리즈' : 'Series') : (ko ? '관련 글' : 'Articles');
    const title = `${topic} ${suffix}`;
    const descriptions = seriesId ? siteData.series?.[seriesId]?.description : siteData.tagDescriptions?.[tag];
    const description = descriptions?.[language] || (ko
        ? `허환의 기술 블로그에서 ${topic} 관련 연구와 구현 과정을 다룬 글을 모았습니다.`
        : `Research and implementation notes on ${topic} by Hwan Heo.`);
    const count = ko ? `글 ${posts.length}편` : `${posts.length} ${posts.length === 1 ? 'article' : 'articles'}`;
    const socialImage = getPostSocialImage(posts[0]);
    const structuredData = {
        '@context': 'https://schema.org',
        '@type': 'CollectionPage',
        name: title,
        inLanguage: htmlLang,
        description,
        url: canonicalUrl,
        isPartOf: {
            '@type': 'Blog',
            name: "Hwan Heo's Blog",
            url: SITE_URL + home
        }
    };

    const postHtml = renderArchiveEntries(posts, siteData, language);
    const archiveContext = seriesId ? 'Series Index' : 'Topic Index';

    return `<!DOCTYPE html>
<html lang="${htmlLang}">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
        <meta name="description" content="${escapeHtml(description)}" />
        <meta name="author" content="Hwan Heo" />
        <title>${escapeHtml(title)} | Hwan Heo</title>
        <link rel="canonical" href="${canonicalUrl}" />
${renderAlternateLinks(getLanguageAlternates(page.paths))}
        <meta property="og:type" content="website" />
        <meta property="og:title" content="${escapeHtml(title)}" />
        <meta property="og:description" content="${escapeHtml(description)}" />
        <meta property="og:url" content="${canonicalUrl}" />
${renderSocialImageMetadata(socialImage, `${posts[0].title_eng} cover image`)}
        <meta name="twitter:card" content="summary_large_image" />
        <meta name="twitter:title" content="${escapeHtml(title)}" />
        <meta name="twitter:description" content="${escapeHtml(description)}" />
        <script type="application/ld+json">${serializeStructuredData(structuredData)}</script>
        <link rel="icon" type="image/x-icon" href="/assets/favicon.ico" />
        <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Manrope:wght@500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet" />
        <link href="/blogs/css/blog.css" rel="stylesheet" />
        <link href="/blogs/css/typography.css" rel="stylesheet" />
        <link href="/assets/css/site-icons.css" rel="stylesheet" />
        <script src="/assets/js/site-icons.js"></script>
        <script src="/js/site-theme.js"></script>
        <link href="/assets/css/site-theme.css" rel="stylesheet">
        <link href="/blogs/css/site-reading.css" rel="stylesheet">
    </head>
    <body class="blog-home-page blog-archive-page site-reading">
        <main class="main blog-home-main">
            <nav class="blog-home-topbar" id="blogHomeTopbar" aria-label="Blog utilities">
                <div class="blog-utility-start">
                    <a class="blog-home-back" href="${home}" aria-label="${ko ? '블로그 홈으로' : 'Back to blog home'}">
                        ${renderSiteIcon('arrow-left')}
                        <span>Blog</span>
                    </a>
                    <div class="blog-destinations">
                        <a href="/">Portfolio</a>
                        <details class="blog-labs">
                            <summary>Labs</summary>
                            <div class="blog-labs-panel">
                                <a href="/blogs/3DViewer/">3D Viewer</a>
                                <a href="/blogs/editor/">Markdown Editor</a>
                            </div>
                        </details>
                    </div>
                </div>
                <div class="blog-home-toolbar-actions">
                    <form id="blog-home-search-form" class="blog-home-search" role="search" data-collapsible-search>
                        <label class="visually-hidden" for="blog-home-search-input">${ko ? '블로그 글 검색' : 'Search posts'}</label>
                        <input type="text" id="blog-home-search-input" placeholder="${ko ? '검색…' : 'Search...'}">
                        <button type="submit" aria-label="${ko ? '검색' : 'Search'}">
                            ${renderSiteIcon('search')}
                        </button>
                    </form>
                    <button class="blog-theme-toggle" type="button" data-theme-toggle aria-label="Toggle color theme" aria-pressed="false">
                        ${renderSiteIcon('moon-stars', { className: 'theme-toggle-icon' })}
                    </button>
                    ${renderListingLanguageLink(page)}
                </div>
            </nav>

            <header class="masthead blog-home-hero blog-editorial-utility-hero">
                <div class="blog-shell blog-hero-shell">
                    <div class="blog-editorial-utility-copy">
                        <div class="blog-editorial-imprint">
                            <div class="blog-editorial-brandline" lang="en">
                                <span class="blog-editorial-index">00</span>
                                <span class="blog-editorial-separator" aria-hidden="true">/</span>
                                <span class="blog-home-kicker">${escapeHtml(archiveContext)}</span>
                            </div>
                            <span class="blog-editorial-edition" lang="en">Hwan's Blog</span>
                        </div>
                        <h1>${escapeHtml(title)}</h1>
                        <p lang="${htmlLang}">${escapeHtml(description)}</p>
                    </div>
                </div>
            </header>

            <div class="blog-shell blog-home-container">
                <section class="blog-home-archive blog-editorial-archive" aria-labelledby="archive-posts-heading">
                    <div class="blog-home-archive-head blog-editorial-section-head">
                        <h2 id="archive-posts-heading">
                            <span class="blog-home-archive-index" aria-hidden="true">01</span>
                            <span>Articles</span>
                        </h2>
                        <span class="blog-home-archive-rule" aria-hidden="true"></span>
                        <span class="blog-archive-count">${count}</span>
                    </div>
                    <div class="blog-home-tab-content">
                        ${postHtml}
                    </div>
                </section>
            </div>
        </main>
        <script src="/blogs/js/blog-cover-media.js"></script>
        <script src="/blogs/js/blog-shell.js"></script>
        <script src="/blogs/js/theme-toggle.js"></script>
    </body>
</html>`;
}

module.exports = {
    renderArchivePage
};
