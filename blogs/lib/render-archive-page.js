const { SITE_URL } = require('./site-config');
const { isFromArchive } = require('./site-data');
const { render: renderSiteIcon } = require('../../assets/js/site-icons');
const { getPostSocialImage, renderSocialImageMetadata } = require('./social-images');
const {
    escapeHtml,
    renderPostPreview,
    serializeStructuredData
} = require('./seo-utils');

function renderArchiveEntries(posts, siteData) {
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

        return `${fromArchiveHeading}${renderPostPreview(post, 'eng', siteData, {
            mediaSide: fromArchive ? 'left' : 'right'
        })}`;
    }).join('');
}

function renderArchivePage({ title, description, descriptionKor, canonicalPath, posts, siteData, archiveKind = 'tag' }) {
    const canonicalUrl = `${SITE_URL}${canonicalPath}`;
    const socialImage = getPostSocialImage(posts[0]);
    const structuredData = {
        '@context': 'https://schema.org',
        '@type': 'CollectionPage',
        name: title,
        description,
        url: canonicalUrl,
        isPartOf: {
            '@type': 'Blog',
            name: "Hwan Heo's Blog",
            url: `${SITE_URL}/blogs/`
        }
    };

    const postHtml = renderArchiveEntries(posts, siteData);
    const archiveContext = archiveKind === 'series' ? 'Series Index' : 'Topic Index';

    return `<!DOCTYPE html>
<html lang="en">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
        <meta name="description" content="${escapeHtml(description)}" />
        <meta name="author" content="Hwan Heo" />
        <title>${escapeHtml(title)} | Hwan Heo</title>
        <link rel="canonical" href="${canonicalUrl}" />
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
                    <a class="blog-home-back" href="/blogs/" aria-label="Back to blog home">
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
                        <label class="visually-hidden" for="blog-home-search-input">Search posts</label>
                        <input type="text" id="blog-home-search-input" placeholder="Search...">
                        <button type="submit" aria-label="Search">
                            ${renderSiteIcon('search')}
                        </button>
                    </form>
                    <button class="blog-theme-toggle" type="button" data-theme-toggle aria-label="Toggle color theme" aria-pressed="false">
                        ${renderSiteIcon('moon-stars', { className: 'theme-toggle-icon' })}
                    </button>
                    <button id="lang-toggle-main" class="blog-home-language" type="button" aria-label="한국어로 전환" title="한국어로 전환">가</button>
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
                        <p lang="en"${descriptionKor ? ` data-archive-kor="${escapeHtml(descriptionKor)}"` : ''}>${escapeHtml(description)}</p>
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
                        <span class="blog-archive-count">${posts.length} ${posts.length === 1 ? 'article' : 'articles'}</span>
                    </div>
                    <div class="blog-home-tab-content">
                        ${postHtml}
                    </div>
                </section>
            </div>
        </main>
        <script src="/blogs/js/site-data-client.js"></script>
        <script src="/blogs/js/blog-cover-media.js"></script>
        <script src="/blogs/js/blog-shell.js"></script>
        <script src="/blogs/js/theme-toggle.js"></script>
        <script src="/blogs/js/archive-page.js"></script>
    </body>
</html>`;
}

module.exports = {
    renderArchivePage
};
