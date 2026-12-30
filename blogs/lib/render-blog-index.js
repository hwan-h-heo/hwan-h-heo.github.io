const { SITE_URL } = require('./site-config');
const { isFromArchive } = require('./site-data');
const { getPostSeriesIds } = require('../js/site-data-client');
const { getPortfolioAuthor, getPortfolioProfile } = require('./portfolio-profile');
const { getPostSocialImage, getSocialImage, renderSocialImageMetadata } = require('./social-images');
const {
    escapeHtml,
    getFeaturedPost,
    getLanguageAlternates,
    getLanguageMeta,
    renderAlternateLinks,
    renderListingLanguageLink,
    renderFeaturedPost,
    renderPostPreview,
    renderSeriesGroups,
    serializeStructuredData
} = require('./seo-utils');

const BLOG_TITLE = '3D Generative AI and CUDA Engineering | Hwan Heo';
const BLOG_DESCRIPTION = 'Technical articles on sparse 3D generation, neural rendering, mesh processing, CUDA kernels, and production inference optimization.';

function replaceOrFail(html, pattern, replacement, label) {
    if (!pattern.test(html)) {
        throw new Error(`Could not render static blog index: missing ${label}.`);
    }
    return html.replace(pattern, replacement);
}

function renderBlogHeadMetadata(siteData, page, title, description) {
    const canonicalUrl = SITE_URL + page.path;
    const featured = getFeaturedPost(siteData);
    const socialImage = featured ? getPostSocialImage(featured) : getSocialImage(getPortfolioProfile().socialImage);
    const structuredData = {
        '@context': 'https://schema.org',
        '@type': 'Blog',
        name: "Hwan Heo's Blog",
        url: canonicalUrl,
        description,
        author: getPortfolioAuthor(),
        image: socialImage.url,
        inLanguage: getLanguageMeta(page.language).htmlLang
    };

    return [
        `        <link rel="canonical" href="${canonicalUrl}" />`,
        renderAlternateLinks(getLanguageAlternates(page.paths)),
        '        <link rel="alternate" type="application/rss+xml" title="Hwan Heo\'s Blog" href="/blogs/feed.xml" />',
        '        <meta property="og:type" content="website" />',
        `        <meta property="og:title" content="${escapeHtml(title)}" />`,
        `        <meta property="og:description" content="${escapeHtml(description)}" />`,
        `        <meta property="og:url" content="${canonicalUrl}" />`,
        renderSocialImageMetadata(socialImage, featured ? `${featured.title_eng} cover image` : 'Hwan Heo portfolio cover'),
        '        <meta name="twitter:card" content="summary_large_image" />',
        `        <meta name="twitter:title" content="${escapeHtml(title)}" />`,
        `        <meta name="twitter:description" content="${escapeHtml(description)}" />`,
        `        <script type="application/ld+json">${serializeStructuredData(structuredData)}</script>`
    ].join('\n');
}

function renderArchiveEntries(posts, lang, siteData) {
    let archiveStarted = false;

    return posts.map((post) => {
        const fromArchive = isFromArchive(post, siteData);
        const fromArchiveHeading = fromArchive && !archiveStarted
            ? `
                        <div class="blog-home-era-break">
                            <h3>
                                <span class="blog-home-era-index" aria-hidden="true">03</span>
                                <span>From the Archive</span>
                            </h3>
                            <span class="blog-home-era-rule" aria-hidden="true"></span>
                        </div>`
            : '';

        if (fromArchive) {
            archiveStarted = true;
        }

        return `${fromArchiveHeading}${renderPostPreview(post, lang, siteData, {
            mediaSide: fromArchive ? 'left' : 'right'
        })}`;
    }).join('');
}

function renderStaticBlogIndex(sourceHtml, siteData, page) {
    const lang = page.language;
    const ko = lang === 'kor';
    const title = ko ? '3D 생성 AI와 CUDA 엔지니어링 기술 블로그 | 허환 (Hwan Heo)' : BLOG_TITLE;
    const description = ko
        ? '3D 생성 모델의 데이터 전처리와 학습, 메시 처리, NeRF와 Gaussian Splatting, CUDA 커널 구현과 추론 최적화에 관한 허환의 연구 노트.'
        : BLOG_DESCRIPTION;
    const featuredPost = getFeaturedPost(siteData);
    const allPosts = siteData.posts;
    const regularPosts = allPosts.filter((post) => post.id !== featuredPost?.id);
    const seriesCount = new Set(siteData.posts.flatMap(getPostSeriesIds)).size;
    const postsHtml = renderArchiveEntries(regularPosts, lang, siteData)
        || '<p class="blog-home-empty">No posts yet.</p>';
    const seriesHtml = renderSeriesGroups(siteData, lang)
        || '<p class="blog-home-empty">No series yet.</p>';

    let html = replaceOrFail(sourceHtml, /<!-- language-link -->/, renderListingLanguageLink(page), 'language switch');
    html = html.replace('<html lang="en">', `<html lang="${getLanguageMeta(lang).htmlLang}">`)
        .replace('class="blog-publication-brand" href="/blogs/"', `class="blog-publication-brand" href="${page.path}"`);
    if (ko) {
        html = html.replace('placeholder="Search..."', 'placeholder="검색…"')
            .replace('>Search posts</label>', '>블로그 글 검색</label>')
            .replace('aria-label="Search"', 'aria-label="검색"')
            .replace('aria-label="Blog categories"', 'aria-label="글 분류"')
            .replace('aria-label="Back to top"', 'aria-label="맨 위로"');
    }
    html = html.replace(
        /<meta name="description" content="[^"]*" \/>/,
        `<meta name="description" content="${escapeHtml(description)}" />`
    );
    html = html.replace(
        /<title>[^<]*<\/title>/,
        `<title>${escapeHtml(title)}</title>`
    );
    html = html.replace(
        '</head>',
        `${renderBlogHeadMetadata(siteData, page, title, description)}\n    </head>`
    );
    html = replaceOrFail(
        html,
        /<section id="blog-home-feature" class="blog-home-feature" aria-live="polite"><\/section>/,
        `<section id="blog-home-feature" class="blog-home-feature" aria-live="polite">${renderFeaturedPost(siteData, lang)}</section>`,
        'featured section'
    );
    html = replaceOrFail(
        html,
        /<span class="blog-home-tab-count" id="posts-count"><\/span>/,
        `<span class="blog-home-tab-count" id="posts-count">${allPosts.length}</span>`,
        'posts count'
    );
    html = replaceOrFail(
        html,
        /<span class="blog-home-tab-count" id="series-count"><\/span>/,
        `<span class="blog-home-tab-count" id="series-count">${seriesCount}</span>`,
        'series count'
    );
    html = replaceOrFail(
        html,
        /(<div class="blog-home-tab-panel is-active" id="posts-tab" role="tabpanel" aria-labelledby="posts-tab-control" tabindex="0">)\s*(<\/div>)/,
        `$1\n${postsHtml}\n                    $2`,
        'posts tab'
    );
    html = replaceOrFail(
        html,
        /(<div class="blog-home-tab-panel" id="series-tab" role="tabpanel" aria-labelledby="series-tab-control" tabindex="0" hidden>)\s*(<\/div>)/,
        `$1\n${seriesHtml}\n                    $2`,
        'series tab'
    );

    return html;
}

module.exports = {
    BLOG_DESCRIPTION,
    BLOG_TITLE,
    renderStaticBlogIndex
};
