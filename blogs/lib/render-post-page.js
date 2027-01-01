const { getBlogHomeRoute, getSeriesRoute, getTagRoute } = require('./site-routes');
const { render: renderSiteIcon } = require('../../assets/js/site-icons');
const { getPortfolioAuthor } = require('./portfolio-profile');
const { getPostSocialImage, renderSocialImageMetadata } = require('./social-images');
const {
    escapeHtml,
    formatDate,
    getPostAlternates,
    getPostCanonicalUrl,
    getPostLanguageRoute,
    getPostTitle,
    getSeriesTitle,
    renderAlternateLinks,
    renderChronologicalPostNavigation,
    renderSeriesNavigation,
    renderTags,
    serializeStructuredData
} = require('./seo-utils');

function serializeForScript(value) {
    return JSON.stringify(value, null, 2).replace(/</g, '\\u003c');
}

function renderPostDisplayTitle(title) {
    const source = String(title || '');
    const technicalTermPattern = /\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b/g;
    let cursor = 0;
    let html = '';

    source.replace(technicalTermPattern, (term, offset) => {
        html += escapeHtml(source.slice(cursor, offset));
        html += `<span class="post-title-term">${escapeHtml(term)}</span>`;
        cursor = offset + term.length;
        return term;
    });

    return html + escapeHtml(source.slice(cursor));
}

function renderImportMap(runtimeFeatures) {
    const entries = [];

    if (runtimeFeatures.three) {
        entries.push('                "three": "/vendor/three/build/three.module.js"');
        entries.push('                "three/addons/": "/vendor/three/examples/jsm/"');
    }

    if (runtimeFeatures.gaussianSplats) {
        entries.push('                "GaussianSplats3D": "https://unpkg.com/@mkkellogg/gaussian-splats-3d@0.4.0/build/gaussian-splats-3d.module.js"');
    }

    if (entries.length === 0) {
        return '';
    }

    return `    <script type="importmap">
        {
            "imports": {
${entries.join(',\n')}
            }
        }
    </script>`;
}

function renderConditionalHeadAssets(runtimeFeatures) {
    const assets = [];
    const importMap = renderImportMap(runtimeFeatures);

    if (importMap) {
        assets.push(importMap);
    }

    if (runtimeFeatures.prism) {
        assets.push('    <link href="/vendor/prismjs/themes/prism.min.css" rel="stylesheet" />');
        assets.push('    <link href="/blogs/css/code-copy.css" rel="stylesheet" />');
    }

    if (runtimeFeatures.modelViewer) {
        assets.push('    <script type="module" src="https://unpkg.com/@google/model-viewer@4.4.0/dist/model-viewer.min.js"></script>');
    }

    if (runtimeFeatures.katex) {
        assets.push('    <link rel="stylesheet" href="/vendor/katex/katex.min.css">');
        assets.push('    <script defer src="/vendor/katex/katex.min.js"></script>');
        assets.push('    <script defer src="/vendor/katex/contrib/auto-render.min.js"></script>');
    }

    if (runtimeFeatures.motionFigure) {
        assets.push('    <link href="/blogs/css/motion-figure.css" rel="stylesheet">');
        assets.push('    <script defer src="/blogs/js/motion-figure.js"></script>');
    }

    return assets.join('\n');
}

function renderConditionalBodyScripts(runtimeFeatures) {
    const scripts = [];

    if (runtimeFeatures.prism) {
        scripts.push('    <script src="/vendor/prismjs/components/prism-core.min.js"></script>');
        scripts.push('    <script src="/vendor/prismjs/plugins/autoloader/prism-autoloader.min.js" data-autoloader-path="/vendor/prismjs/components/"></script>');
        scripts.push('    <script src="/blogs/js/code-copy.js"></script>');
    }

    if (runtimeFeatures.modelViewerTextureToggle) {
        scripts.push('    <script src="/blogs/js/model-viewer-texture-toggle.js"></script>');
    }

    if (runtimeFeatures.tween) {
        scripts.push('    <script src="/vendor/tween/tween.umd.js"></script>');
    }

    return scripts.join('\n');
}

function renderPostPage({ post, lang, contentHtml, metaDescription, readingTime, runtimeFeatures = {}, siteData }) {
    const activeRuntimeFeatures = {
        katex: Boolean(runtimeFeatures.katex),
        prism: Boolean(runtimeFeatures.prism),
        modelViewer: Boolean(runtimeFeatures.modelViewer),
        modelViewerTextureToggle: Boolean(runtimeFeatures.modelViewerTextureToggle),
        three: Boolean(runtimeFeatures.three),
        tween: Boolean(runtimeFeatures.tween),
        simpleModelViewer: Boolean(runtimeFeatures.simpleModelViewer),
        motionFigure: contentHtml.includes('data-motion-figure='),
        gaussianSplats: Boolean(runtimeFeatures.gaussianSplats)
    };
    const title = getPostTitle(post, lang);
    const seoTitle = post[`seoTitle_${lang}`] || post.seoTitle || title;
    const defaultEnglishSeoTitle = post.seoTitle_eng || post.seoTitle || post.title_eng;
    const metadataTitle = lang !== 'eng' && seoTitle === defaultEnglishSeoTitle
        ? `${seoTitle} (Korean)`
        : seoTitle;
    const pageTitle = `${metadataTitle} | Hwan Heo`;
    const date = formatDate(post.date, lang);
    const isoDate = `${post.date}T00:00:00.000Z`;
    const updatedIsoDate = `${post.updated || post.date}T00:00:00.000Z`;
    const slug = lang === 'eng' ? post.slug : `${post.slug}-kor`;
    const canonicalUrl = getPostCanonicalUrl(post, lang);
    const socialImage = getPostSocialImage(post);
    const ogImage = socialImage.url;
    const alternateLang = lang === 'eng' ? 'kor' : 'eng';
    const hasAlternateLang = post.languages.includes(alternateLang);
    const alternateHref = hasAlternateLang
        ? getPostLanguageRoute(post, alternateLang)
        : null;
    const searchLabel = lang === 'kor' ? '블로그 글 검색' : 'Search blog posts';
    const searchPlaceholder = lang === 'kor' ? '검색…' : 'Search…';
    const searchButtonLabel = lang === 'kor' ? '검색' : 'Search';
    const alternateLinksHtml = renderAlternateLinks(getPostAlternates(post));
    const homeHref = getBlogHomeRoute(lang);
    const robotsMetaHtml = post.status === 'unlisted'
        ? '    <meta name="robots" content="noindex, nofollow" />\n'
        : '';
    const staticPostNavigation = renderChronologicalPostNavigation(siteData, post, lang);
    const seriesHtml = renderSeriesNavigation(siteData, post, lang);

    const keywords = [
        post.category || 'blog',
        post.series || 'article',
        ...(post.tags || []),
        '3D graphics',
        'computer vision',
        'machine learning'
    ].join(', ');
    const seriesTitle = post.series ? getSeriesTitle(siteData, post.series, lang) : 'Technical Writing';
    const hasPublicSeries = post.series && siteData.posts.some((entry) => entry.series === post.series);
    const seriesHref = hasPublicSeries ? getSeriesRoute(post.series, lang) : homeHref;
    const alternateListings = hasAlternateLang ? undefined : Object.fromEntries([
        [homeHref, getBlogHomeRoute(alternateLang)],
        ...(hasPublicSeries ? [[seriesHref, getSeriesRoute(post.series, alternateLang)]] : []),
        ...(post.tags || []).map(tag => [getTagRoute(tag, lang), getTagRoute(tag, alternateLang)])
    ]);
    const heroSummary = post[`subtitle_${lang}`] || post.subtitle_eng || metaDescription;
    const displayTitleHtml = renderPostDisplayTitle(title);
    const authorCopy = lang === 'kor'
        ? {
            description: '대규모 3D 생성 모델부터 CUDA 추론 최적화와 그래픽스 파이프라인까지, 실제 제품으로 이어지는 3D AI 시스템을 만듭니다.'
        }
        : {
            description: 'Lead 3D AI Research Engineer building production systems across large-scale 3D generation, CUDA inference, and graphics pipelines.'
        };
    const detailLabels = {
        author: 'Author',
        published: 'Published',
        reading: 'Reading',
        topics: 'Topics'
    };
    const detailAriaLabels = lang === 'kor'
        ? { details: '글 정보', topics: '주제' }
        : { details: 'Article details', topics: 'Topics' };

    const topics = post.tags?.length
        ? `<div class="post-intro-topics" aria-label="${detailAriaLabels.topics}">
            <span class="post-intro-topics-label">${detailLabels.topics}</span>
            <span class="post-intro-topics-separator" aria-hidden="true">/</span>
            <div class="post-tags">${renderTags(post, siteData, lang)}</div>
        </div>`
        : '';
    const slidesTitle = lang === 'kor' ? 'HTManimL 인터랙티브 슬라이드 열기 (새 탭)' : 'Open interactive slides in HTManimL (new tab)';
    const resources = post.htmanimlSlides
        ? `<div class="post-intro-resources">
            ${topics}
            <a class="post-slide-link" href="https://hwanhuh.github.io/HTManimL/${escapeHtml(post.htmanimlSlides)}.html?lang=${lang === 'kor' ? 'ko' : 'en'}"
                target="_blank" rel="noopener" title="${slidesTitle}">
                <span lang="en">Interactive slides</span>${renderSiteIcon('arrow-up-right')}
            </a>
        </div>`
        : topics;

    const structuredData = {
        '@context': 'https://schema.org',
        '@type': 'BlogPosting',
        headline: title,
        description: metaDescription,
        url: canonicalUrl,
        mainEntityOfPage: canonicalUrl,
        image: [ogImage],
        author: getPortfolioAuthor(),
        publisher: getPortfolioAuthor(),
        datePublished: post.date,
        dateModified: post.updated || post.date,
        inLanguage: lang === 'eng' ? 'en' : 'ko'
    };

    return `<!DOCTYPE html>
<html lang="${lang === 'eng' ? 'en' : 'ko'}">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no" />
    <meta name="description" content="${escapeHtml(metaDescription)}" />
    <meta name="keywords" content="${escapeHtml(keywords)}" />
    <meta name="author" content="Hwan Heo" />
${robotsMetaHtml}    <link rel="canonical" href="${canonicalUrl}" />
${alternateLinksHtml}
    <meta property="og:type" content="article" />
    <meta property="og:url" content="${canonicalUrl}" />
    <meta property="og:title" content="${escapeHtml(metadataTitle)}" />
    <meta property="og:description" content="${escapeHtml(metaDescription)}" />
${renderSocialImageMetadata(socialImage, `${title} cover image`)}
    <meta property="og:site_name" content="HwanHeo's Blog" />
    <meta property="article:published_time" content="${isoDate}" />
    <meta property="article:modified_time" content="${updatedIsoDate}" />
    <meta property="article:author" content="Hwan Heo" />
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:url" content="${canonicalUrl}" />
    <meta name="twitter:title" content="${escapeHtml(metadataTitle)}" />
    <meta name="twitter:description" content="${escapeHtml(metaDescription)}" />
    <script type="application/ld+json">${serializeStructuredData(structuredData)}</script>

    <title>${escapeHtml(pageTitle)}</title>
    <link rel="icon" type="image/x-icon" href="/assets/favicon.ico" />
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Manrope:wght@500;600;700;800&family=Noto+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet" />
    <link href="/blogs/css/blog.css" rel="stylesheet" />
    <link href="/blogs/css/typography.css" rel="stylesheet" />
    <link href="/blogs/css/post.css" rel="stylesheet" />
    <link href="/assets/css/site-icons.css" rel="stylesheet" />
    <script src="/assets/js/site-icons.js"></script>
${renderConditionalHeadAssets(activeRuntimeFeatures)}

    <script async src="https://www.googletagmanager.com/gtag/js?id=G-RF7ETSKPK9"></script>
    <script>
        window.dataLayer = window.dataLayer || [];
        function gtag(){dataLayer.push(arguments);}
        gtag('js', new Date());
        gtag('config', 'G-RF7ETSKPK9');
    </script>
        <script src="/js/site-theme.js"></script>
    <link href="/assets/css/site-theme.css" rel="stylesheet">
    <link href="/blogs/css/site-reading.css" rel="stylesheet">
</head>
<body class="blog-post-page site-reading">

    <main class="main blog-post-main">
        <nav class="post-site-nav" id="mainNav" aria-label="Post utilities">
            <div class="blog-shell">
                <div class="post-reading-row">
                    <div class="post-reading-column post-utility-column">
                        <div class="blog-utility-start">
                            <a class="post-nav-home" href="${homeHref}" data-listing-home aria-label="${lang === 'kor' ? '블로그 홈으로' : 'Back to Blog Home'}">
                                ${renderSiteIcon('arrow-left')}
                                <span class="post-nav-home-label">Blog<span class="post-nav-home-suffix"> Home</span></span>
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
                        <ul class="post-nav-actions">
                            <li class="post-nav-action post-nav-contents-item" hidden></li>
                            <li class="post-nav-action post-nav-search-item">
                                <form id="post-nav-search-form" class="post-nav-search" role="search" data-collapsible-search>
                                    <label class="visually-hidden" for="post-nav-search-input">${searchLabel}</label>
                                    <input id="post-nav-search-input" type="search" placeholder="${searchPlaceholder}" enterkeyhint="search" />
                                    <button type="submit" aria-label="${searchButtonLabel}" aria-controls="post-nav-search-input" aria-expanded="false">
                                        ${renderSiteIcon('search')}
                                    </button>
                                </form>
                            </li>
                            <li class="post-nav-action"><button class="blog-theme-toggle post-nav-theme-toggle" type="button" data-theme-toggle aria-label="Toggle color theme" aria-pressed="false">${renderSiteIcon('moon-stars', { className: 'theme-toggle-icon' })}</button></li>
                            ${alternateHref ? `<li class="post-nav-action"><a href="${alternateHref}" class="post-nav-language-link" data-language-target="${alternateLang}" aria-label="${alternateLang === 'eng' ? 'Switch to English' : '한국어로 전환'}" title="${alternateLang === 'eng' ? 'Switch to English' : '한국어로 전환'}">${alternateLang === 'eng' ? 'A' : '가'}</a></li>` : ''}
                        </ul>
                    </div>
                </div>
            </div>
        </nav>

        <header class="masthead post-masthead">
            <div class="blog-shell post-hero-shell">
                <div class="post-reading-row">
                    <div class="post-reading-column post-hero-column">
                        <div class="post-heading">
                            <div class="post-hero-series">
                                <span class="post-hero-series-label">Series</span>
                                <span class="post-hero-series-separator" aria-hidden="true">/</span>
                                <a href="${escapeHtml(seriesHref)}">
                                    <span class="post-hero-series-name">${escapeHtml(seriesTitle)}</span>
                                    <span class="post-hero-series-arrow" aria-hidden="true">→</span>
                                </a>
                            </div>
                            <h1>${displayTitleHtml}</h1>
                        </div>
                    </div>
                </div>
            </div>
        </header>

        <article class="post-article">
            <div class="blog-shell">
                <div class="post-reading-row">
                    <div class="post-reading-column post-hero-column post-intro-column">
                        <div class="post-intro-layout">
                            <div class="post-intro-copy">
                                <p class="post-intro-deck">${escapeHtml(heroSummary)}</p>
                                ${resources}
                            </div>
                            <aside class="post-article-info" aria-label="${detailAriaLabels.details}">
                                <ul>
                                    <li data-post-detail="author">
                                        <strong>${detailLabels.author}</strong>
                                        <span>Hwan Heo</span>
                                    </li>
                                    <li data-post-detail="published">
                                        <strong>${detailLabels.published}</strong>
                                        <time datetime="${escapeHtml(post.date)}">${date}</time>
                                    </li>
                                    <li data-post-detail="reading">
                                        <strong>${detailLabels.reading}</strong>
                                        <span class="post-detail-reading">${lang === 'kor' ? '약 ' + readingTime.minutes + '분' : readingTime.text}</span>
                                    </li>
                                </ul>
                            </aside>
                        </div>
                    </div>
                    <div class="post-reading-column main-content">
                        ${contentHtml}
                    </div>
                    <div class="post-reading-column post-end-matter">
                        <section class="post-author-note" aria-labelledby="post-author-name">
                            <img class="post-author-portrait" src="/assets/profile4-author.png" alt="Hwan Heo" loading="lazy">
                            <div class="post-author-copy">
                                <span class="post-author-kicker">Written by</span>
                                <h2 id="post-author-name">Hwan Heo</h2>
                                <p>${authorCopy.description}</p>
                                <div class="post-author-links" aria-label="Author links">
                                    <a href="mailto:hwan.heo.ai@gmail.com">Email</a>
                                    <a href="https://www.linkedin.com/in/hwan-heo-0905korea/" target="_blank" rel="noopener noreferrer">LinkedIn</a>
                                </div>
                            </div>
                        </section>
                        ${seriesHtml}
                        <div id="post-navigation" class="post-navigation-space">${staticPostNavigation}</div>
                    </div>
                </div>
            </div>
        </article>

        <button id="scroll-top" class="scroll-top button_top post-scroll-top" type="button" aria-label="Back to top">
            ${renderSiteIcon('arrow-up')}
        </button>

        <footer class="blog-post-footer">
            <div class="blog-shell">
                <div class="post-reading-row">
                    <div class="post-reading-column">
                        <div class="blog-footer-note">Copyright © Hwan Heo</div>
                        <nav class="blog-publication-links" aria-label="Publication links">
                            <a href="${homeHref}" data-listing-home>${lang === 'kor' ? '블로그 홈' : 'Blog Home'}</a>
                            <a href="/">Portfolio ↗</a>
                        </nav>
                    </div>
                </div>
            </div>
        </footer>
    </main>

    <script type="application/json" id="blog-post-config">${serializeForScript({
            postId: post.id,
            lang,
            alternateLang,
            alternateHref,
            alternateListings,
            runtimeFeatures: activeRuntimeFeatures
        })}</script>
${renderConditionalBodyScripts(activeRuntimeFeatures)}
    <script src="/blogs/js/theme-toggle.js"></script>
    <script src="/blogs/js/blog-shell.js"></script>
    <script src="/blogs/js/post-page.js"></script>
</body>
</html>`;
}

module.exports = {
    renderPostPage
};
