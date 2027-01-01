const fs = require('fs');
const path = require('path');
const { marked } = require('marked');
const { parseMarkdownWithMath } = require('./js/markdown-with-math');

const { copyRecursiveSync, ensureDirSync } = require('./lib/fs-utils');
const { copyBrowserAssets } = require('./lib/browser-assets');
const { warnLargeMedia } = require('./lib/media-budget');
const { optimizePortfolioAssets } = require('./lib/portfolio-assets');
const { generateBlogCoverPreviews } = require('./lib/blog-cover-assets');
const { normalizeContentImageAccessibility } = require('./lib/content-image-accessibility');
const { createContentImageSurfaceNormalizer } = require('./lib/content-image-surfaces');
const { loadRawSiteData, loadSiteData } = require('./lib/site-data');
const { SITE_URL } = require('./lib/site-config');
const { stampDeploymentVersion } = require('./lib/deployment-version');
const { versionStaticAssetReferences } = require('./lib/static-asset-versioning');
const { renderMotionFigures } = require('./lib/motion-figures');
const { renderPostPage } = require('./lib/render-post-page');
const { renderStaticBlogIndex } = require('./lib/render-blog-index');
const { renderArchivePage } = require('./lib/render-archive-page');
const { generateSearchIndex } = require('./lib/search-index');
const {
    buildPortfolioStructuredData,
    getPortfolioAuthor,
    getPortfolioProfile,
    loadPortfolioContent,
    renderPortfolioHeadMetadata
} = require('./lib/portfolio-profile');
const {
    generateSocialImages,
    getPostSocialImage,
    getProjectSocialImage,
    getSocialImage
} = require('./lib/social-images');
const { listSeriesRedirectEntries, loadLegacyRedirects, renderSeriesRedirectPage, validateLegacyRedirects } = require('./lib/legacy-redirects');
const {
    inferPostRuntimeFeatures,
    parsePostMarkdownSource
} = require('./lib/post-runtime-dependencies');
const { parseProjectMarkdown } = require('./lib/project-markdown');
const { renderProjectPage } = require('./lib/render-project-page');
const {
    buildSitemapEntries,
    getPostRoute,
    listProjectEntries,
    listBlogPages
} = require('./lib/site-routes');
const { escapeXml, getLanguageAlternates, getPostAlternates, truncateText } = require('./lib/seo-utils');
const { analyzeChangedFiles, getChangedFiles, serializeChangedFiles } = require('../scripts/lib/change-impact');
const { renderBlock: renderPortfolioBlock } = require('../js/portfolio-blocks');
const { render: renderPortfolioBlogPreview } = require('../js/portfolio-blog-preview');
const { render: renderSiteIcon } = require('../assets/js/site-icons');
const {
    renderProject: renderPortfolioProject,
    renderPublication,
    talkCount,
    renderTalk
} = require('../js/portfolio-content');

const siteData = loadSiteData();
const portfolioContent = loadPortfolioContent();
const portfolioProfile = getPortfolioProfile(portfolioContent);
const legacyRedirects = loadLegacyRedirects();
const distDir = path.join(__dirname, 'dist');
const repoRoot = path.join(__dirname, '..');
const normalizeContentImageSurfaces = createContentImageSurfaceNormalizer({ repoRoot });

function parseArguments(argv) {
    const options = {
        changedFiles: [],
        incremental: false
    };

    argv.forEach((argument) => {
        if (argument === '--incremental') {
            options.incremental = true;
            return;
        }

        if (argument.startsWith('--changed=')) {
            options.changedFiles.push(...argument.slice('--changed='.length).split(',').filter(Boolean));
        }
    });

    return options;
}

function resetDistDir() {
    if (fs.existsSync(distDir)) {
        fs.rmSync(distDir, { recursive: true, force: true });
    }
    ensureDirSync(distDir);
}

function isPrivateHeroGlb(filePath) {
    const normalizedPath = filePath.replace(/\\/g, '/').replace(/^\.\/+/, '');
    return /^assets\/hero\/[^/]+\.glb$/i.test(normalizedPath);
}

function copyStaticAssets() {
    const blogDirs = ['css', 'js', '3DViewer', 'search'];
    blogDirs.forEach((dir) => {
        const srcPath = path.join(__dirname, dir);
        const destPath = path.join(distDir, 'blogs', dir);
        if (fs.existsSync(srcPath)) {
            copyRecursiveSync(srcPath, destPath);
        }
    });

    const editorPath = path.join(__dirname, 'editor');
    const privateEditorDirs = new Set(['drafts', 'draft-assets']);
    if (fs.existsSync(editorPath)) {
        copyRecursiveSync(editorPath, path.join(distDir, 'blogs', 'editor'), {
            shouldCopy: (sourcePath) => {
                const relativePath = path.relative(editorPath, sourcePath);
                const topLevelName = relativePath.split(path.sep)[0];
                return !privateEditorDirs.has(topLevelName);
            }
        });
    }

    const blogFiles = ['index.html', 'redirect-old-site.html', 'redirect-legacy-posts.html'];
    blogFiles.forEach((fileName) => {
        const srcPath = path.join(__dirname, fileName);
        const destPath = path.join(distDir, 'blogs', fileName);
        if (fs.existsSync(srcPath)) {
            copyRecursiveSync(srcPath, destPath);
        }
    });

    const postsPath = path.join(__dirname, 'posts');
    if (fs.existsSync(postsPath)) {
        const routableIds = new Set(siteData.routablePosts.map((post) => post.id));
        copyRecursiveSync(postsPath, path.join(distDir, 'blogs', 'posts'), {
            shouldCopy: (sourcePath) => {
                const relativePath = path.relative(postsPath, sourcePath);
                return !relativePath || routableIds.has(relativePath.split(path.sep)[0]);
            }
        });
    }

    // The public masthead uses this still even while its source article is a draft.
    const mastheadStill = 'posts/260803_hierarchical_decoding_threejs/assets/hero-frame-3-30.webp';
    copyRecursiveSync(path.join(__dirname, mastheadStill), path.join(distDir, 'blogs', mastheadStill));

    const sharedDirs = ['assets', 'css', 'js', 'content'];
    sharedDirs.forEach((dir) => {
        const srcPath = path.join(__dirname, '..', dir);
        const destPath = path.join(distDir, dir);
        if (fs.existsSync(srcPath)) {
            copyRecursiveSync(srcPath, destPath, {
                shouldCopy: (sourcePath) => {
                    const relativePath = path.relative(repoRoot, sourcePath).replace(/\\/g, '/');
                    return !isPrivateHeroGlb(relativePath);
                }
            });
        }
    });

    copyProjectAssets();
    copyRuntimeDependencies();
    copyBrowserAssets(distDir);
}

function writeBrowserSiteData() {
    const data = loadRawSiteData();
    const builtPostIds = new Set(siteData.posts.map((post) => post.id));
    data.posts = data.posts.filter((post) => builtPostIds.has(post.id) && (post.status || 'published') === 'published');
    const publishedIds = new Set(data.posts.map((post) => post.id));
    data.featuredPortfolioPosts = (data.featuredPortfolioPosts || []).filter(({ id }) => publishedIds.has(id));
    const dataDir = path.join(distDir, 'blogs', 'data');
    ensureDirSync(dataDir);
    fs.writeFileSync(path.join(dataDir, 'site-data.json'), `${JSON.stringify(data, null, 2)}\n`);
}

function copyPostSource(postId) {
    const srcPath = path.join(__dirname, 'posts', postId);
    const destPath = path.join(distDir, 'blogs', 'posts', postId);

    fs.rmSync(destPath, { recursive: true, force: true });

    if (!fs.existsSync(srcPath)) {
        return;
    }

    copyRecursiveSync(srcPath, destPath);
    console.log(`Copied post source: blogs/posts/${postId}`);
}

function getIncrementalStaticDestination(filePath) {
    const normalizedPath = filePath.replace(/\\/g, '/').replace(/^\.\/+/, '');
    if (normalizedPath.startsWith('blogs/')) {
        return path.join(distDir, normalizedPath);
    }

    return path.join(distDir, normalizedPath);
}

function copyIncrementalStaticFiles(filePaths) {
    filePaths.forEach((filePath) => {
        const normalizedSourcePath = filePath.replace(/\\/g, '/').replace(/^\.\/+/, '');
        if (isPrivateHeroGlb(normalizedSourcePath)) {
            fs.rmSync(getIncrementalStaticDestination(filePath), { force: true });
            console.log(`Skipped private preprocessing source: ${normalizedSourcePath}`);
            return;
        }
        const srcPath = path.join(repoRoot, filePath);
        const destPath = getIncrementalStaticDestination(filePath);

        if (!fs.existsSync(srcPath)) {
            fs.rmSync(destPath, { recursive: true, force: true });
            console.log(`Removed static file: ${filePath}`);
            return;
        }

        copyRecursiveSync(srcPath, destPath);
        console.log(`Copied static file: ${filePath}`);
    });
}

function generatePortfolioIndex() {
    const indexPath = path.join(__dirname, '..', 'index.html');
    let html = fs.readFileSync(indexPath, 'utf8');

    ['<!-- portfolio-metadata -->', '<!-- portfolio-blog-posts-static -->'].forEach((marker) => {
        if (!html.includes(marker)) throw new Error(`Portfolio template is missing ${marker}.`);
    });

    (portfolioContent.blocks || []).forEach((block) => {
        const pattern = new RegExp(
            `(<([a-z][\\w:-]*)\\b[^>]*data-portfolio-block=["']${escapeRegExp(block.id)}["'][^>]*>)[\\t\\r\\n ]*(</\\2>)`,
            'i'
        );
        let rendered = false;

        html = html.replace(pattern, (match, openingTag, tagName, closingTag) => {
            rendered = true;
            return `${openingTag}${renderPortfolioBlock(block)}${closingTag}`;
        });

        if (!rendered) {
            throw new Error(`Could not render portfolio block "${block.id}": missing empty data-portfolio-block container.`);
        }
    });

    html = html
        .replace(/<span data-talk-count>[^<]*<\/span>/g, `<span data-talk-count>${talkCount(siteData.talks || [])}</span>`)
        .replace('<!-- portfolio-metadata -->', () => renderPortfolioHeadMetadata(portfolioProfile))
        .replace('<!-- portfolio-blog-posts-static -->', () => renderPortfolioBlogPreview(siteData))
        .replace(
            '<!-- portfolio-projects-static -->',
            (siteData.portfolioProjects || []).map(renderPortfolioProject).join('')
        )
        .replace(
            '<!-- portfolio-publications-static -->',
            (siteData.publications || []).map(renderPublication).join('')
        )
        .replace(
            '<!-- portfolio-talks-static -->',
            (siteData.talks || []).map(renderTalk).join('')
        )
        .replace(
            '</head>',
            `  <script type="application/ld+json">${serializeStructuredData(buildPortfolioStructuredData(siteData, portfolioProfile))}</script>\n</head>`
        );

    fs.writeFileSync(path.join(distDir, 'index.html'), optimizePortfolioAssets(html, {repoRoot, distDir}));
}

function generateCvPage() {
    const profile = {
        ...portfolioProfile,
        title: `${portfolioProfile.name} | Curriculum Vitae`,
        description: 'Hwan Heo’s CV, including work on VARCO 3D at NC AI, 3D foundation models, GPU systems and geometry processing, selected publications and talks.',
        canonical: `${SITE_URL}/cv/`
    };
    const data = {
        '@context': 'https://schema.org',
        '@type': 'ProfilePage',
        url: profile.canonical,
        name: profile.title,
        description: profile.description,
        inLanguage: 'en',
        isPartOf: { '@id': profile.websiteId },
        mainEntity: {
            ...getPortfolioAuthor(portfolioProfile),
            alternateName: profile.alternateName,
            jobTitle: profile.jobTitle,
            worksFor: { '@type': 'Organization', name: profile.organizationName }
        }
    };
    const template = fs.readFileSync(path.join(repoRoot, 'cv', 'index.html'), 'utf8');
    const html = template.replace('<!-- cv-metadata -->', () => [
        renderPortfolioHeadMetadata(profile),
        `<script type="application/ld+json">${serializeStructuredData(data)}</script>`
    ].join('\n'));
    ensureDirSync(path.join(distDir, 'cv'));
    fs.writeFileSync(path.join(distDir, 'cv', 'index.html'), html);
}

function copyRuntimeDependencies() {
    const threeRoot = path.join(__dirname, 'node_modules', 'three');
    const runtimePaths = [
        ['build/three.module.js', 'vendor/three/build/three.module.js']
    ];
    const threeExampleRuntimePaths = [
        ['examples/jsm/controls', 'vendor/three/examples/jsm/controls'],
        ['examples/jsm/loaders', 'vendor/three/examples/jsm/loaders'],
        ['examples/jsm/curves/NURBSCurve.js', 'vendor/three/examples/jsm/curves/NURBSCurve.js'],
        ['examples/jsm/curves/NURBSUtils.js', 'vendor/three/examples/jsm/curves/NURBSUtils.js'],
        ['examples/jsm/libs/fflate.module.js', 'vendor/three/examples/jsm/libs/fflate.module.js'],
        ['examples/jsm/libs/draco/gltf', 'vendor/three/examples/jsm/libs/draco/gltf'],
        ['examples/jsm/utils/BufferGeometryUtils.js', 'vendor/three/examples/jsm/utils/BufferGeometryUtils.js']
    ];

    runtimePaths.forEach(([source, destination]) => {
        const sourcePath = path.join(threeRoot, source);
        if (!fs.existsSync(sourcePath)) {
            throw new Error(`Missing runtime dependency: ${sourcePath}. Run npm install first.`);
        }
        copyRecursiveSync(sourcePath, path.join(distDir, destination));
    });

    threeExampleRuntimePaths.forEach(([source, destination]) => {
        const sourcePath = path.join(threeRoot, source);
        if (!fs.existsSync(sourcePath)) {
            throw new Error(`Missing Three.js example runtime dependency: ${sourcePath}. Run npm install first.`);
        }
        copyRecursiveSync(sourcePath, path.join(distDir, destination));
    });

    const tweenPath = path.join(__dirname, 'node_modules', '@tweenjs', 'tween.js', 'dist', 'tween.umd.js');
    if (!fs.existsSync(tweenPath)) {
        throw new Error(`Missing runtime dependency: ${tweenPath}. Run npm install first.`);
    }
    copyRecursiveSync(tweenPath, path.join(distDir, 'vendor', 'tween', 'tween.umd.js'));
}

function copyProjectAssets() {
    const srcPath = path.join(__dirname, '..', 'projects');
    const destPath = path.join(distDir, 'projects');

    if (!fs.existsSync(srcPath)) {
        return;
    }

    copyProjectAssetRecursive(srcPath, destPath);
}

function copyProjectAssetRecursive(src, dest) {
    const stat = fs.statSync(src);
    const baseName = path.basename(src);

    if (stat.isDirectory()) {
        ensureDirSync(dest);
        fs.readdirSync(src).forEach((child) => {
            copyProjectAssetRecursive(path.join(src, child), path.join(dest, child));
        });
        return;
    }

    if (baseName === 'content.md' || baseName === 'project.json') {
        return;
    }

    ensureDirSync(path.dirname(dest));
    fs.copyFileSync(src, dest);
}

function calculateReadingTime(content) {
    const textContent = content
        .replace(/<[^>]*>/g, '')
        .replace(/```[\s\S]*?```/g, '')
        .replace(/`[^`]*`/g, '')
        .trim();

    const words = textContent.split(/\s+/).filter(Boolean).length;
    const minutes = Math.max(1, Math.ceil(words / 200));

    return {
        words,
        minutes,
        text: minutes === 1 ? '1 min read' : `${minutes} min read`
    };
}

function escapeRegExp(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function stripHtml(value) {
    return String(value || '')
        .replace(/<br\s*\/?>/gi, ' ')
        .replace(/<[^>]+>/g, '')
        .replace(/&amp;/g, '&')
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/\s+/g, ' ')
        .trim();
}

function escapeHtml(value) {
    return String(value || '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function normalizeTocLabel(label) {
    return label.replace(/\s+/g, ' ').trim();
}

function serializeStructuredData(value) {
    return JSON.stringify(value).replace(/</g, '\\u003c');
}

function generateTOC(htmlContent, lang = 'eng') {
    const headingRegex = /<h([23])([^>]*)>(.*?)<\/h\1>/gi;
    const headings = [];
    let headingCounter = 0;

    const modifiedContent = htmlContent.replace(headingRegex, (fullMatch, level, attrs, text) => {
        const idMatch = attrs.match(/id="([^"]+)"/);
        if (idMatch) {
            return fullMatch;
        }

        const id = `toc-heading-${headingCounter++}`;
        return `<h${level} id="${id}"${attrs}>${text}</h${level}>`;
    });

    modifiedContent.replace(/<h([23])[^>]*id="([^"]+)"[^>]*>(.*?)<\/h\1>/gi, (match, level, id, text) => {
        const plainText = stripHtml(text);
        if (plainText) {
            headings.push({
                level: Number(level),
                id,
                text: plainText,
                label: normalizeTocLabel(plainText)
            });
        }
        return match;
    });

    if (headings.length === 0) {
        return { tocHtml: '', contentHtml: modifiedContent };
    }

    const tocSections = [];
    let currentSection = null;

    headings.forEach((heading) => {
        if (heading.level === 2) {
            currentSection = { ...heading, children: [] };
            tocSections.push(currentSection);
        } else if (currentSection) {
            currentSection.children.push(heading);
        }
    });

    if (tocSections.length === 0) {
        return { tocHtml: '', contentHtml: modifiedContent };
    }

    const renderTocLink = (heading) => {
        const fullText = escapeHtml(heading.text);
        const label = escapeHtml(heading.label);
        return `<a class="toc-link" href="#${heading.id}" title="${fullText}" aria-label="${fullText}"><span class="toc-link-text">${label}</span></a>`;
    };

    const tocTitle = lang === 'kor' ? '목차' : 'On This Page';
    const tocItems = tocSections.map((section) => {
        const childHtml = section.children.length
            ? `<ol class="toc-sublist">${section.children.map((child) => `<li class="toc-item toc-item-level-3" data-level="3">${renderTocLink(child)}</li>`).join('')}</ol>`
            : '';
        return `<li class="toc-item toc-item-level-2" data-level="2">${renderTocLink(section)}${childHtml}</li>`;
    }).join('');

    const tocHtml = `<div class="toc-title">${tocTitle}</div><ol class="toc-list">${tocItems}</ol>`;

    return { tocHtml, contentHtml: modifiedContent };
}

function getLegacyPostTarget(postId, lang = 'eng', hash = '') {
    const targetPost = siteData.postById[postId];
    if (targetPost && lang === 'kor' && targetPost.languages.includes('kor')) {
        return `${getPostRoute(targetPost, 'kor')}${hash || ''}`;
    }
    return legacyRedirects[postId] ? `${legacyRedirects[postId]}${hash || ''}` : '';
}

function deriveDescriptionFromHtml(htmlContent) {
    const contentWithoutCode = String(htmlContent || '')
        .replace(/<pre\b[^>]*>[\s\S]*?<\/pre>/gi, ' ')
        .replace(/<code\b[^>]*>[\s\S]*?<\/code>/gi, ' ')
        .replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, ' ')
        .replace(/<style\b[^>]*>[\s\S]*?<\/style>/gi, ' ')
        .replace(/\$\$[\s\S]*?\$\$/g, ' ')
        .replace(/\$[^$]*\$/g, ' ');
    const paragraphMatches = contentWithoutCode.match(/<p\b[^>]*>[\s\S]*?<\/p>/gi) || [];

    for (const paragraph of paragraphMatches) {
        const text = stripHtml(paragraph);
        if (text.length >= 60 && !/^Posted on\b/i.test(text)) {
            return truncateText(text, 160);
        }
    }

    return '';
}

function normalizeContentHeadingHierarchy(htmlContent) {
    return String(htmlContent || '').replace(/<h1(\s[^>]*)?>([\s\S]*?)<\/h1>/gi, (fullMatch, attrs = '', text) => {
        return `<h2${attrs}>${text}</h2>`;
    });
}

function replaceLegacyPostLinks(htmlContent, lang = 'eng') {
    let updatedHtmlContent = htmlContent.replace(/\/blogs\/posts\/(?:\?id=|id\?=)([A-Za-z0-9_]+)\/?(#[A-Za-z0-9_.-]+)?/g, (fullMatch, postId, hash = '') => {
        return getLegacyPostTarget(postId, lang, hash) || fullMatch;
    });

    updatedHtmlContent = updatedHtmlContent.replace(/(href=["'])\.\/\?id=([A-Za-z0-9_]+)\/?(#[^"']*)?/g, (fullMatch, prefix, postId, hash = '') => {
        const target = getLegacyPostTarget(postId, lang, hash);
        return target ? `${prefix}${target}` : fullMatch;
    });

    updatedHtmlContent = updatedHtmlContent.replace(/(href=["'])\.\.\/([A-Za-z0-9_]+)\/?(#[^"']*)?/g, (fullMatch, prefix, postId, hash = '') => {
        const target = getLegacyPostTarget(postId, lang, hash);
        return target ? `${prefix}${target}` : fullMatch;
    });

    return updatedHtmlContent;
}

function generateBlogListings() {
    const template = fs.readFileSync(path.join(__dirname, 'index.html'), 'utf8');
    for (const page of listBlogPages(siteData)) {
        const html = page.archive
            ? renderArchivePage(page, siteData)
            : renderStaticBlogIndex(template, siteData, page);
        writeHtmlRoute(page.path, html);
        console.log(`Generated ${page.type}: ${page.path}`);
    }
}

function renderLegacyRedirectPage(redirects) {
    const serializedRedirects = serializeStructuredData(redirects);
    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="robots" content="noindex, follow">
    <link rel="canonical" href="${SITE_URL}/blogs/posts/">
    <title>Legacy Blog URL Redirect | Hwan Heo</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            background-color: #f5f5f5;
        }
        .message {
            max-width: 38rem;
            text-align: center;
            padding: 20px;
        }
    </style>
</head>
<body>
    <main class="message">
        <h1>Legacy blog URL</h1>
        <p id="legacy-redirect-message">Checking the legacy post identifier...</p>
        <p><a href="/blogs/">Return to the blog archive</a></p>
    </main>

    <script>
        (function() {
            const redirects = ${serializedRedirects};
            const params = new URLSearchParams(window.location.search);
            const legacyId = params.get('id') || '';
            const target = redirects[legacyId];
            const message = document.getElementById('legacy-redirect-message');

            if (target) {
                let canonical = document.querySelector('link[rel="canonical"]');
                if (!canonical) {
                    canonical = document.createElement('link');
                    canonical.rel = 'canonical';
                    document.head.appendChild(canonical);
                }
                canonical.href = new URL(target, window.location.origin).href;

                const currentPath = window.location.pathname.replace(/\\/+$/, '/');
                if (currentPath !== target) {
                    window.location.replace(target);
                    return;
                }
            }

            if (message) {
                message.textContent = legacyId
                    ? 'No published post mapping exists for this legacy identifier.'
                    : 'No legacy post identifier was provided.';
            }
        })();
    </script>
</body>
</html>
`;
}

function generateLegacyRedirectPages() {
    const html = renderLegacyRedirectPage(legacyRedirects);
    const postsDir = path.join(distDir, 'blogs', 'posts');
    ensureDirSync(postsDir);
    fs.writeFileSync(path.join(postsDir, 'index.html'), html);
    fs.writeFileSync(path.join(distDir, 'blogs', 'redirect-legacy-posts.html'), html);
    listSeriesRedirectEntries(siteData).forEach((entry) => {
        writeHtmlRoute(entry.path, renderSeriesRedirectPage(entry.target));
    });
    console.log('Generated legacy redirect fallback pages');
}

function writeHtmlRoute(routePath, html) {
    const outputDir = path.join(distDir, routePath.replace(/^\/+|\/+$/g, ''));
    ensureDirSync(outputDir);
    fs.writeFileSync(path.join(outputDir, 'index.html'), html);
}

function normalizeEditorialFigures(htmlContent) {
    const cleanCaptionHtml = (captionHtml) => String(captionHtml || '')
        .replace(
            /(<strong\b[^>]*>)\s*(?:Figure|Fig)\.?\s*(?:\d+)?\s*(?:[.:]\s*)?/i,
            '$1'
        )
        .replace(/^\s*(?:Figure|Fig)\.?\s*\d+\s*[.:]\s*/i, '')
        .replace(/^\s*(?:Figure|Fig)\s*credit\s*:\s*/i, 'Credit: ')
        .replace(/^\s*(?:Figure|Fig)\s+from\s+/i, 'Source: ')
        .replace(/^\s*(?:Figure|Fig)\.?\s*:\s*/i, '')
        .replace(/^\s*Fig\.\s*/i, '')
        .replace(/<(strong|em)\b[^>]*>\s*<\/\1>/gi, '')
        .trim();
    const getFigureMediaMeasure = (figureBody) => {
        const mediaTags = Array.from(String(figureBody || '').matchAll(/<(?:img|video)\b[^>]*>/gi));
        if (mediaTags.length !== 1) {
            return '';
        }

        const mediaTag = mediaTags[0][0];
        const widthAttribute = mediaTag.match(/\bwidth\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>]+))/i);
        const styleAttribute = mediaTag.match(/\bstyle\s*=\s*(?:"([^"]+)"|'([^']+)')/i);
        const inlineWidth = String(styleAttribute?.[1] || styleAttribute?.[2] || '')
            .match(/(?:^|;)\s*width\s*:\s*([^;]+)/i)?.[1];
        const configuredWidth = String(
            widthAttribute?.[1]
            || widthAttribute?.[2]
            || widthAttribute?.[3]
            || inlineWidth
            || ''
        ).trim();
        const percentage = configuredWidth.match(/^(\d+(?:\.\d+)?)%$/);

        if (!percentage) {
            return '';
        }

        const numericWidth = Number.parseFloat(percentage[1]);
        return numericWidth >= 25 && numericWidth < 100 ? `${numericWidth}%` : '';
    };
    const addEditorialFigureClasses = (figureAttributes, figureBody) => {
        const attributes = String(figureAttributes || '');
        const mediaMeasure = getFigureMediaMeasure(figureBody);
        const classMatch = attributes.match(/\bclass=(['"])(.*?)\1/i);
        const classes = new Set(classMatch?.[2].split(/\s+/).filter(Boolean) || []);
        classes.add('post-media');
        classes.add('post-media--editorial');
        if (mediaMeasure) {
            classes.add('post-media--narrow');
        }

        let updatedAttributes = classMatch
            ? attributes.replace(classMatch[0], `class=${classMatch[1]}${Array.from(classes).join(' ')}${classMatch[1]}`)
            : `${attributes} class="${Array.from(classes).join(' ')}"`;

        if (!mediaMeasure) {
            return updatedAttributes;
        }

        const styleMatch = updatedAttributes.match(/\bstyle=(['"])(.*?)\1/i);
        if (styleMatch) {
            const existingStyles = styleMatch[2].trim().replace(/;?$/, ';');
            return updatedAttributes.replace(
                styleMatch[0],
                `style=${styleMatch[1]}${existingStyles} --post-figure-media-width: ${mediaMeasure};${styleMatch[1]}`
            );
        }

        updatedAttributes += ` style="--post-figure-media-width: ${mediaMeasure};"`;
        return updatedAttributes;
    };
    const extractCaption = (captionBlock) => {
        const block = String(captionBlock || '').trim();
        const figcaptionMatch = block.match(/^<figcaption\b[^>]*>([\s\S]*?)<\/figcaption>$/i);
        if (figcaptionMatch) {
            return cleanCaptionHtml(figcaptionMatch[1]);
        }

        const paragraphMatch = block.match(/^<p\b[^>]*>([\s\S]*?)<\/p>$/i);
        if (paragraphMatch) {
            const paragraphHtml = paragraphMatch[1].trim();
            const plainText = paragraphHtml.replace(/<[^>]+>/g, '').trim();
            const isEntirelyEmphasized = /^<em\b[^>]*>[\s\S]*<\/em>$/i.test(paragraphHtml);
            const hasCaptionPrefix = /^(?:Figure|Fig|Source|Credit|Ref(?:erence)?|출처)\b\s*[.:]?/i.test(plainText);

            return isEntirelyEmphasized || hasCaptionPrefix
                ? cleanCaptionHtml(paragraphHtml.replace(/^<em\b[^>]*>|<\/em>$/gi, ''))
                : '';
        }

        const listMatch = block.match(/^<ul\b[^>]*>([\s\S]*?)<\/ul>$/i);
        if (!listMatch) {
            return '';
        }

        const listItems = Array.from(listMatch[1].matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/gi));
        if (listItems.length !== 1 || /<(?:ul|ol)\b/i.test(listItems[0][1])) {
            return '';
        }

        return cleanCaptionHtml(listItems[0][1]);
    };
    const unwrapMediaParagraph = (mediaHtml) => String(mediaHtml || '')
        .trim()
        .replace(/^<p\b[^>]*>\s*([\s\S]*?)\s*<\/p>$/i, '$1')
        .trim();
    const wrapFigure = (mediaHtml, captionHtml) => `<figure class="post-media post-media--editorial">
${unwrapMediaParagraph(mediaHtml)}
<figcaption><span class="post-figure-index"></span><span class="post-figure-caption">${captionHtml}</span></figcaption>
</figure>`;
    const preservedFigures = [];
    const figurePlaceholderPrefix = '___POST_EDITORIAL_FIGURE_';
    const mediaUnitPattern = '(?:<p\\b[^>]*>\\s*(?:<img\\b[^>]*>|<video\\b[^>]*>[\\s\\S]*?<\\/video>)\\s*<\\/p>|<img\\b[^>]*>|<video\\b[^>]*>[\\s\\S]*?<\\/video>)';
    const captionBlockPattern = '(?:<figcaption\\b[^>]*>[\\s\\S]*?<\\/figcaption>|<p\\b[^>]*>[\\s\\S]*?<\\/p>|<ul\\b[^>]*>[\\s\\S]*?<\\/ul>)';

    let normalized = String(htmlContent || '').replace(
        /<figure\b[^>]*>[\s\S]*?<\/figure>/gi,
        (figureHtml) => {
            const placeholder = `${figurePlaceholderPrefix}${preservedFigures.length}___`;
            preservedFigures.push(figureHtml);
            return placeholder;
        }
    );

    normalized = normalized.replace(
        new RegExp(`((?:${mediaUnitPattern}\\s*)+)(${captionBlockPattern})`, 'gi'),
        (match, mediaHtml, captionBlock) => {
            const captionHtml = extractCaption(captionBlock);
            return captionHtml ? wrapFigure(mediaHtml, captionHtml) : match;
        }
    );

    normalized = normalized.replace(
        new RegExp(`((?:<img\\b[^>]*>|<video\\b[^>]*>[\\s\\S]*?<\\/video>))\\s*<\\/p>\\s*(${captionBlockPattern})`, 'gi'),
        (match, mediaHtml, captionBlock) => {
            const captionHtml = extractCaption(captionBlock);
            return captionHtml ? `</p>\n${wrapFigure(mediaHtml, captionHtml)}` : match;
        }
    );

    preservedFigures.forEach((figureHtml, index) => {
        normalized = normalized.replace(`${figurePlaceholderPrefix}${index}___`, figureHtml);
    });

    let figureIndex = 0;
    return normalized.replace(
        /<figure\b[^>]*>[\s\S]*?<\/figure>/gi,
        (figureHtml) => {
            return figureHtml.replace(
                /^<figure\b([^>]*)>([\s\S]*?)<figcaption\b[^>]*>([\s\S]*?)<\/figcaption>([\s\S]*?)<\/figure>$/i,
                (match, figureAttributes, figureBody, captionHtml, figureEnd) => {
                    figureIndex += 1;
                    const label = `FIG. ${String(figureIndex).padStart(2, '0')}`;
                    const cleanedCaption = captionHtml.includes('post-figure-caption')
                        ? captionHtml
                        : cleanCaptionHtml(captionHtml);
                    const caption = cleanedCaption.includes('post-figure-index')
                        ? cleanedCaption.replace(/<span class="post-figure-index">[\s\S]*?<\/span>/i, `<span class="post-figure-index">${label}</span>`)
                        : `<span class="post-figure-index">${label}</span><span class="post-figure-caption">${cleanedCaption}</span>`;
                    const attributes = addEditorialFigureClasses(figureAttributes, figureBody);

                    return `<figure${attributes}>${figureBody}<figcaption>${caption}</figcaption>${figureEnd}</figure>`;
                }
            );
        }
    );
}

function normalizeEditorialCodeBlocks(htmlContent) {
    const languageLabels = {
        bash: 'BASH',
        c: 'C',
        cpp: 'C++',
        csharp: 'C#',
        css: 'CSS',
        cuda: 'CUDA',
        glsl: 'GLSL',
        html: 'HTML',
        javascript: 'JAVASCRIPT',
        js: 'JAVASCRIPT',
        json: 'JSON',
        jsx: 'JSX',
        markup: 'HTML',
        plaintext: 'TEXT',
        python: 'PYTHON',
        rust: 'RUST',
        shell: 'SHELL',
        sql: 'SQL',
        text: 'TEXT',
        ts: 'TYPESCRIPT',
        tsx: 'TSX',
        typescript: 'TYPESCRIPT',
        yaml: 'YAML'
    };
    const addClassName = (attributes, className) => {
        const source = String(attributes || '');
        const classMatch = source.match(/\bclass=(['"])(.*?)\1/i);
        if (!classMatch) {
            return `${source} class="${className}"`;
        }

        const classes = new Set(classMatch[2].split(/\s+/).filter(Boolean));
        classes.add(className);
        return source.replace(classMatch[0], `class=${classMatch[1]}${Array.from(classes).join(' ')}${classMatch[1]}`);
    };

    return String(htmlContent || '').replace(
        /<pre\b([^>]*)>\s*<code\b([^>]*)>/gi,
        (match, preAttributes, codeAttributes) => {
            const languageClass = `${preAttributes} ${codeAttributes}`.match(/\blanguage-([a-z0-9_+.-]+)/i)?.[1] || '';
            const normalizedLanguage = languageClass.toLowerCase();
            const languageLabel = languageLabels[normalizedLanguage]
                || normalizedLanguage.replace(/[_.-]+/g, ' ').toUpperCase();
            const codeLabel = languageLabel ? `CODE / ${languageLabel}` : 'CODE';
            const attributes = addClassName(preAttributes, 'post-code-block');

            return `<pre${attributes} data-code-label="${codeLabel}"><code${codeAttributes}>`;
        }
    );
}

function normalizePostContent(post, content, htmlContent, lang) {
    let updatedHtmlContent = normalizeContentHeadingHierarchy(htmlContent);
    const postTitle = post[`title_${lang}`] || post.title_eng || post.id;
    const shareLabels = lang === 'kor'
        ? {
            copied: '링크 복사됨',
            ready: '글 주소를 바로 공유할 수 있습니다.'
        }
        : {
            copied: 'Link copied',
            ready: 'Post URL is ready to share.'
        };

    const shareButtonHtml = `<button id="copyButton" type="button" aria-label="Copy post link">
    ${renderSiteIcon('link-45deg')}
</button>

<div id="myshare_modal" class="share_modal" role="status" aria-live="polite" aria-hidden="true">
    <div class="share_modal-content">
        <button class="share_modal_close" type="button" aria-label="Dismiss">
            ${renderSiteIcon('x-lg')}
        </button>
        <span class="share_modal-icon" aria-hidden="true">
            ${renderSiteIcon('check2')}
        </span>
        <span class="share_modal-message">
            <strong>${shareLabels.copied}</strong>
            <small>${shareLabels.ready}</small>
        </span>
        <div class="copy_indicator-container">
            <div class="copy_indicator" id="share_modalIndicator"></div>
        </div>
    </div>
</div>

`;

    updatedHtmlContent = shareButtonHtml + updatedHtmlContent;

    if (!content.includes('<nav class="toc">')) {
        const { tocHtml, contentHtml } = generateTOC(updatedHtmlContent, lang);
        const contentsLabel = lang === 'kor' ? '목차' : 'Contents';
        const inlineTocHtml = tocHtml.replace(/<div class="toc-title">.*?<\/div>/, '');
        updatedHtmlContent = tocHtml
            ? `<details class="post-contents"><summary>${contentsLabel}</summary><nav aria-label="${contentsLabel}">${inlineTocHtml}</nav></details><nav id="post-toc" class="toc" aria-label="Table of contents">${tocHtml}</nav>${contentHtml}`
            : contentHtml;
    }

    if (!updatedHtmlContent.includes('id="post-toc"')) {
        updatedHtmlContent = updatedHtmlContent.replace('<nav class="toc"', '<nav id="post-toc" class="toc"');
    }

    updatedHtmlContent = updatedHtmlContent.replace(
        new RegExp(`\\./${escapeRegExp(post.id)}/assets/`, 'g'),
        `/blogs/posts/${post.id}/assets/`
    );

    updatedHtmlContent = updatedHtmlContent.replace(
        /\b(src|poster)=(["'])\.\/assets\//g,
        `$1=$2/blogs/posts/${post.id}/assets/`
    );

    updatedHtmlContent = updatedHtmlContent.replace(
        /\b(src|poster)=(["'])\.\/([0-9]{6}_[A-Za-z0-9_]+)\/assets\//g,
        '$1=$2/blogs/posts/$3/assets/'
    );

    updatedHtmlContent = replaceLegacyPostLinks(updatedHtmlContent, lang);
    updatedHtmlContent = normalizeContentImageAccessibility(updatedHtmlContent, {
        title: postTitle
    });
    updatedHtmlContent = renderMotionFigures(updatedHtmlContent, post.id, lang);
    updatedHtmlContent = normalizeEditorialFigures(updatedHtmlContent);
    updatedHtmlContent = normalizeEditorialCodeBlocks(updatedHtmlContent);
    return updatedHtmlContent;
}

async function generatePostPage(post, lang) {
    const mdPath = path.join(__dirname, 'posts', post.id, `content-${lang}.md`);
    if (!fs.existsSync(mdPath)) {
        throw new Error(`Missing content file: ${mdPath}`);
    }

    const mdContent = fs.readFileSync(mdPath, 'utf8');
    const { content, frontmatter } = parsePostMarkdownSource(mdContent);

    const parsedHtml = parseMarkdownWithMath(content, (source) => marked.parse(source));
    const normalizedHtml = await normalizeContentImageSurfaces(normalizePostContent(post, content, parsedHtml, lang));
    const runtimeFeatures = inferPostRuntimeFeatures({
        post,
        contentSource: content,
        contentHtml: normalizedHtml,
        frontmatter
    });
    const explicitSubtitle = post[`subtitle_${lang}`] || post.subtitle_eng || '';
    const derivedDescription = deriveDescriptionFromHtml(normalizedHtml);
    const descriptionSource = explicitSubtitle && explicitSubtitle.length < 50 && derivedDescription
        ? `${explicitSubtitle}. ${derivedDescription}`
        : explicitSubtitle || derivedDescription || post[`title_${lang}`] || post.title_eng;
    const metaDescription = post[`seoDescription_${lang}`]?.trim() || truncateText(descriptionSource, 160);
    const readingTime = calculateReadingTime(normalizedHtml);
    const html = renderPostPage({
        post,
        lang,
        contentHtml: normalizedHtml,
        metaDescription,
        readingTime,
        runtimeFeatures,
        siteData
    });

    const slugDir = lang === 'eng' ? post.slug : `${post.slug}-kor`;
    const postDir = path.join(distDir, 'blogs', 'posts', slugDir);
    ensureDirSync(postDir);
    fs.writeFileSync(path.join(postDir, 'index.html'), html);
    console.log(`Generated: /blogs/posts/${slugDir}/index.html`);
    return getPostRoute(post, lang);
}

function getTargetLanguages(post, postTargets) {
    if (!postTargets) {
        return post.languages;
    }

    const languages = postTargets.get(post.id);
    if (!languages) {
        return [];
    }

    return post.languages.filter((lang) => languages.has(lang));
}

async function generatePostPages(postTargets = null) {
    const routes = [];

    for (const post of siteData.routablePosts) {
        for (const lang of getTargetLanguages(post, postTargets)) {
            routes.push(await generatePostPage(post, lang));
        }
    }

    return routes;
}

function validateContentFiles() {
    const missingFiles = [];

    siteData.routablePosts.forEach((post) => {
        post.languages.forEach((lang) => {
            const mdPath = path.join(__dirname, 'posts', post.id, `content-${lang}.md`);
            if (!fs.existsSync(mdPath)) {
                missingFiles.push(mdPath);
            }
        });
    });

    if (missingFiles.length > 0) {
        throw new Error(`Missing content files:\n${missingFiles.join('\n')}`);
    }
}

function getProjectSlugFromUrl(url) {
    const match = String(url || '').match(/^projects\/([^/]+)\/?$/);
    return match ? match[1] : '';
}

function getProjectTitleLabel(project) {
    return String(project.title || project.heroTitle || 'Project')
        .replace(/<br\s*\/?>/gi, ' ')
        .replace(/<[^>]*>/g, '')
        .replace(/\s+/g, ' ')
        .trim();
}

function buildProjectNavItems(projectEntries) {
    const bySlug = new Map(projectEntries.map((entry) => [entry.slug, entry]));
    const ordered = [];
    const seen = new Set();

    (siteData.portfolioProjects || []).forEach((portfolioProject) => {
        const slug = getProjectSlugFromUrl(portfolioProject.url);
        if (!slug || !bySlug.has(slug) || seen.has(slug)) {
            return;
        }

        const entry = bySlug.get(slug);
        ordered.push({
            slug,
            label: getProjectTitleLabel(portfolioProject) || getProjectTitleLabel(entry.project)
        });
        seen.add(slug);
    });

    return ordered;
}

function getProjectNav(projectNavItems, currentSlug) {
    const currentIndex = projectNavItems.findIndex((item) => item.slug === currentSlug);
    if (currentIndex === -1 || projectNavItems.length < 2) {
        return null;
    }

    return {
        currentSlug,
        items: projectNavItems,
        previous: projectNavItems[(currentIndex - 1 + projectNavItems.length) % projectNavItems.length],
        next: projectNavItems[(currentIndex + 1) % projectNavItems.length]
    };
}

function generateProjectPages() {
    const projectEntries = listProjectEntries();

    const projectNavItems = buildProjectNavItems(projectEntries);

    projectEntries.forEach((entry) => {
        const { slug, contentPath, project } = entry;
        const markdown = fs.readFileSync(contentPath, 'utf8');
        const contentHtml = markdown.trimStart().startsWith('<')
            ? markdown
            : parseProjectMarkdown(markdown, (source) => marked.parse(source));
        const html = renderProjectPage({
            project,
            canonicalUrl: `${SITE_URL}${entry.route}`,
            socialImage: getProjectSocialImage(entry, siteData, portfolioProfile.socialImage),
            contentHtml: normalizeContentImageAccessibility(contentHtml, {
                title: project.title || slug
            }),
            projectNav: getProjectNav(projectNavItems, slug)
        });

        const outputDir = path.join(distDir, 'projects', slug);
        ensureDirSync(outputDir);
        fs.writeFileSync(path.join(outputDir, 'index.html'), html);
        console.log(`Generated project: /projects/${slug}/index.html`);
    });
}

function generateSitemap() {
    const urls = buildSitemapEntries(siteData).map((entry) => ({
        ...entry,
        loc: `${SITE_URL}${entry.path}`
    }));

    const lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">'
    ];
    urls.forEach((url) => {
        lines.push('  <url>');
        lines.push(`    <loc>${escapeXml(url.loc)}</loc>`);
        const alternates = url.paths ? getLanguageAlternates(url.paths)
            : url.type === 'post' ? getPostAlternates(siteData.postById[url.id]) : [];
        for (const alternate of alternates) {
            lines.push(`    <xhtml:link rel="alternate" hreflang="${alternate.hreflang}" href="${escapeXml(alternate.href)}" />`);
        }
        if (url.lastmod) {
            lines.push(`    <lastmod>${escapeXml(url.lastmod)}</lastmod>`);
        }
        lines.push(`    <changefreq>${url.changefreq}</changefreq>`);
        lines.push(`    <priority>${url.priority}</priority>`);
        lines.push('  </url>');
    });
    lines.push('</urlset>');

    const sitemapXml = `${lines.join('\n')}\n`;
    ['sitemap.xml', 'google-sitemap.xml'].forEach((fileName) => {
        fs.writeFileSync(path.join(distDir, fileName), sitemapXml);
    });
    fs.writeFileSync(
        path.join(distDir, 'google-sitemap.txt'),
        `${urls.map((url) => url.loc).join('\n')}\n`
    );
    console.log('Generated sitemap.xml, google-sitemap.xml, and google-sitemap.txt');
}

function generateFeed() {
    const feedItems = siteData.posts
        .filter((post) => post.languages.includes('eng'))
        .slice(0, 30)
        .map((post) => {
            const route = getPostRoute(post, 'eng');
            const url = `${SITE_URL}${route}`;
            const description = post.subtitle_eng || post.title_eng;
            const pubDate = new Date(`${post.date}T00:00:00Z`).toUTCString();
            return [
                '    <item>',
                `      <title>${escapeXml(post.title_eng)}</title>`,
                `      <link>${escapeXml(url)}</link>`,
                `      <guid isPermaLink="true">${escapeXml(url)}</guid>`,
                `      <pubDate>${escapeXml(pubDate)}</pubDate>`,
                '      <language>en</language>',
                `      <description>${escapeXml(description)}</description>`,
                '    </item>'
            ].join('\n');
        }).join('\n');

    const feed = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<rss version="2.0">',
        '  <channel>',
        "    <title>Hwan Heo's Blog</title>",
        `    <link>${SITE_URL}/blogs/</link>`,
        '    <description>Technical articles on sparse 3D generation, neural rendering, mesh processing, CUDA kernels, and production inference optimization.</description>',
        '    <language>en</language>',
        feedItems,
        '  </channel>',
        '</rss>'
    ].join('\n');

    const feedDir = path.join(distDir, 'blogs');
    ensureDirSync(feedDir);
    fs.writeFileSync(path.join(feedDir, 'feed.xml'), `${feed}\n`);
    console.log('Generated RSS feed: /blogs/feed.xml');
}

function generateRobotsTxt() {
    const robotsTxt = `User-agent: *
Allow: /

Sitemap: ${SITE_URL}/google-sitemap.xml
`;

    fs.writeFileSync(path.join(distDir, 'robots.txt'), robotsTxt);
    console.log('Generated robots.txt');
}

function generateSupportFiles() {
    fs.copyFileSync(path.join(repoRoot, '404.html'), path.join(distDir, '404.html'));
    const redirectOldSiteHtml = fs.readFileSync(path.join(__dirname, 'redirect-old-site.html'), 'utf8');
    const oldSiteRedirectDir = path.join(distDir, 'hwan-h-heo.io');
    ensureDirSync(oldSiteRedirectDir);
    fs.writeFileSync(path.join(oldSiteRedirectDir, 'index.html'), redirectOldSiteHtml);
    fs.writeFileSync(path.join(distDir, '.nojekyll'), '');
}

async function generateAllSocialImages() {
    const images = [
        getSocialImage(portfolioProfile.socialImage),
        ...siteData.routablePosts.map(getPostSocialImage),
        ...listProjectEntries().map((entry) => getProjectSocialImage(entry, siteData, portfolioProfile.socialImage))
    ];
    await generateSocialImages({ images, distDir });
}

async function buildSite() {
    resetDistDir();
    copyStaticAssets();
    writeBrowserSiteData();
    generateProjectPages();
    await generateBlogCoverPreviews({ siteData, repoRoot, distDir });
    generatePortfolioIndex();
    generateCvPage();
    validateContentFiles();
    validateLegacyRedirects(siteData, legacyRedirects);
    generateBlogListings();
    generateLegacyRedirectPages();
    await generatePostPages();
    generateSitemap();
    generateFeed();
    generateSearchIndex({ siteData, repoRoot, distDir });
    generateRobotsTxt();
    generateSupportFiles();
    await generateAllSocialImages();
    stampDeploymentVersion({ distDir });
    versionStaticAssetReferences({ distDir });
    warnLargeMedia(distDir);

    console.log('\nBuild completed successfully.');
    console.log(`Total posts generated: ${siteData.routablePosts.length} (${siteData.unlistedPosts.length} unlisted)`);
    console.log(`Output directory: ${distDir}`);
}

async function buildIncremental(options = {}) {
    const changedFiles = getChangedFiles({
        changedFiles: options.changedFiles,
        repoRoot
    });
    const impact = analyzeChangedFiles(changedFiles, siteData);

    if (!fs.existsSync(path.join(distDir, 'deployment-version.json'))
        || !fs.existsSync(path.join(distDir, 'vendor', 'katex', 'katex.min.js'))) {
        console.log('Incremental build needs a complete blogs/dist with current browser assets. Running full build.');
        await buildSite();
        return;
    }

    if (impact.strategy !== 'incremental') {
        console.log('Incremental build fell back to a full build.');
        impact.reasons.forEach((reason) => console.log(`- ${reason}`));
        await buildSite();
        return;
    }

    validateContentFiles();
    validateLegacyRedirects(siteData, legacyRedirects);
    copyIncrementalStaticFiles(impact.staticFiles || []);
    writeBrowserSiteData();
    impact.postTargets.forEach((languages, postId) => {
        copyPostSource(postId);
    });
    await generateBlogCoverPreviews({ siteData, repoRoot, distDir });
    generatePortfolioIndex();
    generateCvPage();
    const generatedRoutes = await generatePostPages(impact.postTargets);
    generateBlogListings();
    generateLegacyRedirectPages();
    generateSitemap();
    generateFeed();
    generateSearchIndex({ siteData, repoRoot, distDir });
    generateRobotsTxt();
    generateSupportFiles();
    await generateAllSocialImages();
    stampDeploymentVersion({ distDir });
    versionStaticAssetReferences({ distDir });
    warnLargeMedia(distDir);

    console.log('\nIncremental build completed successfully.');
    console.log(`Changed files: ${serializeChangedFiles(changedFiles) || '(none)'}`);
    console.log(`Static files copied: ${(impact.staticFiles || []).length}`);
    console.log(`Post pages generated: ${generatedRoutes.length}`);
    generatedRoutes.forEach((route) => console.log(`- ${route}`));
}

const options = parseArguments(process.argv.slice(2));
const buildPromise = options.incremental
    ? buildIncremental(options)
    : buildSite();

buildPromise.catch((error) => {
    console.error(error);
    process.exit(1);
});
