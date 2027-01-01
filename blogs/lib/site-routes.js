const fs = require('fs');
const path = require('path');
const {
    createArchiveSlug,
    getPostSeriesIds,
    getBlogHomeUrl: getBlogHomeRoute,
    getTagUrl: getTagRoute
} = require('../js/site-data-client');

const DEFAULT_REPO_ROOT = path.join(__dirname, '..', '..');

function getPostRoute(post, language) {
    const slug = language === 'eng' ? post.slug : `${post.slug}-kor`;
    return `/blogs/posts/${slug}/`;
}

function getSeriesRoute(seriesId, language = 'eng') {
    return `/blogs/series/${createArchiveSlug(seriesId)}${language === 'kor' ? '-kor' : ''}/`;
}

function listTagArchiveEntries(siteData, minimumPosts = 2) {
    const byTag = new Map();
    siteData.posts.forEach((post) => {
        (post.tags || []).forEach((tag) => {
            if (!byTag.has(tag)) {
                byTag.set(tag, []);
            }
            byTag.get(tag).push(post);
        });
    });

    return [...byTag.entries()]
        .filter(([, posts]) => posts.length >= minimumPosts)
        .map(([tag, posts]) => ({
            id: createArchiveSlug(tag),
            tag,
            title: tag,
            posts: [...posts].sort((a, b) => new Date(b.date) - new Date(a.date)),
            path: getTagRoute(tag),
            type: 'tag'
        }))
        .sort((a, b) => a.title.localeCompare(b.title));
}

function listSeriesArchiveEntries(siteData, minimumPosts = 1) {
    const bySeries = new Map();
    siteData.posts.forEach((post) => {
        getPostSeriesIds(post).forEach((seriesId) => {
            if (!bySeries.has(seriesId)) {
                bySeries.set(seriesId, []);
            }
            bySeries.get(seriesId).push(post);
        });
    });

    return [...bySeries.entries()]
        .filter(([, posts]) => posts.length >= minimumPosts)
        .map(([seriesId, posts]) => ({
            id: createArchiveSlug(seriesId),
            seriesId,
            title: siteData.series?.[seriesId]?.eng || seriesId,
            posts: [...posts].sort((a, b) => new Date(b.date) - new Date(a.date)),
            path: getSeriesRoute(seriesId),
            type: 'series'
        }))
        .sort((a, b) => a.title.localeCompare(b.title));
}

function listProjectEntries(repoRoot = DEFAULT_REPO_ROOT) {
    const projectsDir = path.join(repoRoot, 'projects');
    if (!fs.existsSync(projectsDir)) {
        return [];
    }

    return fs.readdirSync(projectsDir, { withFileTypes: true })
        .filter((entry) => entry.isDirectory())
        .map((entry) => {
            const projectDir = path.join(projectsDir, entry.name);
            const metadataPath = path.join(projectDir, 'project.json');
            const contentPath = path.join(projectDir, 'content.md');
            if (!fs.existsSync(metadataPath) || !fs.existsSync(contentPath)) {
                return null;
            }

            return {
                slug: entry.name,
                route: `/projects/${entry.name}/`,
                projectDir,
                metadataPath,
                contentPath,
                project: JSON.parse(fs.readFileSync(metadataPath, 'utf8'))
            };
        })
        .filter(Boolean)
        .sort((a, b) => a.slug.localeCompare(b.slug));
}

// The HTML, navigation and sitemap all use the same pairs of listing URLs.
function listBlogPages(siteData) {
    const pages = [];
    const seen = new Set();
    function add(type, pathFor, archive) {
        const paths = { eng: pathFor('eng'), kor: pathFor('kor') };
        for (const [language, route] of Object.entries(paths)) {
            if (seen.has(route)) throw new Error(`Duplicate blog route: ${route}`);
            seen.add(route);
            pages.push({ type, path: route, paths, language, archive });
        }
    }
    add('blog-index', getBlogHomeRoute);
    for (const entry of listSeriesArchiveEntries(siteData)) {
        add('series-archive', lang => getSeriesRoute(entry.seriesId, lang), entry);
    }
    for (const entry of listTagArchiveEntries(siteData)) {
        add('tag-archive', lang => getTagRoute(entry.tag, lang), entry);
    }
    return pages;
}

function buildPublicRoutes(siteData, repoRoot = DEFAULT_REPO_ROOT) {
    const routes = [
        { path: '/', type: 'portfolio' },
        { path: '/cv/', type: 'cv' },
        ...listBlogPages(siteData).map(({ path, type, language, archive }) => ({
            path, type, language, id: archive?.seriesId || archive?.tag
        })),
        { path: '/blogs/search/?q=3d', type: 'blog-search' },
        { path: '/blogs/3DViewer/', type: 'utility' },
        { path: '/blogs/editor/', type: 'editor' }
    ];

    siteData.posts.forEach((post) => {
        post.languages.forEach((language) => {
            routes.push({
                path: getPostRoute(post, language),
                type: 'post',
                id: post.id,
                language
            });
        });
    });

    listProjectEntries(repoRoot).forEach((entry) => {
        routes.push({ path: entry.route, type: 'project', id: entry.slug });
    });

    return routes;
}

function archiveLastModified(posts) {
    // The first article is the newest by publication date, not by revision date.
    return posts.map(post => post.updated || post.date).sort().at(-1);
}

function buildSitemapEntries(siteData, repoRoot = DEFAULT_REPO_ROOT) {
    const entries = [
        { path: '/', changefreq: 'weekly', priority: '1.0' },
        { path: '/cv/', changefreq: 'monthly', priority: '0.7' },
        ...listBlogPages(siteData).map(({ path, paths, archive }) => ({
            path, paths,
            lastmod: archive ? archiveLastModified(archive.posts) : undefined,
            changefreq: archive ? 'monthly' : 'weekly',
            priority: archive ? '0.6' : '0.9'
        }))
    ];

    siteData.posts.forEach((post) => {
        post.languages.forEach((language) => {
            entries.push({
                path: getPostRoute(post, language),
                type: 'post',
                id: post.id,
                language,
                lastmod: post.updated || post.date,
                changefreq: 'monthly',
                priority: '0.8'
            });
        });
    });

    listProjectEntries(repoRoot).forEach((entry) => {
        entries.push({
            path: entry.route,
            type: 'project',
            id: entry.slug,
            changefreq: 'monthly',
            priority: '0.7'
        });
    });

    return entries;
}

module.exports = {
    buildPublicRoutes,
    buildSitemapEntries,
    createArchiveSlug,
    getBlogHomeRoute,
    listBlogPages,
    getPostRoute,
    getSeriesRoute,
    getTagRoute,
    listSeriesArchiveEntries,
    listTagArchiveEntries,
    listProjectEntries
};
