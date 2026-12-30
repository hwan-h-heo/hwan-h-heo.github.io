(function(root, factory) {
    const api = factory();
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    }
    if (root) {
        root.siteDataClient = api;
    }
})(typeof window !== 'undefined' ? window : null, function() {
    const DATA_PATH = '/blogs/data/site-data.json';
    let siteDataPromise;

    function getPostSeriesIds(post) {
        const additional = Array.isArray(post.additionalSeries) ? post.additionalSeries : [];
        return [...new Set([post.series, ...additional].filter((id) => typeof id === 'string' && id))];
    }

    function createSlug(title) {
        return String(title || '')
            .toLowerCase()
            .replace(/[^\w\s-]/g, '')
            .replace(/\s+/g, '-')
            .replace(/-+/g, '-')
            .trim();
    }

    function normalizeSiteData(rawSiteData) {
        const posts = rawSiteData.posts
            .filter((post) => (post.status || 'published') === 'published')
            .map((post) => ({
                ...post,
                languages: [...post.languages],
                additionalSeries: Array.isArray(post.additionalSeries) ? [...post.additionalSeries] : [],
                tags: Array.isArray(post.tags) ? [...post.tags] : [],
                status: post.status || 'published',
                cover: post.cover || '/assets/blog_bg.jpeg',
                updated: post.updated || post.date,
                slug: post.slug || createSlug(post.title_eng || post.id)
            }))
            .sort((a, b) => new Date(b.date) - new Date(a.date));

        const postById = Object.fromEntries(posts.map((post) => [post.id, post]));

        return {
            posts,
            blogHome: { ...(rawSiteData.blogHome || {}) },
            series: rawSiteData.series || {},
            portfolioProjects: rawSiteData.portfolioProjects || [],
            publications: rawSiteData.publications || [],
            talks: rawSiteData.talks || [],
            featuredPortfolioPosts: (rawSiteData.featuredPortfolioPosts || []).map((item) => ({
                ...item,
                post: postById[item.id]
            })),
            postById
        };
    }

    async function loadSiteData() {
        if (!siteDataPromise) {
            siteDataPromise = fetch(DATA_PATH, { cache: 'no-store' })
                .then((response) => {
                    if (!response.ok) {
                        throw new Error(`Failed to load ${DATA_PATH}`);
                    }
                    return response.json();
                })
                .then(normalizeSiteData);
        }

        return siteDataPromise;
    }

    function getPostTitle(post, lang) {
        return post[`title_${lang}`] || post.title_eng;
    }

    function getPostSubtitle(post, lang) {
        return post[`subtitle_${lang}`] || post.subtitle_eng || '';
    }

    function getPostLanguage(post, lang) {
        return post.languages.includes(lang) ? lang : 'eng';
    }

    function getPostLanguageNotice(post, lang) {
        return getPostLanguage(post, lang) === lang ? '' : (lang === 'kor' ? '영문' : 'Korean');
    }

    function getArchivedTagSet(siteData, minimumPosts = 2) {
        const counts = new Map();
        siteData.posts.forEach((post) => {
            (post.tags || []).forEach((tag) => counts.set(tag, (counts.get(tag) || 0) + 1));
        });
        return new Set([...counts].filter(([, count]) => count >= minimumPosts).map(([tag]) => tag));
    }

    function getBlogHomeUrl(language = 'eng') {
        return language === 'kor' ? '/blogs/kor/' : '/blogs/';
    }

    function createArchiveSlug(value) {
        return String(value || '')
            .toLowerCase()
            .replace(/&/g, 'and')
            .replace(/[^a-z0-9]+/g, '-')
            .replace(/^-|-$/g, '');
    }

    function getTagUrl(tag, language = 'eng') {
        return `/blogs/tags/${createArchiveSlug(tag)}${language === 'kor' ? '-kor' : ''}/`;
    }

    function getPostUrl(post, lang) {
        const resolvedLang = getPostLanguage(post, lang);
        return `/blogs/posts/${resolvedLang === 'eng' ? post.slug : `${post.slug}-kor`}/`;
    }

    function isFromArchive(post, siteData) {
        const archiveStartPostId = siteData.blogHome?.archiveStartPostId;
        const archiveStartPost = archiveStartPostId
            ? (siteData.postById?.[archiveStartPostId]
                || siteData.posts.find((entry) => entry.id === archiveStartPostId))
            : null;

        return Boolean(archiveStartPost && post.date <= archiveStartPost.date);
    }

    return {
        loadSiteData,
        getPostSeriesIds,
        getPostTitle,
        getPostSubtitle,
        getPostLanguage,
        getPostLanguageNotice,
        getArchivedTagSet,
        createArchiveSlug,
        getBlogHomeUrl,
        getTagUrl,
        getPostUrl,
        isFromArchive
    };
});
