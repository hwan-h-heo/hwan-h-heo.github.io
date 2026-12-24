const http = require('http');
const fs = require('fs');
const path = require('path');
const { normalizeMathMarkdown } = require('./js/markdown-with-math');
const { resolveBrowserAsset } = require('./lib/browser-assets');

const {
    POST_CATEGORIES,
    POST_LANGUAGES,
    POST_STATUSES,
    loadRawSiteData,
    validateSiteData,
    writeSiteData
} = require('./lib/site-data');

const PORT = 3030;
const HOST = '127.0.0.1';
const allowedHosts = new Set([`${HOST}:${PORT}`, `localhost:${PORT}`]);
const ROOT_DIR = __dirname;
const SITE_ROOT_DIR = path.join(ROOT_DIR, '..');
const POSTS_DIR = path.join(ROOT_DIR, 'posts');
const DRAFTS_DIR = path.join(ROOT_DIR, 'editor', 'drafts');
const DRAFT_ASSETS_DIR = path.join(ROOT_DIR, 'editor', 'draft-assets');
const POST_ID_PATTERN = /^\d{6}_[A-Za-z0-9_]+$/;
const CONTENT_DELIMITER = '--- 여기부터 실제 콘텐츠 ---';
const MAX_JSON_BYTES = 2 * 1024 * 1024;
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
const MAX_MULTIPART_BYTES = MAX_IMAGE_BYTES + 64 * 1024;
const draftImageExtensions = /\.(?:gif|jpe?g|png|webp)$/i;

const mimeTypes = {
    '.html': 'text/html',
    '.js': 'text/javascript',
    '.css': 'text/css',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.avif': 'image/avif',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.md': 'text/markdown',
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
    '.ttf': 'font/ttf'
};

ensureDirSync(DRAFTS_DIR);
ensureDirSync(DRAFT_ASSETS_DIR);

function ensureDirSync(dirPath) {
    if (!fs.existsSync(dirPath)) {
        fs.mkdirSync(dirPath, { recursive: true });
    }
}

function sendJson(res, statusCode, payload) {
    res.writeHead(statusCode, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(payload));
}

function serveStaticFile(filePath, req, res) {
    const ext = path.extname(filePath).toLowerCase();
    const contentType = mimeTypes[ext] || 'application/octet-stream';
    if (req.method === 'HEAD') {
        res.writeHead(200, { 'Content-Type': contentType, 'Content-Length': fs.statSync(filePath).size });
        res.end();
        return;
    }

    fs.readFile(filePath, (err, data) => {
        if (err) {
            sendJson(res, 404, { error: 'File not found' });
            return;
        }

        res.writeHead(200, { 'Content-Type': contentType });
        res.end(data);
    });
}

function resolveInside(baseDir, targetPath) {
    const resolvedPath = path.resolve(baseDir, targetPath);
    const resolvedBase = path.resolve(baseDir);
    if (resolvedPath !== resolvedBase && !resolvedPath.startsWith(`${resolvedBase}${path.sep}`)) {
        throw new Error('Invalid path');
    }
    if (fs.realpathSync(resolvedBase) !== resolvedBase) {
        throw new Error('Invalid path');
    }
    let current = resolvedBase;
    for (const segment of path.relative(resolvedBase, resolvedPath).split(path.sep).filter(Boolean)) {
        current = path.join(current, segment);
        if (fs.lstatSync(current, { throwIfNoEntry: false })?.isSymbolicLink()) {
            throw new Error('Invalid path');
        }
    }
    return resolvedPath;
}

function sanitizeFileName(fileName, defaultExtension = '') {
    const normalized = path.basename(String(fileName || '').trim());
    if (!normalized || normalized === '.' || normalized === '..') {
        throw new Error('Invalid file name');
    }
    return defaultExtension && !normalized.endsWith(defaultExtension)
        ? `${normalized}${defaultExtension}`
        : normalized;
}

function requestError(statusCode, message) {
    return Object.assign(new Error(message), { statusCode });
}

async function readRequestBody(req, limit) {
    if (Number(req.headers['content-length']) > limit) {
        throw requestError(413, 'Request body is too large');
    }
    const chunks = [];
    let bytes = 0;
    for await (const chunk of req.iterator({ destroyOnReturn: false })) {
        bytes += chunk.length;
        if (bytes > limit) {
            throw requestError(413, 'Request body is too large');
        }
        chunks.push(chunk);
    }
    return Buffer.concat(chunks, bytes);
}

async function parseJsonBody(req) {
    if (!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type'] || '')) {
        throw requestError(415, 'Expected application/json');
    }
    const body = await readRequestBody(req, MAX_JSON_BYTES);
    try {
        const payload = JSON.parse(body.toString('utf8'));
        if (payload === null || Array.isArray(payload) || typeof payload !== 'object') {
            throw new Error('Expected an object');
        }
        return payload;
    } catch {
        throw requestError(400, 'Invalid JSON object');
    }
}

function isDraftImage(filename, data) {
    switch (path.extname(filename).toLowerCase()) {
        case '.png': return data.subarray(0, 8).equals(Buffer.from('89504e470d0a1a0a', 'hex'));
        case '.jpg':
        case '.jpeg': return data.subarray(0, 3).equals(Buffer.from('ffd8ff', 'hex'));
        case '.gif': return /^GIF8[79]a$/.test(data.toString('latin1', 0, 6));
        case '.webp': return data.toString('latin1', 0, 4) === 'RIFF' && data.toString('latin1', 8, 12) === 'WEBP';
        default: return false;
    }
}

function writeNewImage(filePath, data) {
    const descriptor = fs.openSync(filePath, 'wx');
    try {
        try {
            fs.writeFileSync(descriptor, data);
        } finally {
            fs.closeSync(descriptor);
        }
    } catch (error) {
        fs.unlinkSync(filePath);
        throw error;
    }
}

function isValidIsoDate(value) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) {
        return false;
    }

    const date = new Date(`${value}T00:00:00Z`);
    return !Number.isNaN(date.getTime()) && date.toISOString().startsWith(value);
}

function sortPostsByDate(posts) {
    return [...posts].sort((a, b) => new Date(b.date) - new Date(a.date));
}

function stripLegacyContentPreamble(content) {
    const text = typeof content === 'string' ? content : '';
    const parts = text.split(CONTENT_DELIMITER);
    return parts.length > 1 ? parts.slice(1).join(CONTENT_DELIMITER).trim() : text;
}

function buildBootstrapPayload() {
    const rawSiteData = loadRawSiteData();
    validateSiteData(rawSiteData);

    const featuredMap = new Map(
        (rawSiteData.featuredPortfolioPosts || []).map((item, index) => [item.id, { ...item, order: index }])
    );

    return {
        categories: POST_CATEGORIES,
        languages: POST_LANGUAGES,
        statuses: POST_STATUSES,
        blogHome: { ...rawSiteData.blogHome },
        series: rawSiteData.series,
        featuredPortfolioPosts: rawSiteData.featuredPortfolioPosts || [],
        posts: sortPostsByDate(rawSiteData.posts).map((post) => ({
            id: post.id,
            title_eng: post.title_eng,
            title_kor: post.title_kor || '',
            subtitle_eng: post.subtitle_eng || '',
            subtitle_kor: post.subtitle_kor || '',
            tags: Array.isArray(post.tags) ? post.tags : [],
            cover: post.cover || '',
            status: post.status || 'published',
            updated: post.updated || post.date,
            slug: post.slug || '',
            date: post.date,
            category: post.category,
            series: post.series,
            languages: post.languages,
            featured: featuredMap.has(post.id)
        }))
    };
}

function saveBlogHomeSettings(payload) {
    const rawSiteData = loadRawSiteData();
    validateSiteData(rawSiteData);

    const featuredPostId = String(payload?.featuredPostId || '').trim();
    const featuredPost = rawSiteData.posts.find((post) => post.id === featuredPostId);
    const errors = [];

    if (!featuredPostId) {
        errors.push('Select a featured post for the blog home.');
    } else if (!featuredPost) {
        errors.push(`Post "${featuredPostId}" does not exist.`);
    } else {
        if ((featuredPost.status || 'published') !== 'published') {
            errors.push('The blog home featured post must be published.');
        }
        if (featuredPost.category !== 'post') {
            errors.push('The blog home featured post must use the post category.');
        }
    }

    if (errors.length > 0) {
        const validationError = new Error(errors.join('\n'));
        validationError.validationErrors = errors;
        throw validationError;
    }

    const nextSiteData = {
        ...rawSiteData,
        blogHome: {
            ...rawSiteData.blogHome,
            featuredPostId
        }
    };
    writeSiteData(nextSiteData);

    return { ...nextSiteData.blogHome };
}

function readPostBundle(postId) {
    const rawSiteData = loadRawSiteData();
    validateSiteData(rawSiteData);

    const post = rawSiteData.posts.find((item) => item.id === postId);
    if (!post) {
        return null;
    }

    const contents = {};
    POST_LANGUAGES.forEach((language) => {
        const filePath = resolveInside(POSTS_DIR, path.join(postId, `content-${language}.md`));
        if (fs.existsSync(filePath)) {
            contents[language] = stripLegacyContentPreamble(fs.readFileSync(filePath, 'utf8'));
        }
    });

    const featured = (rawSiteData.featuredPortfolioPosts || []).find((item) => item.id === postId) || null;
    const featuredOrder = featured
        ? (rawSiteData.featuredPortfolioPosts || []).findIndex((item) => item.id === postId)
        : null;

    return {
        post,
        featured: featured ? { ...featured, order: featuredOrder } : null,
        contents
    };
}

function sanitizePostInput(rawSiteData, payload) {
    const mode = payload.mode === 'update' ? 'update' : 'create';
    const errors = [];

    const originalId = String(payload.originalId || '').trim();
    const post = payload.post && typeof payload.post === 'object' ? payload.post : {};
    const contentsInput = payload.contents && typeof payload.contents === 'object' ? payload.contents : {};
    const featuredInput = payload.featured && typeof payload.featured === 'object' ? payload.featured : {};

    const sanitizedPost = {
        id: String(post.id || '').trim(),
        title_eng: String(post.title_eng || '').trim(),
        date: String(post.date || '').trim(),
        category: String(post.category || '').trim(),
        series: String(post.series || '').trim(),
        languages: Array.isArray(post.languages)
            ? [...new Set(post.languages.map((lang) => String(lang || '').trim()).filter(Boolean))]
            : []
    };

    const titleKor = String(post.title_kor || '').trim();
    const subtitleEng = String(post.subtitle_eng || '').trim();
    const subtitleKor = String(post.subtitle_kor || '').trim();
    const cover = String(post.cover || '').trim();
    const status = String(post.status || '').trim();
    const updated = String(post.updated || '').trim();
    const slug = String(post.slug || '').trim();
    if (titleKor) {
        sanitizedPost.title_kor = titleKor;
    }
    if (subtitleEng) {
        sanitizedPost.subtitle_eng = subtitleEng;
    }
    if (subtitleKor) {
        sanitizedPost.subtitle_kor = subtitleKor;
    }
    if (cover) {
        sanitizedPost.cover = cover;
    }
    if (status) {
        sanitizedPost.status = status;
    }
    if (updated) {
        sanitizedPost.updated = updated;
    }
    if (slug) {
        sanitizedPost.slug = slug;
    }
    if (Array.isArray(post.tags)) {
        sanitizedPost.tags = [...new Set(post.tags.map((tag) => String(tag || '').trim()).filter(Boolean))];
    }

    const existingPost = rawSiteData.posts.find((item) => item.id === sanitizedPost.id) || null;
    const originalPost = rawSiteData.posts.find((item) => item.id === originalId) || null;

    if (!sanitizedPost.id) {
        errors.push('Post ID is required.');
    } else if (!POST_ID_PATTERN.test(sanitizedPost.id)) {
        errors.push('Post ID must match YYMMDD_slug and use only letters, numbers, and underscores.');
    }

    if (!sanitizedPost.title_eng) {
        errors.push('English title is required.');
    }

    if (!isValidIsoDate(sanitizedPost.date)) {
        errors.push('Date must be a valid YYYY-MM-DD string.');
    }

    if (sanitizedPost.updated && !isValidIsoDate(sanitizedPost.updated)) {
        errors.push('Updated date must be a valid YYYY-MM-DD string.');
    }

    if (sanitizedPost.updated && sanitizedPost.date && sanitizedPost.updated < sanitizedPost.date) {
        errors.push('Updated date cannot precede the published date.');
    }

    if (sanitizedPost.slug && !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(sanitizedPost.slug)) {
        errors.push('Slug must use lowercase words separated by hyphens.');
    }

    if (sanitizedPost.status && !POST_STATUSES.includes(sanitizedPost.status)) {
        errors.push(`Status must be one of: ${POST_STATUSES.join(', ')}.`);
    }

    if ((sanitizedPost.status || originalPost?.status || 'published') !== 'draft') {
        if (!(sanitizedPost.slug || originalPost?.slug)) {
            errors.push('Published and unlisted posts require a stable slug.');
        }
        if (!(sanitizedPost.subtitle_eng || originalPost?.subtitle_eng)) {
            errors.push('Published and unlisted posts require an English subtitle.');
        }
        if (
            sanitizedPost.languages.includes('kor')
            && !(sanitizedPost.subtitle_kor || originalPost?.subtitle_kor)
        ) {
            errors.push('Published and unlisted Korean posts require a Korean subtitle.');
        }
        if (!(sanitizedPost.cover || originalPost?.cover) || (sanitizedPost.cover || originalPost?.cover) === '/assets/blog_bg.jpeg') {
            errors.push('Published and unlisted posts require a post-specific cover image.');
        }
        if ((sanitizedPost.tags || originalPost?.tags || []).length === 0) {
            errors.push('Published and unlisted posts require at least one tag.');
        }
    }

    if (!POST_CATEGORIES.includes(sanitizedPost.category)) {
        errors.push(`Category must be one of: ${POST_CATEGORIES.join(', ')}.`);
    }

    if (!rawSiteData.series[sanitizedPost.series]) {
        errors.push('Series must be one of the configured site-data series.');
    }

    if (sanitizedPost.languages.length === 0) {
        errors.push('At least one language must be selected.');
    }

    sanitizedPost.languages.forEach((language) => {
        if (!POST_LANGUAGES.includes(language)) {
            errors.push(`Unsupported language "${language}".`);
        }
    });

    if (!sanitizedPost.languages.includes('eng')) {
        errors.push('English content is required for every post.');
    }

    if (sanitizedPost.languages.includes('kor') && !sanitizedPost.title_kor) {
        errors.push('Korean title is required when Korean content is enabled.');
    }

    const contentKeys = Object.keys(contentsInput);
    contentKeys.forEach((language) => {
        if (!sanitizedPost.languages.includes(language)) {
            errors.push(`Content for "${language}" was provided but that language is not selected.`);
        }
    });

    const sanitizedContents = {};
    sanitizedPost.languages.forEach((language) => {
        if (typeof contentsInput[language] !== 'string') {
            errors.push(`Content for "${language}" is required.`);
            return;
        }
        sanitizedContents[language] = normalizeMathMarkdown(
            stripLegacyContentPreamble(contentsInput[language])
        );
    });

    const featured = {
        enabled: Boolean(featuredInput.enabled),
        teaserImage: String(featuredInput.teaserImage || '').trim(),
        teaserAlt: String(featuredInput.teaserAlt || '').trim()
    };

    if (featured.enabled) {
        if (!featured.teaserImage) {
            errors.push('Teaser image is required when the post is featured on the portfolio.');
        }

        const requestedOrder = Number.parseInt(featuredInput.order, 10);
        featured.order = Number.isInteger(requestedOrder) ? requestedOrder : rawSiteData.featuredPortfolioPosts.length;
    }

    if (mode === 'create') {
        if (existingPost) {
            errors.push(`Post ID "${sanitizedPost.id}" already exists.`);
        }

        const postDir = path.join(POSTS_DIR, sanitizedPost.id);
        if (fs.existsSync(postDir)) {
            errors.push(`Post directory "${sanitizedPost.id}" already exists on disk.`);
        }
    }

    if (mode === 'update') {
        if (!originalId) {
            errors.push('originalId is required for updates.');
        } else if (!originalPost) {
            errors.push(`Existing post "${originalId}" was not found.`);
        } else if (originalId !== sanitizedPost.id) {
            errors.push('Renaming an existing post ID is not supported.');
        }

        if (originalPost) {
            originalPost.languages.forEach((language) => {
                if (!sanitizedPost.languages.includes(language)) {
                    errors.push(`Removing existing language "${language}" is not supported in the editor yet.`);
                }
            });
        }
    }

    if (errors.length > 0) {
        const validationError = new Error(errors.join('\n'));
        validationError.validationErrors = errors;
        throw validationError;
    }

    return {
        mode,
        originalId,
        existingPost,
        originalPost,
        post: sanitizedPost,
        contents: sanitizedContents,
        featured
    };
}

function buildNextSiteData(rawSiteData, sanitizedPayload) {
    const nextSiteData = {
        ...rawSiteData,
        posts: [...rawSiteData.posts],
        featuredPortfolioPosts: [...(rawSiteData.featuredPortfolioPosts || [])]
    };

    const nextPost = sanitizedPayload.originalPost
        ? { ...sanitizedPayload.originalPost, ...sanitizedPayload.post }
        : { ...sanitizedPayload.post };
    const existingIndex = nextSiteData.posts.findIndex((item) => item.id === nextPost.id);
    if (existingIndex >= 0) {
        nextSiteData.posts[existingIndex] = nextPost;
    } else {
        nextSiteData.posts.push(nextPost);
    }

    nextSiteData.posts = sortPostsByDate(nextSiteData.posts);

    nextSiteData.featuredPortfolioPosts = nextSiteData.featuredPortfolioPosts.filter((item) => item.id !== nextPost.id);
    if (sanitizedPayload.featured.enabled) {
        const nextFeaturedItem = {
            id: nextPost.id,
            teaserImage: sanitizedPayload.featured.teaserImage,
            teaserAlt: sanitizedPayload.featured.teaserAlt
        };

        const insertIndex = Math.max(
            0,
            Math.min(sanitizedPayload.featured.order, nextSiteData.featuredPortfolioPosts.length)
        );
        nextSiteData.featuredPortfolioPosts.splice(insertIndex, 0, nextFeaturedItem);
    }

    validateSiteData(nextSiteData);
    return nextSiteData;
}

function migrateDraftAssets(content, postId, migrationState) {
    const assetPattern = /\.\/draft-assets\/([^\s)]+)/g;
    const assetNames = [...content.matchAll(assetPattern)].map((match) => match[1]);
    if (assetNames.length === 0) {
        return { content, migrated: [] };
    }

    const postDir = resolveInside(POSTS_DIR, postId);
    const postAssetsDir = path.join(postDir, 'assets');
    ensureDirSync(postAssetsDir);

    const migrated = [];
    let updatedContent = content;

    [...new Set(assetNames)].forEach((assetName) => {
        const sourcePath = resolveInside(DRAFT_ASSETS_DIR, assetName);
        if (!fs.existsSync(sourcePath)) {
            throw new Error(`Draft asset "${assetName}" was not found. Re-upload the image and try again.`);
        }

        const destinationPath = resolveInside(postAssetsDir, assetName);
        if (!migrationState.copiedAssets.has(assetName)) {
            if (fs.statSync(sourcePath).size > MAX_IMAGE_BYTES) {
                throw new Error(`Draft asset "${assetName}" is too large.`);
            }
            const image = fs.readFileSync(sourcePath);
            if (!isDraftImage(assetName, image)) {
                throw new Error(`Draft asset "${assetName}" is not a supported raster image.`);
            }
            if (fs.existsSync(destinationPath)) {
                if (fs.statSync(destinationPath).size !== image.length || !fs.readFileSync(destinationPath).equals(image)) {
                    throw new Error(`A different post asset already uses the name "${assetName}".`);
                }
            } else {
                writeNewImage(destinationPath, image);
                migrationState.createdAssets.push(destinationPath);
            }
            migrationState.copiedAssets.add(assetName);
        }

        const sourceReference = `./draft-assets/${assetName}`;
        const targetReference = `./assets/${assetName}`;
        updatedContent = updatedContent.split(sourceReference).join(targetReference);
        migrated.push(assetName);
    });

    return { content: updatedContent, migrated };
}

function savePostBundle(payload) {
    const rawSiteData = loadRawSiteData();
    validateSiteData(rawSiteData);

    const sanitizedPayload = sanitizePostInput(rawSiteData, payload);
    const nextSiteData = buildNextSiteData(rawSiteData, sanitizedPayload);
    const postDir = resolveInside(POSTS_DIR, sanitizedPayload.post.id);

    ensureDirSync(postDir);

    const migrationState = {
        copiedAssets: new Set(),
        createdAssets: [],
        fileBackups: []
    };

    try {
        const savedFiles = [];
        sanitizedPayload.post.languages.forEach((language) => {
            const filePath = resolveInside(postDir, `content-${language}.md`);
            const previousContent = fs.existsSync(filePath) ? fs.readFileSync(filePath, 'utf8') : null;
            migrationState.fileBackups.push({ filePath, previousContent });

            const { content, migrated } = migrateDraftAssets(
                sanitizedPayload.contents[language],
                sanitizedPayload.post.id,
                migrationState
            );

            fs.writeFileSync(filePath, content, 'utf8');
            savedFiles.push({
                language,
                path: filePath,
                assetsMigrated: migrated.length
            });
        });

        writeSiteData(nextSiteData);

        return {
            mode: sanitizedPayload.mode,
            postId: sanitizedPayload.post.id,
            savedFiles,
            featured: sanitizedPayload.featured.enabled,
            featuredOrder: sanitizedPayload.featured.enabled ? sanitizedPayload.featured.order : null
        };
    } catch (error) {
        migrationState.fileBackups.reverse().forEach(({ filePath, previousContent }) => {
            if (previousContent === null) {
                if (fs.existsSync(filePath)) {
                    fs.unlinkSync(filePath);
                }
                return;
            }

            fs.writeFileSync(filePath, previousContent, 'utf8');
        });

        migrationState.createdAssets.reverse().forEach((assetPath) => {
            if (fs.existsSync(assetPath)) {
                fs.unlinkSync(assetPath);
            }
        });

        throw error;
    }
}

function handleDraftList(req, res) {
    fs.readdir(DRAFTS_DIR, (err, files) => {
        if (err) {
            sendJson(res, 500, { error: 'Failed to read drafts' });
            return;
        }

        const drafts = files.filter((fileName) => fileName.endsWith('.md')).sort();
        sendJson(res, 200, { drafts });
    });
}

function handleDraftRead(pathname, res) {
    try {
        const draftName = sanitizeFileName(decodeURIComponent(pathname.substring('/api/draft/'.length)), '.md');
        const draftPath = resolveInside(DRAFTS_DIR, draftName);
        const content = fs.readFileSync(draftPath, 'utf8');
        sendJson(res, 200, { content });
    } catch (error) {
        sendJson(res, 404, { error: 'Draft not found' });
    }
}

function handleDraftSave(body, res) {
    try {
        const fileName = sanitizeFileName(body.filename, '.md');
        const content = typeof body.content === 'string' ? body.content : '';
        const draftPath = resolveInside(DRAFTS_DIR, fileName);

        fs.writeFileSync(draftPath, content, 'utf8');
        sendJson(res, 200, { success: true, filename: fileName });
    } catch (error) {
        sendJson(res, 400, { error: error.message || 'Failed to save draft' });
    }
}

function handleDraftDelete(pathname, res) {
    try {
        const draftName = sanitizeFileName(decodeURIComponent(pathname.substring('/api/draft/'.length)), '.md');
        const draftPath = resolveInside(DRAFTS_DIR, draftName);
        fs.unlinkSync(draftPath);
        sendJson(res, 200, { success: true });
    } catch (error) {
        sendJson(res, 404, { error: 'Draft not found' });
    }
}

async function handleUploadImage(req, res) {
    const contentType = req.headers['content-type'] || '';
    if (!/^multipart\/form-data\s*;/i.test(contentType)) {
        throw requestError(415, 'Expected a multipart image upload');
    }
    const body = await readRequestBody(req, MAX_MULTIPART_BYTES);
    let form;
    try {
        form = await new Response(body, { headers: { 'Content-Type': contentType } }).formData();
    } catch {
        throw requestError(400, 'Invalid multipart data');
    }
    const files = form.getAll('image');
    const image = files[0];
    if (files.length !== 1 || !(image instanceof File) || !/^[a-z\d][\w.-]*$/i.test(image.name)) {
        throw requestError(400, 'Expected one image with a valid filename');
    }
    if (image.size > MAX_IMAGE_BYTES) {
        throw requestError(413, 'Image exceeds the 20 MiB limit');
    }
    const data = Buffer.from(await image.arrayBuffer());
    if (!isDraftImage(image.name, data)) {
        throw requestError(415, 'Expected a PNG, JPEG, GIF, or WebP image');
    }
    const targetPath = resolveInside(DRAFT_ASSETS_DIR, image.name);
    try {
        writeNewImage(targetPath, data);
    } catch (error) {
        if (error.code === 'EEXIST') throw requestError(409, 'An image with that name already exists');
        throw error;
    }
    sendJson(res, 200, {
        success: true,
        filename: image.name,
        serverPath: `/editor/draft-assets/${image.name}`,
        relativePath: `./draft-assets/${image.name}`
    });
}

function handleLegacySinglePostSave(body, res) {
    try {
        const payload = {
            mode: 'create',
            post: {
                id: body.postId,
                title_eng: body.postId,
                date: new Date().toISOString().slice(0, 10),
                category: 'post',
                series: Object.keys(loadRawSiteData().series)[0],
                languages: [body.language]
            },
            contents: {
                [body.language]: body.content
            },
            featured: {
                enabled: false
            }
        };

        savePostBundle(payload);
        sendJson(res, 200, { success: true });
    } catch (error) {
        sendJson(res, 400, {
            error: error.validationErrors ? error.validationErrors.join(' ') : error.message
        });
    }
}

function resolveStaticPath(pathname) {
    const decoded = decodeURIComponent(pathname);
    if (decoded.includes('\\') || decoded.split('/').some((part) => part.startsWith('.'))) {
        return null;
    }
    if (decoded.startsWith('/vendor/')) {
        return resolveBrowserAsset(decoded);
    }
    if (decoded === '/' || decoded === '/editor' || decoded === '/editor/') {
        return resolveInside(ROOT_DIR, 'editor/index.html');
    }
    const relativePath = decoded.replace(/^\/+/, '');
    if (/^editor\/(?:index\.html|edit\.html|editor\.css|editor\.js)$/.test(relativePath)) {
        return resolveInside(ROOT_DIR, relativePath);
    }
    if (/^editor\/draft-assets\/[^/]+$/.test(relativePath) && draftImageExtensions.test(relativePath)) {
        return resolveInside(DRAFT_ASSETS_DIR, path.basename(relativePath));
    }
    if (relativePath.startsWith('assets/') || relativePath === 'css/sidebar-nav.css' || /^projects\/[\w-]+\/assets\//.test(relativePath)) {
        return resolveInside(SITE_ROOT_DIR, relativePath);
    }
    if (/^(?:css\/[^/]+\.css|js\/[^/]+\.js|posts\/\d{6}_[A-Za-z0-9_]+\/assets\/.+)$/.test(relativePath)) {
        return resolveInside(ROOT_DIR, relativePath);
    }
    return null;
}

const server = http.createServer({ requestTimeout: 30_000 }, async (req, res) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'DENY');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    const host = req.headers.host;
    if (!allowedHosts.has(host)) {
        sendJson(res, 403, { error: 'The editor is available on the loopback interface only' });
        return;
    }
    const expectedOrigin = `http://${host}`;
    let pathname;
    try {
        const requestUrl = new URL(req.url, expectedOrigin);
        if (!req.url.startsWith('/') || requestUrl.origin !== expectedOrigin) {
            throw new Error('Invalid request URL');
        }
        pathname = requestUrl.pathname;
    } catch {
        sendJson(res, 400, { error: 'Invalid request URL' });
        return;
    }

    if (pathname.startsWith('/api/')) {
        res.setHeader('Cache-Control', 'no-store');
        const origin = req.headers.origin;
        const fetchSite = req.headers['sec-fetch-site'];
        const browserRequestsFromAnotherSite = fetchSite === 'cross-site' || fetchSite === 'same-site';
        const readOnly = req.method === 'GET' || req.method === 'HEAD';
        if (browserRequestsFromAnotherSite || (origin !== expectedOrigin && (!readOnly || origin))) {
            sendJson(res, 403, { error: 'Editor API requests must come from the editor origin' });
            return;
        }
        try {
            if (pathname === '/api/editor-bootstrap' && req.method === 'GET') {
                sendJson(res, 200, buildBootstrapPayload());
                return;
            }

            if (pathname === '/api/blog-home' && req.method === 'POST') {
                const body = await parseJsonBody(req);
                const blogHome = saveBlogHomeSettings(body);
                sendJson(res, 200, { success: true, blogHome });
                return;
            }

            if (pathname === '/api/drafts' && req.method === 'GET') {
                handleDraftList(req, res);
                return;
            }

            if (pathname.startsWith('/api/draft/') && req.method === 'GET') {
                handleDraftRead(pathname, res);
                return;
            }

            if (pathname === '/api/draft' && req.method === 'POST') {
                handleDraftSave(await parseJsonBody(req), res);
                return;
            }

            if (pathname.startsWith('/api/draft/') && req.method === 'DELETE') {
                handleDraftDelete(pathname, res);
                return;
            }

            if (pathname === '/api/upload-image' && req.method === 'POST') {
                await handleUploadImage(req, res);
                return;
            }

            if (pathname.startsWith('/api/post-bundle/') && req.method === 'GET') {
                const postId = decodeURIComponent(pathname.substring('/api/post-bundle/'.length));
                const bundle = readPostBundle(postId);
                if (!bundle) {
                    sendJson(res, 404, { error: 'Post not found' });
                    return;
                }
                sendJson(res, 200, bundle);
                return;
            }

            if (pathname === '/api/post-bundle' && req.method === 'POST') {
                const body = await parseJsonBody(req);
                const result = savePostBundle(body);
                sendJson(res, 200, { success: true, ...result });
                return;
            }

            if (pathname.startsWith('/api/post/') && req.method === 'GET') {
                const parts = pathname.substring('/api/post/'.length).split('/');
                if (parts.length !== 2) {
                    sendJson(res, 400, { error: 'Invalid path format. Use /api/post/{postId}/{language}' });
                    return;
                }

                const [postId, language] = parts.map(decodeURIComponent);
                if (!POST_ID_PATTERN.test(postId) || !POST_LANGUAGES.includes(language)) {
                    sendJson(res, 400, { error: 'Invalid post ID or language' });
                    return;
                }
                const filePath = resolveInside(POSTS_DIR, path.join(postId, `content-${language}.md`));
                if (!fs.existsSync(filePath)) {
                    sendJson(res, 404, { error: 'Post content not found' });
                    return;
                }
                const content = fs.readFileSync(filePath, 'utf8');
                sendJson(res, 200, { content });
                return;
            }

            if (pathname === '/api/post' && req.method === 'POST') {
                const body = await parseJsonBody(req);
                handleLegacySinglePostSave(body, res);
                return;
            }

            sendJson(res, 404, { error: 'API endpoint not found' });
        } catch (error) {
            const statusCode = error.statusCode || (error.validationErrors ? 400 : 500);
            if (statusCode === 413) res.setHeader('Connection', 'close');
            sendJson(res, statusCode, {
                error: error.message || 'Internal server error',
                details: error.validationErrors || undefined
            });
        }
        return;
    }

    if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.setHeader('Allow', 'GET, HEAD');
        sendJson(res, 405, { error: 'Method not allowed' });
        return;
    }
    try {
        const filePath = resolveStaticPath(pathname);
        if (!filePath || !fs.statSync(filePath, { throwIfNoEntry: false })?.isFile()) {
            sendJson(res, 404, { error: 'File not found' });
            return;
        }
        if (pathname.startsWith('/editor/draft-assets/')) res.setHeader('Cache-Control', 'no-store');
        serveStaticFile(filePath, req, res);
    } catch (error) {
        sendJson(res, 404, { error: 'File not found' });
    }
});

server.listen(PORT, HOST, () => {
    console.log(`Editor server running at http://localhost:${PORT}/`);
    console.log(`Editor UI: http://localhost:${PORT}/editor/`);
    console.log(`Drafts directory: ${DRAFTS_DIR}`);
    console.log(`Posts directory: ${POSTS_DIR}`);
});
