(function(root, factory) {
    const client = typeof module === 'object' && module.exports ? require('./site-data-client') : root.siteDataClient;
    const api = factory(client);
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    }
    if (root) {
        root.blogSearch = api;
    }
})(typeof globalThis !== 'undefined' ? globalThis : this, function(client) {
    function normalize(value) {
        return String(value || '').normalize('NFC').toLowerCase().replace(/\s+/g, ' ').trim();
    }

    // Each group is one search concept. Keep technical spellings literal unless
    // explicitly listed here, and never use translated terms to widen an AND to OR.
    const variants = new Map();
    for (const group of [
        ['metric', 'metrics', '지표', '메트릭'],
        ['quantitative', '정량'],
        ['evaluation', 'evaluate', '평가'],
        ['generation', 'generative', '생성'],
        ['model', 'models', '모델'],
        ['training', '학습'],
        ['inference', '추론'],
        ['optimization', 'optimizing', '최적화'],
        ['rendering', '렌더링'],
        ['mesh', 'meshes', '메시', '메쉬'],
        ['quad', '쿼드', '사각형'],
        ['remesh', 'remeshing', '리메싱', '리메쉬'],
        ['pointcloud', 'point cloud', 'point clouds', '점군', '포인트클라우드', '포인트 클라우드'],
        ['sdf', 'signed distance field', '부호 거리 함수'],
        ['gemm', 'matrix multiplication', '행렬곱', '행렬 곱셈'],
        ['3dgs', '3d gaussian splatting', '3d 가우시안 스플래팅'],
        ['gaussian splatting', '가우시안 스플래팅'],
        ['ulip2', 'ulip-2', 'ulip 2'],
        ['dinov2', 'dino-v2', 'dino v2'],
        ['varco3d', 'varco 3d']
    ]) {
        group.forEach(word => variants.set(word, group));
    }

    function escapePattern(word) {
        return word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }

    // Recognize multi-word aliases before splitting a query into individual words.
    const phrases = [...variants.keys()].filter(word => word.includes(' '))
        .sort((a, b) => b.length - a.length).map(escapePattern);
    const tokenPattern = new RegExp('(?:' + phrases.join('|') + ')(?![a-z0-9])|'
        + /[\p{L}\p{N}]+(?:[._-][\p{L}\p{N}]+)*[+#]*/.source, 'gu');

    function getQueryTerms(query) {
        const text = normalize(query)
            .replace(/(3d)(?=생성|모델|메시|메쉬)/g, '$1 ')
            .replace(/(생성|모델|정량|평가)(?=모델|정량|평가|지표|메트릭)/g, '$1 ');
        return [...new Set(text.match(tokenPattern) || [])];
    }

    function termPattern(term) {
        const forms = variants.get(term) || [term];
        return [...forms].sort((a, b) => b.length - a.length).map((word) => {
            const literal = escapePattern(word);
            // Don't match 'metric' in 'geometric', or 'DiT' in 'condition'.
            // A Korean particle immediately after an English name is valid.
            if (/^[a-z0-9]/.test(word) && (variants.has(word) || word === 'dit')) {
                return '(?<![a-z0-9])' + literal + '(?![a-z0-9])';
            }
            return literal;
        }).join('|');
    }

    function findMatches(text, terms) {
        if (!terms.length) {
            return [];
        }
        const pattern = [...terms].sort((a, b) => b.length - a.length).map(termPattern).join('|');
        return [...String(text).matchAll(new RegExp(pattern, 'giu'))].map((match) => {
            const word = normalize(match[0]);
            return { start: match.index, end: match.index + match[0].length, term: variants.get(word)?.[0] || word };
        });
    }

    function splitHighlights(text, query) {
        const source = String(text || '');
        const parts = [];
        let cursor = 0;
        findMatches(source, getQueryTerms(query)).forEach((match) => {
            if (match.start > cursor) {
                parts.push({ text: source.slice(cursor, match.start), match: false });
            }
            parts.push({ text: source.slice(match.start, match.end), match: true });
            cursor = match.end;
        });
        if (cursor < source.length) {
            parts.push({ text: source.slice(cursor), match: false });
        }
        return parts;
    }

    function getSearchExcerpt(text, terms, maxLength = 180) {
        const source = String(text || '');
        const matches = findMatches(source, terms);
        let best = null;
        matches.forEach((match, index) => {
            const paragraphStart = source.lastIndexOf('\n', match.start) + 1;
            const nextBreak = source.indexOf('\n', match.end);
            const paragraphEnd = nextBreak < 0 ? source.length : nextBreak;
            const windowEnd = Math.min(paragraphEnd, match.start + maxLength);
            const found = new Set();
            let lastMatchEnd = match.end;
            for (let cursor = index; cursor < matches.length && matches[cursor].end <= windowEnd; cursor += 1) {
                if (!found.has(matches[cursor].term)) {
                    found.add(matches[cursor].term);
                    lastMatchEnd = matches[cursor].end;
                }
            }
            let start = Math.max(paragraphStart, match.start - Math.floor(maxLength / 3), lastMatchEnd - maxLength);
            const end = Math.min(paragraphEnd, start + maxLength);
            start = Math.max(paragraphStart, Math.min(start, end - maxLength));
            if (!best || found.size > best.coverage) {
                best = { start, end, paragraphStart, paragraphEnd, firstMatchStart: match.start, lastMatchEnd, coverage: found.size };
            }
        });
        if (!best) {
            return '';
        }
        let { start, end } = best;
        if (start > best.paragraphStart) {
            const boundary = source.indexOf(' ', start);
            if (boundary >= 0 && boundary < start + 20 && boundary < best.firstMatchStart) {
                start = boundary + 1;
            }
        }
        if (end < best.paragraphEnd) {
            const boundary = source.lastIndexOf(' ', end);
            if (boundary > end - 20 && boundary >= best.lastMatchEnd) {
                end = boundary;
            }
        }
        return `${start > best.paragraphStart ? '…' : ''}${source.slice(start, end).trim()}${end < best.paragraphEnd ? '…' : ''}`;
    }

    function searchPosts(siteData, index, query, language) {
        const terms = getQueryTerms(query);
        if (!terms.length) {
            return [];
        }
        const phrase = normalize(query);
        const matchers = terms.map(term => new RegExp(termPattern(term), 'iu'));
        const results = [];
        siteData.posts.forEach((post) => {
            const contentLanguage = client.getPostLanguage(post, language);
            const seriesName = (id) => siteData.series?.[id]?.[language] || siteData.series?.[id]?.eng || id || '';
            const primarySeries = normalize(seriesName(post.series));
            const topics = [...(post.tags || []), ...client.getPostSeriesIds(post).map(seriesName)].map(normalize);
            const titles = [post['title_' + language], post['title_' + contentLanguage]].map(normalize);
            const description = post['seoDescription_' + contentLanguage] || '';
            const summaries = [
                post['subtitle_' + language], post['subtitle_' + contentLanguage],
                post['seoTitle_' + contentLanguage] || post.seoTitle, description
            ].map(normalize);
            // Discover translations through their metadata, but only quote and
            // search the body the reader can open in the selected language.
            const translations = post.languages.filter(lang => lang !== contentLanguage)
                .flatMap(lang => ['title_', 'subtitle_', 'seoTitle_', 'seoDescription_'].map(key => post[key + lang] || ''));
            const body = index.posts[post.id]?.[contentLanguage] || '';
            const fields = [translations, summaries, topics, titles];
            const levels = matchers.map((pattern) => fields.findLastIndex(values => values.some(value => pattern.test(value))));
            if (!matchers.every((pattern, i) => levels[i] >= 0 || pattern.test(body))) {
                return;
            }
            const score = [
                Math.min(...levels),
                Number(titles.includes(phrase)),
                Number(titles.some((title) => title.includes(phrase))),
                levels.filter(level => level === 3).length,
                Number(topics.includes(phrase)),
                matchers.filter(pattern => pattern.test(primarySeries)).length,
                levels.filter(level => level >= 1).length,
                terms.filter(term => [...titles, ...topics, ...summaries].some(value => value.includes(term))).length
            ];
            const limit = contentLanguage === 'kor' ? 110 : 180;
            const excerpt = description && matchers.every(pattern => pattern.test(description))
                ? getSearchExcerpt(description, terms, limit)
                : getSearchExcerpt(body, terms, limit);
            results.push({ post, excerpt, score });
        });
        return results.sort((a, b) => {
            for (let i = 0; i < a.score.length; i += 1) {
                if (a.score[i] !== b.score[i]) {
                    return b.score[i] - a.score[i];
                }
            }
            return b.post.date.localeCompare(a.post.date) || a.post.id.localeCompare(b.post.id);
        });
    }

    return { getQueryTerms, getSearchExcerpt, splitHighlights, searchPosts };
});
