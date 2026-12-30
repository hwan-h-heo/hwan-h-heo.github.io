const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const { JSDOM } = require('jsdom');
const { loadSiteData } = require('../blogs/lib/site-data');
const { listBlogPages, buildSitemapEntries } = require('../blogs/lib/site-routes');
const { renderArchivePage } = require('../blogs/lib/render-archive-page');
const { renderStaticBlogIndex } = require('../blogs/lib/render-blog-index');

const data = loadSiteData();
const listings = listBlogPages(data);

test('the same English and Korean routes reach the home, series and tag renderers and sitemap', () => {
    const entries = new Map(buildSitemapEntries(data).map(entry => [entry.path, entry]));
    for (const [eng, kor] of [
        ['/blogs/', '/blogs/kor/'],
        ['/blogs/series/3d-generation/', '/blogs/series/3d-generation-kor/'],
        ['/blogs/tags/cuda/', '/blogs/tags/cuda-kor/']
    ]) {
        for (const [language, route] of Object.entries({ eng, kor })) {
            const page = listings.find(entry => entry.path === route);
            assert.equal(page.language, language);
            assert.deepEqual(entries.get(route).paths, { eng, kor });
            const template = path.join(__dirname, '..', 'blogs', 'index.html');
            const html = page.archive ? renderArchivePage(page, data)
                : renderStaticBlogIndex(fs.readFileSync(template, 'utf8'), data, page);
            const doc = new JSDOM(html).window.document;
            assert.equal(doc.documentElement.lang, language === 'kor' ? 'ko' : 'en');
            assert.equal(doc.querySelector('a#lang-toggle-main').getAttribute('href'), route === eng ? kor : eng);
            assert.equal(doc.querySelector('script[src*="site-data-client"], [data-archive-kor]'), null);
            if (page.archive) {
                const { seriesId, tag } = page.archive;
                const descriptions = seriesId ? data.series[seriesId].description : data.tagDescriptions[tag];
                assert.equal(doc.querySelector('.blog-editorial-utility-copy p').textContent, descriptions[language]);
                assert.equal(doc.querySelector('meta[name="description"]').content, descriptions[language]);
            } else if (language === 'kor') {
                for (const post of data.posts.filter(post => !post.languages.includes('kor'))) {
                    const card = doc.querySelector(`article[data-post-id="${post.id}"]`);
                    assert.equal(card.querySelector('.post-language-note').textContent, '영문');
                    assert.equal(card.querySelector('h2 a, h3 a').getAttribute('href'), `/blogs/posts/${post.slug}/`);
                }
            }
            doc.defaultView.close();
        }
    }
});

test('a slug ending in -kor cannot overwrite a translated listing', () => {
    const posts = ['example', 'example-kor'].map(series => ({ series, tags: [] }));
    assert.throws(() => listBlogPages({ posts }), /Duplicate blog route: \/blogs\/series\/example-kor\//);
});
