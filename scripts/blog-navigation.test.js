const test = require('node:test');
const assert = require('node:assert/strict');
const { JSDOM } = require('jsdom');

const { loadSiteData } = require('../blogs/lib/site-data');
const { getPostRoute } = require('../blogs/lib/site-routes');
const { renderChronologicalPostNavigation, renderSeriesNavigation } = require('../blogs/lib/seo-utils');

const data = loadSiteData();
const byDate = [...data.posts].sort((a, b) => b.date.localeCompare(a.date));

function route(entry, language) {
    return getPostRoute(entry, entry.languages.includes(language) ? language : 'eng');
}

test('previous and next span the published archive in both languages, with no wraparound', () => {
    for (const [index, post] of byDate.entries()) {
        for (const language of post.languages) {
            const nav = JSDOM.fragment(renderChronologicalPostNavigation(data, post, language));
            for (const [direction, entry] of [['older', byDate[index + 1]], ['next', byDate[index - 1]]]) {
                const link = nav.querySelector('a.is-' + direction);
                if (!entry) {
                    assert.equal(link, null);
                    continue;
                }
                assert.equal(link.getAttribute('href'), route(entry, language), post.id);
                assert.equal(link.querySelector('time').dateTime, entry.date);
                assert.equal(Boolean(link.querySelector('.post-language-note')), !entry.languages.includes(language));
            }
        }
    }
});

test('series show newest first, preserve installment numbers and mark a single current row', () => {
    const memberships = post => [post.series, ...post.additionalSeries];
    for (const post of byDate) {
        for (const language of post.languages) {
            const nav = JSDOM.fragment(renderSeriesNavigation(data, post, language));
            const groups = [...nav.querySelectorAll('details')];
            const entries = id => byDate.filter(entry => memberships(entry).includes(id));
            const expected = memberships(post).filter(id => entries(id).length > 1);
            assert.deepEqual(groups.map(group => group.dataset.seriesId), expected);
            groups.forEach((group, index) => {
                const members = entries(group.dataset.seriesId);
                assert.equal(group.open, index === 0);
                assert.equal(group.querySelectorAll('[aria-current="page"]').length, 1);
                assert.equal(group.querySelectorAll('li').length, members.length);
                assert.ok(group.querySelector('ol').reversed);
                const row = members.indexOf(post) + 1;
                const position = members.length - row + 1;
                assert.deepEqual([...group.querySelectorAll('.reading-series-index')].map(el => Number(el.textContent)),
                    members.map((_, i) => members.length - i));
                assert.equal(group.querySelector('.reading-series-position').textContent, position + ' / ' + members.length);
                assert.ok(group.querySelector('li:nth-child(' + row + ') > span[aria-current="page"]'));
                assert.deepEqual([...group.querySelectorAll('a')].map(a => a.getAttribute('href')),
                    members.filter(entry => entry !== post).map(entry => route(entry, language)));
            });
        }
    }
});

test('unlisted previews may link to public articles without linking to each other', () => {
    const publicLinks = new Set(byDate.map(entry => route(entry, 'eng')));
    for (const post of data.unlistedPosts) {
        const nav = JSDOM.fragment(renderSeriesNavigation(data, post) + renderChronologicalPostNavigation(data, post));
        assert.ok(nav.querySelector('.post-nav-card'));
        for (const link of nav.querySelectorAll('a')) assert.ok(publicLinks.has(link.getAttribute('href')));
    }
});
