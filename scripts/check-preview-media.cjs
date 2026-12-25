const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { loadSiteData } = require('../blogs/lib/site-data');
const { startStaticServer, getLaunchOptions } = require('./check-rendered-site');

async function testPage(browser, base, options, run) {
    const page = await browser.newPage({viewport:{width:1280, height:860}, ...options});
    page.setDefaultTimeout(10000);
    const errors = [], media = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
        const url = new URL(request.url());
        if (/\/(spin\.webp|[^/]+\.(?:mp4|gif))$/i.test(url.pathname)) media.push(url.pathname);
    });
    await page.route('https://**/*', route => route.abort());
    try {
        await run(page, media, base);
        assert.deepEqual(errors, []);
    } finally {
        await page.close();
    }
}

async function enableDataSaver(page) {
    await page.addInitScript(() => Object.defineProperty(navigator.connection, 'saveData', {value:true}));
}

async function checkTurntable(page, requests, base, project) {
    // Start at a short viewport so an offscreen gallery cannot warm its sheet.
    await page.setViewportSize({width: 1280, height: 180});
    await page.goto(base + '/projects/' + project + '/');
    const frame = page.locator('.turntable-frame');
    const current = page.locator('.turntable-models button[aria-pressed=true]');
    const sheet = () => current.evaluate(button => new URL(button.dataset.path + '/spin.webp', location.href).pathname);
    await frame.waitFor();
    assert((await frame.boundingBox()).y > 180);
    assert.deepEqual(requests, []);
    await page.setViewportSize({width:1280, height:860});
    await frame.evaluate(el => el.scrollIntoView({block:'center', behavior:'instant'}));
    const ready = () => page.waitForFunction(() => {
        const spin = document.querySelector('.turntable-spin');
        return spin?.complete && spin.naturalWidth && spin.hidden;
    });
    await ready();
    const first = await sheet();
    assert.deepEqual(requests, [first]);
    const box = await frame.boundingBox();
    await page.mouse.move(box.x + box.width * .4, box.y + box.height * .5);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width * .6, box.y + box.height * .5);
    await frame.locator('.turntable-spin').waitFor({state:'visible'});
    assert.deepEqual(requests, [first], 'First drag should reuse the warmed sheet');
    await page.mouse.up();
    await ready();
    await page.locator('.turntable-models button').nth(1).click();
    await ready();
    assert.deepEqual(requests, [first, await sheet()]);
    await frame.press('ArrowRight');
    await page.waitForFunction(() => document.querySelector('.turntable-still').src.endsWith('/01.webp'));
    await ready();
    console.log('PASS selected model warmup, drag and keyboard', project);
}

async function checkBlog(page, requests, base) {
    await page.goto(base + '/blogs/');
    const covers = page.locator('a:has(img[data-animated-src$=".mp4"])');
    const expected = loadSiteData().posts.filter(post => post.coverVideo && !post.animatedPreview).map(post => post.coverVideo);
    assert.equal(await covers.count(), expected.length);
    const first = covers.first();
    await first.hover();
    await page.mouse.move(1, 1);
    await page.waitForTimeout(300);
    assert.deepEqual(requests, [], 'Crossing a card must keep its still cover');
    for (const cover of await covers.all()) {
        await cover.hover();
        const video = cover.locator('video');
        await video.waitFor({state:'visible'});
        assert(await video.evaluate(el => el.muted && el.playsInline && !el.paused && el.duration > 2 && el.videoWidth <= 640));
        await page.mouse.move(1, 1);
        await video.waitFor({state:'hidden'});
        assert(await video.evaluate(el => el.paused));
    }
    assert.deepEqual(new Set(requests), new Set(expected));
    await first.evaluate(el => el.scrollIntoView({block:'center', behavior:'instant'}));
    await page.keyboard.press('Tab');
    await first.focus();
    await first.locator('video').waitFor({state:'visible'});
    await page.evaluate(() => scrollTo({top:0, behavior:'instant'}));
    await first.locator('video').waitFor({state:'hidden'});
    assert(await first.locator('video').evaluate(el => el.paused));
    await page.goto(base + '/blogs/search/?q=varco3d');
    const result = page.locator('a:has(img[data-animated-src$=".mp4"])').first();
    await result.hover();
    await result.locator('video').waitFor({state:'visible'});
    await page.emulateMedia({reducedMotion:'reduce'});
    await result.locator('video').waitFor({state:'hidden'});
    console.log('PASS silent previews, hover intent, keyboard, offscreen pause and search');
}

async function checkPreferences(page, requests, base, mode) {
    if (mode === 'saveData') await enableDataSaver(page);
    if (mode === 'reduce') await page.emulateMedia({reducedMotion:'reduce'});
    await page.goto(base + '/blogs/');
    const cover = page.locator('a:has(img[data-animated-src$=".mp4"])').first();
    if (mode === 'touch') {
        await cover.tap();
        await page.waitForURL('**/blogs/posts/**');
        assert(!requests.some(path => path.endsWith('/cover-preview.mp4')));
        return;
    }
    await cover.hover();
    await page.waitForTimeout(350);
    assert.deepEqual(requests, []);
    await page.goto(base + '/projects/varco3d/');
    const frame = page.locator('.turntable-frame');
    await frame.scrollIntoViewIfNeeded();
    await page.waitForTimeout(350);
    assert.deepEqual(requests, []);
    await frame.press('ArrowRight');
    await page.waitForFunction(() => document.querySelector('.turntable-still').src.endsWith('/01.webp'));
    assert.equal(requests.length, 1, 'Explicit rotation should still work');
    console.log('PASS no background previews with', mode);
}

async function checkMissing(page, requests, base) {
    const response = await page.goto(base + '/blogs/posts/does-not-exist/');
    assert.equal(response.status(), 404);
    assert.equal(await page.locator('meta[name=robots]').getAttribute('content'), 'noindex');
    assert.deepEqual(await page.locator('nav a').evaluateAll(links => links.map(el => el.getAttribute('href'))),
        ['/', '/#portfolio', '/blogs/']);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert(await page.evaluate(() => !!getComputedStyle(document.body).getPropertyValue('--ed-paper')));
    await page.locator('nav a[href="/#portfolio"]').click();
    await page.waitForURL(base + '/#portfolio');
    await page.locator('#portfolio h2').waitFor();
    console.log('PASS nested 404, theme and recovery links');
}

(async () => {
    const {server, baseUrl} = await startStaticServer();
    const browser = await chromium.launch(getLaunchOptions());
    try {
        for (const project of ['varco3d', 'capa']) {
            await testPage(browser, baseUrl, {}, (...args) => checkTurntable(...args, project));
        }
        await testPage(browser, baseUrl, {}, checkBlog);
        for (const mode of ['saveData', 'reduce', 'touch']) {
            await testPage(browser, baseUrl, {hasTouch: mode === 'touch'}, (...args) => checkPreferences(...args, mode));
        }
        for (const javaScriptEnabled of [true, false]) {
            await testPage(browser, baseUrl, {javaScriptEnabled, viewport:{width:360, height:800}}, checkMissing);
        }
    } finally {
        await browser.close();
        await new Promise(resolve => server.close(resolve));
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
