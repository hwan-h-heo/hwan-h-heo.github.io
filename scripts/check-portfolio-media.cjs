const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { startStaticServer, getLaunchOptions } = require('./check-rendered-site');

async function checkMedia(browser, base) {
    const page = await browser.newPage({viewport:{width:1440, height:960}});
    const errors = [], requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => requests.push(new URL(request.url()).pathname));
    page.setDefaultTimeout(8000);
    await page.goto(base);
    await page.waitForFunction(() => window.portfolioChapters);
    assert(!requests.some(path => /thumbnails|profile4|_teaser|site-data(?:-client)?\.(?:js|json)|portfolio-(?:blocks|blog-preview)\.js|portfolio\/home.json/.test(path)),
        'The static cover must not fetch chapter media or duplicate data');
    await page.locator('.pbr-actions a[href="#portfolio"]').click();
    const dragon = page.locator('[data-project-id="varco3d"] .portfolio-project-cover-link');
    const texture = dragon.locator('.portfolio-project-cover-image--texture');
    const expectTexture = opacity => page.waitForFunction(value => {
        const image = document.querySelector('[data-project-id="varco3d"] .portfolio-project-cover-image--texture');
        return image.classList.contains('is-ready') && Number(getComputedStyle(image).opacity) === value;
    }, opacity);
    await expectTexture(0);
    assert(!requests.some(path => /deepsfm-cameras|2dgs-viewer-diagnostics/.test(path)));
    const geometry = dragon.locator('.portfolio-project-cover-image--base');
    await expectTexture(1);
    const bounds = await geometry.boundingBox();
    assert.deepEqual(await texture.boundingBox(), bounds);
    assert(await texture.evaluate(image => image.complete && image.naturalWidth > 0));
    await dragon.hover();
    await expectTexture(0);
    assert.deepEqual(await geometry.boundingBox(), bounds);
    await page.mouse.move(1, 1);
    await expectTexture(1);
    assert.deepEqual(await texture.boundingBox(), bounds);
    await page.locator('button[data-portfolio-view="all"]').click();

    const boxes = page.locator('.portfolio-project-cover-link:has(video)');
    assert.equal(await boxes.count(), 2);
    for (const box of await boxes.all()) {
        await box.hover();
        await page.mouse.move(1, 1);
    }
    await page.waitForTimeout(300);
    assert(!requests.some(path => path.endsWith('.mp4')), 'A pointer crossing the covers should not request video');

    for (const [i, box] of (await boxes.all()).entries()) {
        if (i === 0) await box.hover();
        else {
            await page.locator('[data-project-id="deepsfm"] .portfolio-project-title-link').focus();
            await page.keyboard.press('Tab');
            assert(await box.evaluate(link => link.matches(':focus-visible')));
        }
        const video = box.locator('video');
        await video.evaluate(element => {
            if (!element.muted || !element.playsInline || !element.loop) throw Error('Invalid preview settings');
        });
        await page.waitForFunction(index => {
            const video = document.querySelectorAll('.portfolio-project-cover video')[index];
            return video.classList.contains('is-playing') && !video.paused && video.currentTime > 0;
        }, i);
        if (i === 0) await page.mouse.move(1, 1);
        else await page.keyboard.press('Tab');
        assert(await video.evaluate(element => element.paused && !element.classList.contains('is-playing')));
    }
    assert.deepEqual(errors, []);
    await page.close();

    for (const preference of ['reduced', 'saveData', 'touch']) {
        const touch = preference === 'touch';
        const quiet = await browser.newPage({
            viewport:{width:touch ? 390 : 1440, height:920}, isMobile:touch, hasTouch:touch,
            reducedMotion:preference === 'reduced' ? 'reduce' : 'no-preference'
        });
        if (preference === 'saveData') await quiet.addInitScript(() =>
            Object.defineProperty(navigator, 'connection', {value:{saveData:true}}));
        const media = [];
        quiet.on('request', request => {
            if (/_teaser\.mp4|hero-sculpture\.js/.test(request.url())) media.push(request.url());
        });
        await quiet.goto(base + '/#portfolio');
        const still = quiet.locator('[data-project-id="varco3d"] .portfolio-project-cover-image--texture');
        if (preference === 'saveData') {
            assert.equal(await still.getAttribute('src'), null);
        } else {
            await quiet.waitForFunction(() => {
                const image = document.querySelector('.portfolio-project-cover-image--texture.is-ready');
                return image && getComputedStyle(image).opacity === '1';
            });
            if (preference === 'reduced') assert.equal(await still.evaluate(image => getComputedStyle(image).transitionDuration), '0s');
        }
        await quiet.locator('button[data-portfolio-view="all"]').click();
        const link = quiet.locator('[data-project-id="deepsfm"] .portfolio-project-cover-link');
        if (touch) {
            await link.tap();
            await quiet.waitForURL('**/projects/deepsfm/');
        } else await link.hover();
        await quiet.waitForTimeout(350);
        assert.deepEqual(media, [], preference);
        await quiet.close();
    }
    console.log('PASS lazy covers, hover intent, keyboard playback, motion preferences, data saving and touch navigation');
}

(async () => {
    const server = await startStaticServer();
    const browser = await chromium.launch(getLaunchOptions());
    try { await checkMedia(browser, server.baseUrl); }
    finally {
        await browser.close();
        await new Promise(resolve => server.server.close(resolve));
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
