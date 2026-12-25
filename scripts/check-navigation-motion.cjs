const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { startStaticServer, getLaunchOptions } = require('./check-rendered-site');

async function assertPainting(page) {
    // DOMContentLoaded, pageshow and even the new hash can all arrive while
    // Chromium is stuck before first paint. Require actual successive frames.
    await page.evaluate(() => {
        window.paintCheck = false;
        requestAnimationFrame(() => requestAnimationFrame(() => { window.paintCheck = true; }));
    });
    await page.waitForFunction(() => window.paintCheck, null, { polling: 50, timeout: 5000 });
}

async function checkReturn(browser, base, width, cacheEnabled) {
    const page = await browser.newPage({
        viewport: {width, height: 900}, isMobile: width < 900, hasTouch: width < 900,
    });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    try {
        await page.goto(base + '/#portfolio');
        await page.locator('button[data-portfolio-view="all"]').click();
        const link = page.locator('.portfolio-project-title-link[href="projects/capa/"]');
        await link.scrollIntoViewIfNeeded();
        const position = () => page.evaluate(() => editionPreview.state().continuousScroll
            ? scrollY : document.getElementById('portfolio').scrollTop);
        const before = await position();
        await link.click();
        await page.waitForURL('**/projects/capa/');
        await assertPainting(page);
        await page.goBack({waitUntil:'commit'});
        await page.waitForURL('**/#portfolio');
        await assertPainting(page);
        assert.equal(await page.locator('#portfolio').getAttribute('data-portfolio-view'), 'all');
        assert(Math.abs(await position() - before) < 4, 'History must restore the project position');
        await page.locator('.edition-nav a[href="#about"]').click();
        await page.waitForFunction(() => document.body.dataset.chapter === 'about' && location.hash === '#about');
        await assertPainting(page);
        assert.deepEqual(errors, []);
        console.log(`PASS CaPa → Back → About at ${width}px, BFCache ${cacheEnabled ? 'enabled' : 'disabled'}`);
    } finally { await page.close(); }
}

async function checkMobileLinks(browser, base) {
    const page = await browser.newPage({
        viewport:{width:390,height:844}, isMobile:true, hasTouch:true, reducedMotion:'reduce'
    });
    try {
        await page.route('**/*.woff2', async route => {
            await new Promise(resolve => setTimeout(resolve, 200));
            await route.continue();
        });
        for (const id of ['blog', 'about', 'portfolio']) {
            await page.goto('about:blank');
            await page.goto(base + '/#' + id);
            await page.evaluate(() => document.fonts.ready);
            await assertPainting(page);
            const offset = await page.evaluate(id => {
                const chapter = portfolioChapters.state().chapters.find(item => item.id === id);
                return Math.abs(scrollY - chapter.start);
            }, id);
            assert(offset < 2, `Mobile #${id} shifted ${offset}px after the fonts loaded`);
        }
        // A native fragment jump on an already loaded page must align too.
        await page.goto(base + '/#blog');
        await assertPainting(page);
        const blogOffset = await page.evaluate(() =>
            Math.abs(scrollY - portfolioChapters.state().chapters.find(item => item.id === 'blog').start));
        assert(blogOffset < 2, `Native fragment jump missed the Blog heading by ${blogOffset}px`);
        console.log('PASS mobile chapter links with delayed fonts and native fragment jumps');
    } finally { await page.close(); }
}

async function checkBlog(browser, base) {
    const context = await browser.newContext({viewport: {width:1440, height:960}});
    try {
        const page = await context.newPage();
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.goto(base + '/#blog');
        const [blog] = await Promise.all([
            context.waitForEvent('page'),
            page.locator('.portfolio-blog-all-link').click()
        ]);
        await blog.waitForLoadState('domcontentloaded');
        assert.equal(new URL(page.url()).hash, '#blog');
        assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark');
        assert.equal(await blog.evaluate(() => document.documentElement.dataset.theme), 'light');
        await blog.close();
        await page.goto(base + '/blogs/');
        for (const reducedMotion of ['no-preference', 'reduce']) {
            await page.emulateMedia({reducedMotion});
            await page.locator('.blog-feature-copy h2 a').click();
            await page.waitForURL('**/blogs/posts/**');
            await assertPainting(page);
            await page.locator('.post-nav-home').click();
            await page.waitForURL('**/blogs/');
            await assertPainting(page);
        }
        assert.deepEqual(errors, []);
        console.log('PASS independent Blog tab, themes, article navigation and reduced motion');
    } finally { await context.close(); }
}

(async () => {
    const server = await startStaticServer();
    try {
        for (const cacheEnabled of [false, true]) {
            const browser = await chromium.launch({
                ...getLaunchOptions(),
                ...(cacheEnabled ? { ignoreDefaultArgs: ['--disable-back-forward-cache'] } : {})
            });
            try {
                for (const width of [390, 1440]) await checkReturn(browser, server.baseUrl, width, cacheEnabled);
                if (!cacheEnabled) {
                    await checkBlog(browser, server.baseUrl);
                    await checkMobileLinks(browser, server.baseUrl);
                }
            } finally { await browser.close(); }
        }
    } finally { await new Promise(resolve => server.server.close(resolve)); }
})().catch(error => { console.error(error); process.exitCode = 1; });
