// Export once when a source changes. The website itself needs no HTManimL installation.
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import reading from './reading.cjs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { chromium } from 'playwright';
import { transform } from 'esbuild';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const sharp = createRequire(resolve(root, 'blogs/package.json'))('sharp');
const skill = resolve(process.env.HTMANIML_SKILL || resolve(root, '../motion-deck/skills/htmaniml'));
const load = name => import(pathToFileURL(resolve(skill, 'scripts/lib', name + '.mjs')));
const { readDeck } = await load('compile');
const { bundle } = await load('bundle');
const posts = {
    splats: '240805_gs', gwn: '250809_gwn', flow: '250810_flow',
    gemm: '260802_cuda_01_gemm', tomo: '250106_tomography',
    surfel: '240602_2dgs', quad: '260818_quad_remesh', pcg: '261022_pcg_muon'
};
const css = await readFile(resolve(root, 'assets/css/site-theme.css'), 'utf8');
const paper = Array.from(css.matchAll(/--ed-paper:\s*(#[a-f0-9]{6})\b/gi), m => m[1]);
if (paper.length !== 2) throw Error('Expected a light and a dark --ed-paper in site-theme.css');
const sources = (await readdir(here)).filter(f => f.endsWith('.mjs') && Object.hasOwn(posts, f.split(/[.-]/)[0]))
    .map(f => f.slice(0, -4)).sort();
const names = process.argv.slice(2);
const output = resolve(here, 'figures.json');
const figures = names.length ? JSON.parse(await readFile(output, 'utf8')) : {};
const temp = await mkdtemp(resolve(tmpdir(), 'article-figures-'));
const browser = await chromium.launch({args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--disable-gpu-compositing']});
try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, reducedMotion: 'reduce', offline: true });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    for (const name of names.length ? names : sources) {
        if (!sources.includes(name)) throw Error('Unknown illustration ' + name);
        const directory = resolve(root, 'blogs/posts', posts[name.split('-')[0]], 'assets');
        const deck = await readDeck(resolve(here, name + '.mjs'));
        if (deck.scenes.length !== 1 || deck.scenes[0].steps.length < 2) throw Error('Expected one multi-step scene');
        const { mode, pose = 1 } = reading[name];
        const steps = deck.scenes[0].steps;
        if (!steps[pose - 1]) throw Error('Missing pose for ' + name);
        figures[name] = { title: deck.title, mode, pose };
        if (mode === 'auto') figures[name].steps = steps.length;
        if (mode === 'interactive') figures[name].captions = steps.map(step => step.caption);
        const playerDir = mode === 'still' ? temp : directory;
        // Change the palette once for every authored paint, including SVG and TeX cutouts.
        deck.appearance[deck.theme.bg.toLowerCase()] = paper;
        let html = await bundle(deck);
        // In the legacy side-by-side result the white is baked into the PNG.
        // Blend only its clipped view against the page, preserving the original file.
        if (name === 'gwn-voxels') {
            html = html.replace('</style>', `
                #stage { background:var(--paper) }
                html[data-theme="dark"] #stage > svg { mix-blend-mode:screen }
                html[data-theme="dark"] #stage image { filter:invert(1) hue-rotate(180deg) brightness(1.35) }
                html[data-theme="light"] #stage > svg { mix-blend-mode:multiply }
            </style>`);
        }
        const js = html.match(/<script>([\s\S]*?)<\/script>/);
        if (!js || html.split('<script>').length !== 2) throw Error('Unexpected HTManimL script layout');
        const { code } = await transform(js[1], { minify: true, target: 'es2020' });
        await writeFile(resolve(playerDir, name + '-player.js'), code);
        const file = resolve(playerDir, name + '.html');
        await writeFile(file, html.replace(js[0], '<script src="./' + name + '-player.js"></script>')
            .replace('<head>', '<head>\n<meta name="robots" content="noindex">'));
        const shots = [];
        for (const lang of ['en', 'ko']) {
            for (const theme of ['light', 'dark']) {
                await page.goto(pathToFileURL(file).href + '?lang=' + lang + '&theme=' + theme + '#scene=1&step=' + pose);
                await page.evaluate(async pose => {
                    await window.motionDeckReady;
                    if (!window.motionDeck) throw Error('Player unavailable');
                    if (window.motionDeck.stepIndex !== pose - 1) throw Error('Wrong article pose');
                    document.getElementById('navigation').style.display = 'none';
                    dispatchEvent(new Event('resize'));
                    await document.fonts.ready;
                    await Promise.all([...document.querySelectorAll('svg image[href]')].map(el => {
                        const img = new Image();
                        img.src = el.href.baseVal;
                        return img.decode();
                    }));
                }, pose);
                if (errors.length) throw Error(name + ': ' + errors.join('\n'));
                const image = await page.locator('#stage').screenshot();
                const options = deck.images?.length ? { quality: 88 } : { lossless: true, effort: 2 };
                shots.push(sharp(image).webp(options).toFile(resolve(directory, name + '-' + lang + '-' + theme + '.webp')));
            }
        }
        await Promise.all(shots);
        console.log(name, deck.scenes[0].steps.length, 'steps, EN + KO, light + dark');
    }
    await writeFile(output, JSON.stringify(figures, null, 2) + '\n');
} finally {
    await rm(temp, { recursive: true, force: true });
    await browser.close();
}
