// Prerender the two portfolio states from the original, aligned Explore views.
// Invoked by build-varco3d-showcase.py after it checks the model and license.
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');
const sharp = require('../blogs/node_modules/sharp');

async function renderCover(mesh, texture, ...outputs) {
    const browser = await chromium.launch();
    try {
        const page = await browser.newPage({ viewport: { width: 1290, height: 750 } });
        // Keep the full silhouette aligned. Only the outer studio backdrop
        // fades into the margins of the wider portfolio card.
        await page.setContent(`<!doctype html><style>
            html, body {
                height: 100vh; margin: 0; overflow: hidden;
                background: linear-gradient(#000 0% 12%, #070707 17.5%, #121212 31.7%,
                    #171717 46%, #1d1d1d 67%, #222 99%);
            }
            div { position: absolute; inset: 0; }
            img {
                position: absolute; width: 1090px; left: 87px; top: -188px;
                mask-image: linear-gradient(to right, transparent, #000 11% 89%, transparent);
            }
            div:first-child { clip-path: inset(0 50% 0 0); }
            div:last-child { clip-path: inset(0 0 0 50%); }
        </style><div><img></div><div><img></div>`);
        const states = [[mesh, texture], [texture, mesh]];
        for (const [index, output] of outputs.entries()) {
            await page.evaluate(async urls => {
                await Promise.all(Array.from(document.images, async (image, i) => {
                    image.src = urls[i];
                    await image.decode();
                    if (image.naturalWidth !== 2048 || image.naturalHeight !== 2048) {
                        throw new Error('The Explore render size changed. Check the cover framing.');
                    }
                }));
            }, states[index]);
            await fs.mkdir(path.dirname(output), { recursive: true });
            await sharp(await page.screenshot())
                .webp({ quality: 90, effort: 5 })
                .toFile(output);
        }
    } finally {
        await browser.close();
    }
}

renderCover(...process.argv.slice(2)).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
