const fs = require('node:fs');
const path = require('node:path');
const { transformSync } = require('esbuild');

// The source preview mounts empty sections in the browser. A generated page
// already has their markup, so it only needs the interaction scripts.
function optimizePortfolioAssets(html, {repoRoot, distDir}) {
    html = html.replace(/<script defer data-source-only src="[^"]+"><\/script>/g, '')
        .replaceAll('data-section-ready="false"', 'data-section-ready="true"');

    // Preserve the template cascade, including the no-script rules. The cover
    // and all three hash destinations must be styled before the first paint.
    html = html.replace(/<link href="(assets\/css\/[\w-]+\.css)" rel="stylesheet">/g, (_, file) => {
        const css = fs.readFileSync(path.join(repoRoot, file), 'utf8');
        const {code} = transformSync(css, {loader:'css', minify:true});
        const absolute = code.replace(/url\((['"]?)(\.\.?\/[^)'"]+)\1\)/g, (match, quote, url) =>
            `url(${quote}${path.posix.resolve('/', path.posix.dirname(file), url)}${quote})`);
        return `<style>${absolute}</style>`;
    });

    for (const [, file] of html.matchAll(/<script\b[^>]*\bsrc="(js\/[\w-]+\.js)"/g)) {
        const source = fs.readFileSync(path.join(repoRoot, file), 'utf8');
        const {code} = transformSync(source, {loader:'js', minify:true, target:'es2020'});
        fs.writeFileSync(path.join(distDir, file), code);
    }
    return html;
}

module.exports = { optimizePortfolioAssets };
