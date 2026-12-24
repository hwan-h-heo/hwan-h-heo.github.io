const path = require('path');
const { copyRecursiveSync } = require('./fs-utils');

const modulesDir = path.join(__dirname, '..', 'node_modules');
const files = new Map([
    ['dompurify/purify.min.js', 'dompurify/dist/purify.min.js'],
    ['dompurify/LICENSE', 'dompurify/LICENSE'],
    ['dompurify/LICENSE-MPL', 'dompurify/LICENSE-MPL'],
    ['katex/katex.min.css', 'katex/dist/katex.min.css'],
    ['katex/katex.min.js', 'katex/dist/katex.min.js'],
    ['katex/contrib/auto-render.min.js', 'katex/dist/contrib/auto-render.min.js'],
    ['katex/LICENSE', 'katex/LICENSE'],
    ['marked/marked.min.js', 'marked/marked.min.js'],
    ['marked/LICENSE.md', 'marked/LICENSE.md'],
    ['prismjs/themes/prism.min.css', 'prismjs/themes/prism.min.css'],
    ['prismjs/plugins/autoloader/prism-autoloader.min.js', 'prismjs/plugins/autoloader/prism-autoloader.min.js'],
    ['prismjs/LICENSE', 'prismjs/LICENSE']
]);

const directories = [
    { url: 'katex/fonts', source: 'katex/dist/fonts', file: /^[\w-]+\.(?:woff2?|ttf)$/ },
    { url: 'prismjs/components', source: 'prismjs/components', file: /^prism-[\w-]+\.min\.js$/ }
];

function resolveBrowserAsset(urlPath) {
    const relative = urlPath.slice('/vendor/'.length);
    const file = files.get(relative);
    if (file) return path.join(modulesDir, file);

    for (const directory of directories) {
        if (relative.startsWith(`${directory.url}/`)) {
            const name = relative.slice(directory.url.length + 1);
            if (directory.file.test(name)) return path.join(modulesDir, directory.source, name);
        }
    }

    return null;
}

function copyBrowserAssets(distDir) {
    const vendorPath = path.join(distDir, 'vendor');
    for (const [url, source] of files) {
        copyRecursiveSync(path.join(modulesDir, source), path.join(vendorPath, url));
    }
    for (const directory of directories) {
        const sourceDir = path.join(modulesDir, directory.source);
        copyRecursiveSync(sourceDir, path.join(vendorPath, directory.url), {
            shouldCopy: (file) => file === sourceDir || directory.file.test(path.relative(sourceDir, file))
        });
    }
}

module.exports = { copyBrowserAssets, resolveBrowserAsset };
