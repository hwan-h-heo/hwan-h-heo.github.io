const fs = require('node:fs');
const path = require('node:path');

const MiB = 1024 * 1024;

function mediaLimit(file) {
    if (/\.(?:avif|gif|jpe?g|png|svg|webp)$/i.test(file) || /(?:^|\/)cover-preview\.mp4$/i.test(file)) return 2;
    if (/\.(?:mp4|mov|webm)$/i.test(file)) return 15;
    return null;
}

// Check what is shipped, including generated covers and images referenced from JS.
function warnLargeMedia(root, warn = console.warn) {
    const warnings = [];
    function visit(dir) {
        for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
            const file = path.join(dir, entry.name);
            if (entry.isDirectory()) {
                if (entry.name !== 'vendor') visit(file);
            } else if (entry.isFile()) {
                const relative = path.relative(root, file).split(path.sep).join('/');
                const limit = mediaLimit(relative);
                if (!limit) continue;
                const bytes = fs.statSync(file).size;
                if (bytes > limit * MiB) warnings.push({relative, limit, bytes});
            }
        }
    }
    visit(root);
    warnings.sort((a, b) => b.bytes - a.bytes || a.relative.localeCompare(b.relative));
    if (warnings.length) {
        const reported = process.env.MEDIA_REPORT === 'all' ? warnings : warnings.slice(0, 8);
        warn(`Media size warning for ${warnings.length} files. Showing the largest ${reported.length}. Set MEDIA_REPORT=all for every file.`);
        for (const {relative, limit, bytes} of reported) {
            warn(`  ${relative} (${(bytes / MiB).toFixed(1)} MiB, budget ${limit} MiB)`);
        }
    }
    return warnings;
}

module.exports = { mediaLimit, warnLargeMedia };
