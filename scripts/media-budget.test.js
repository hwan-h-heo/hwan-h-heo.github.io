const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { warnLargeMedia } = require('../blogs/lib/media-budget');

test('warn on oversized shipped media while preserving source files and exact budget boundaries', t => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'media-budget-'));
    t.after(() => fs.rmSync(root, {recursive: true, force: true}));
    const MiB = 1024 * 1024;
    function file(name, bytes) {
        const dest = path.join(root, name);
        fs.mkdirSync(path.dirname(dest), {recursive: true});
        fs.writeFileSync(dest, '');
        fs.truncateSync(dest, bytes);
    }
    file('vendor/demo.gif', 20 * MiB);
    file('posts/article/cover-preview.mp4', 2 * MiB + 1);
    file('posts/article/figure.GIF', 3 * MiB);
    file('cover.webp', 2 * MiB);
    file('clip.webm', 15 * MiB);
    file('demo.mp4', 16 * MiB);
    file('data.bin', 24 * MiB);
    const lines = [];
    const issues = warnLargeMedia(root, message => lines.push(message));
    assert.deepEqual(issues.map(item => item.relative), ['demo.mp4', 'posts/article/figure.GIF', 'posts/article/cover-preview.mp4']);
    assert.match(lines[1], /16.0 MiB, budget 15 MiB/);
    assert.equal(fs.statSync(path.join(root, 'demo.mp4')).size, 16 * MiB);
});
