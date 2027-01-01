const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { collectMotionAssets } = require('../blogs/lib/motion-figures');

const repoRoot = path.join(__dirname, '..');
const referenceExtensions = /\.(css|html?|js|json|md|txt|xml)$/i;
const ignoredReferenceRoots = [
    'blogs/dist/'
];
const ignoredAssetNames = new Set(['LICENSE.txt']);
const ignoredAssetPatterns = [
    // Offline-only voxelization inputs are intentionally gitignored and never
    // requested by the static site; only their generated hierarchy is public.
    /^assets\/hero\/[^/]+\.glb$/i
];
const retiredStylesheets = [
    'assets/css/main.css',
    'assets/css/project-legacy.css',
    'assets/css/used.css',
    'blogs/css/blog_post_specific.css',
    'blogs/css/used.css',
    'css/blog_style.css',
    'css/styles.css'
];

function normalizePath(filePath) {
    return filePath.split(path.sep).join('/');
}

function listSourceFiles() {
    const output = execFileSync(
        'git',
        ['ls-files', '--cached', '--others', '--exclude-standard'],
        { cwd: repoRoot, encoding: 'utf8' }
    );

    return output
        .split(/\r?\n/)
        .map((filePath) => normalizePath(filePath.trim()))
        .filter(Boolean)
        .filter((filePath) => referenceExtensions.test(filePath))
        .filter((filePath) => !ignoredReferenceRoots.some((root) => filePath.startsWith(root)))
        .filter((filePath) => fs.existsSync(path.join(repoRoot, filePath)));
}

function collectFiles(directory, options = {}, files = []) {
    const { ignoredDirectories = new Set() } = options;
    if (!fs.existsSync(directory)) {
        return files;
    }

    fs.readdirSync(directory, { withFileTypes: true }).forEach((entry) => {
        if (entry.isDirectory() && ignoredDirectories.has(entry.name)) {
            return;
        }

        const filePath = path.join(directory, entry.name);
        if (entry.isDirectory()) {
            collectFiles(filePath, options, files);
        } else if (!ignoredAssetNames.has(entry.name)) {
            files.push(filePath);
        }
    });

    return files;
}

function collectLocalizedAssetFiles(parentDirectory) {
    if (!fs.existsSync(parentDirectory)) {
        return [];
    }

    return fs.readdirSync(parentDirectory, { withFileTypes: true })
        .filter((entry) => entry.isDirectory())
        .flatMap((entry) => collectFiles(path.join(parentDirectory, entry.name, 'assets')));
}

function collectAuditedAssets() {
    return [
        ...collectFiles(path.join(repoRoot, 'assets'), {
            ignoredDirectories: new Set(['css', 'js', 'vendor'])
        }),
        ...collectFiles(path.join(repoRoot, 'blogs', '3DViewer', 'assets')),
        ...collectLocalizedAssetFiles(path.join(repoRoot, 'blogs', 'posts')),
        ...collectLocalizedAssetFiles(path.join(repoRoot, 'projects'))
    ];
}

const sourceFiles = listSourceFiles();
const motionAssets = new Set();
const sourceText = sourceFiles
    .map((filePath) => {
        const source = fs.readFileSync(path.join(repoRoot, filePath), 'utf8');
        collectMotionAssets(filePath, source, motionAssets);
        return source;
    })
    .join('\n');
const errors = [];
// Turntable frame names are constructed at runtime. Check each declared
// sequence in both directions so missing frames and unused renders fail CI.
const turntableAssets = new Set();
for (const source of sourceFiles.filter(file => /^projects\/[^/]+\/project\.json$/.test(file))) {
    const { turntable } = JSON.parse(fs.readFileSync(path.join(repoRoot, source), 'utf8'));
    if (!turntable) continue;
    const { columns, rows, models } = turntable;
    const names = ['thumb', 'spin', ...Array.from({ length: columns * rows }, (_, i) => String(i).padStart(2, '0'))];
    for (const model of models) {
        for (const name of names) {
            const file = path.resolve(repoRoot, path.dirname(source), model.path, name + '.webp');
            turntableAssets.add(file);
            if (!fs.existsSync(file)) errors.push(`Missing turntable asset: ${path.relative(repoRoot, file)}`);
        }
    }
}
const auditedAssets = collectAuditedAssets().filter((filePath) => {
    const relativePath = normalizePath(path.relative(repoRoot, filePath));
    return !ignoredAssetPatterns.some((pattern) => pattern.test(relativePath));
});

auditedAssets.forEach((filePath) => {
    const fileName = path.basename(filePath);
    const referenced = normalizePath(filePath).includes('/assets/turntable/')
        ? turntableAssets.has(filePath)
        : motionAssets.has(filePath) || sourceText.includes(fileName);
    if (!referenced) {
        errors.push(`Unreferenced asset: ${normalizePath(path.relative(repoRoot, filePath))}`);
    }
});

sourceFiles.forEach((filePath) => {
    if (filePath === 'scripts/audit-static-assets.js') {
        return;
    }

    const text = fs.readFileSync(path.join(repoRoot, filePath), 'utf8');
    retiredStylesheets.forEach((stylesheet) => {
        if (text.includes(stylesheet)) {
            errors.push(`Retired stylesheet reference in ${filePath}: ${stylesheet}`);
        }
    });
});

if (errors.length > 0) {
    console.error('Static asset audit failed.');
    errors.sort().forEach((error) => console.error(`- ${error}`));
    process.exit(1);
}

console.log(
    `Static asset audit passed: ${auditedAssets.length} media files, `
    + `${sourceFiles.length} source files checked.`
);
