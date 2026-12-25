(function(root, factory) {
    const api = factory();

    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    }

    if (root) {
        root.blogCoverMedia = api;
    }
})(typeof window !== 'undefined' ? window : null, function() {
    const initializedImages = new WeakSet();

    function sanitizeFilePart(value) {
        return String(value || '')
            .trim()
            .replace(/[^A-Za-z0-9_-]+/g, '-')
            .replace(/^-+|-+$/g, '');
    }

    function getBlogCoverPreviewUrl(postOrId, variant = 'cover') {
        if (typeof postOrId === 'object' && postOrId?.coverPreviews?.[variant]) {
            return postOrId.coverPreviews[variant];
        }
        const postId = typeof postOrId === 'object' ? postOrId.id : postOrId;
        const suffix = variant === 'portfolio' ? '-portfolio' : '';
        return `/assets/generated/blog-covers/${sanitizeFilePart(postId)}${suffix}.webp`;
    }

    function isAnimatedCover(source) {
        return /\.(?:gif|mp4)(?:[?#].*)?$/i.test(String(source || ''));
    }

    const active = new Map();
    const reducedMotion = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)');
    const hoverCapable = typeof window !== 'undefined' && window.matchMedia?.('(hover: hover) and (pointer: fine)');
    const observer = typeof IntersectionObserver === 'function' && new IntersectionObserver(entries => {
        for (const entry of entries) {
            if (!entry.isIntersecting) active.get(entry.target)?.();
        }
    });

    function stopAll() {
        for (const stop of active.values()) stop();
    }

    function initializeImage(image) {
        const source = image.dataset.autoplaySrc || image.dataset.animatedSrc;
        if (initializedImages.has(image) || !isAnimatedCover(source)) return;
        initializedImages.add(image);
        const target = image.closest('a') || image;
        const isVideo = /\.mp4(?:[?#].*)?$/i.test(source);
        const allowed = () => !document.hidden && !reducedMotion?.matches && !navigator.connection?.saveData;
        let motion, timer;

        function stop() {
            clearTimeout(timer);
            active.delete(image);
            if (observer) observer.unobserve(image);
            target.classList.remove('is-cover-loading');
            if (!motion) return;
            motion.style.visibility = 'hidden';
            if (isVideo) {
                motion.pause();
                if (motion.readyState) motion.currentTime = 0;
            } else {
                motion.removeAttribute('src');
            }
        }

        function start() {
            if (!image.isConnected || !allowed()) return stop();
            target.classList.add('is-cover-loading');
            if (!motion) {
                motion = document.createElement(isVideo ? 'video' : 'img');
                motion.setAttribute('aria-hidden', 'true');
                motion.style.cssText = 'pointer-events:none;visibility:hidden';
                if (isVideo) {
                    motion.muted = true;
                    motion.loop = true;
                    motion.playsInline = true;
                    motion.preload = 'none';
                } else {
                    motion.alt = '';
                }
                motion.addEventListener(isVideo ? 'playing' : 'load', () => {
                    if (!active.has(image) || !allowed()) return stop();
                    target.classList.remove('is-cover-loading');
                    motion.style.visibility = 'visible';
                });
                motion.addEventListener('error', stop);
                image.after(motion);
            }
            if (!motion.hasAttribute('src')) motion.src = source;
            if (isVideo) motion.play().catch(() => {
                if (motion.paused) stop();
            });
        }

        function schedule() {
            if (!allowed() || active.has(image)) return;
            active.set(image, stop);
            if (observer) observer.observe(image);
            timer = setTimeout(start, 220);
        }

        target.addEventListener('pointerenter', event => {
            if (hoverCapable?.matches && event.pointerType !== 'touch') schedule();
        });
        target.addEventListener('pointerleave', stop);
        target.addEventListener('focusin', event => {
            if (event.target.matches(':focus-visible')) schedule();
        });
        target.addEventListener('focusout', stop);
        if (image.dataset.autoplaySrc && hoverCapable?.matches && observer) {
            const autoplay = new IntersectionObserver(([entry]) => {
                if (entry.isIntersecting) schedule();
                else stop();
            });
            autoplay.observe(image);
        }
    }

    function initializeBlogCoverMedia(container) {
        const rootElement = container && typeof container.querySelectorAll === 'function'
            ? container
            : document;
        rootElement.querySelectorAll('img[data-blog-cover]').forEach(initializeImage);
    }

    if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', () => { if (document.hidden) stopAll(); });
        document.addEventListener('portfolio:chapter-change', stopAll);
        window.addEventListener('pagehide', stopAll);
        reducedMotion?.addEventListener?.('change', stopAll);
        navigator.connection?.addEventListener?.('change', () => { if (navigator.connection.saveData) stopAll(); });
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => {
                initializeBlogCoverMedia(document);
            }, { once: true });
        } else {
            initializeBlogCoverMedia(document);
        }
    }

    return {
        getBlogCoverPreviewUrl,
        initializeBlogCoverMedia,
        isAnimatedCover
    };
});
