(function() {
    function setupDestinations() {
        const labs = document.querySelector('.blog-labs');
        if (!labs || labs.dataset.initialized === 'true') {
            return;
        }

        document.addEventListener('pointerdown', (event) => {
            if (!labs.contains(event.target)) {
                labs.open = false;
            }
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && labs.open) {
                labs.open = false;
                labs.querySelector('summary').focus();
            }
        });
        labs.addEventListener('focusout', () => {
            requestAnimationFrame(() => {
                if (!labs.contains(document.activeElement)) {
                    labs.open = false;
                }
            });
        });
        window.addEventListener('pageshow', () => { labs.open = false; });
        labs.dataset.initialized = 'true';
    }

    function setupScrollTop() {
        const scrollTop = document.querySelector('.scroll-top');

        if (!scrollTop || scrollTop.dataset.initialized === 'true') {
            return;
        }

        const compactPost = window.matchMedia('(max-width: 767.98px)');
        const onPost = document.body.classList.contains('blog-post-page');
        let previousY = window.scrollY;
        let hideTimer;

        function toggleScrollTop() {
            const y = Math.max(0, window.scrollY);
            const atEnd = y + window.innerHeight >= document.documentElement.scrollHeight - 8;
            const compact = onPost && compactPost.matches;
            const reveal = !compact || atEnd || y < previousY || scrollTop.matches(':focus-visible');
            previousY = y;
            scrollTop.classList.toggle('active', y > 100 && reveal);
            clearTimeout(hideTimer);
            if (compact && !atEnd && reveal) {
                hideTimer = setTimeout(() => {
                    if (!scrollTop.matches(':focus-visible')) scrollTop.classList.remove('active');
                }, 1400);
            }
        }

        scrollTop.addEventListener('click', () => {
            const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
            window.scrollTo({ top: 0, behavior: reduced ? 'instant' : 'smooth' });
        });
        scrollTop.addEventListener('blur', toggleScrollTop);
        window.addEventListener('load', toggleScrollTop);
        window.addEventListener('resize', toggleScrollTop);
        document.addEventListener('scroll', toggleScrollTop, { passive: true });
        toggleScrollTop();
        scrollTop.dataset.initialized = 'true';
    }

    function setupHomeTopbar() {
        const topbar = document.querySelector('.blog-home-topbar');

        if (!topbar || topbar.dataset.initialized === 'true') {
            return;
        }

        const documentRoot = document.documentElement;
        const hero = document.querySelector('.blog-home-hero');

        function updateTopbar() {
            const threshold = hero
                ? Math.max(96, hero.offsetHeight - topbar.offsetHeight)
                : 96;
            const scrolled = window.scrollY > threshold;

            topbar.classList.toggle('is-scrolled', scrolled);
            documentRoot.classList.toggle('blog-topbar-scrolled', scrolled);
        }

        window.addEventListener('load', updateTopbar);
        window.addEventListener('resize', updateTopbar);
        document.addEventListener('scroll', updateTopbar, { passive: true });
        updateTopbar();
        topbar.dataset.initialized = 'true';
    }

    function setupSearchForm(searchForm) {
        const searchInput = searchForm.querySelector('input');

        if (!searchInput || searchForm.dataset.initialized === 'true') {
            return;
        }

        const searchButton = searchForm.querySelector('button[type="submit"]');
        const collapsible = searchForm.hasAttribute('data-collapsible-search');
        const compactQuery = window.matchMedia('(max-width: 767.98px)');

        function setExpanded(expanded) {
            searchForm.classList.toggle('is-expanded', expanded);
            searchButton?.setAttribute('aria-expanded', String(expanded));
        }

        function syncExpandableState() {
            if (!collapsible) {
                return;
            }
            if (!compactQuery.matches) {
                searchForm.classList.remove('is-expanded');
                searchButton?.removeAttribute('aria-expanded');
                return;
            }
            setExpanded(Boolean(searchInput.value.trim()) || document.activeElement === searchInput);
        }

        if (collapsible) {
            searchButton?.addEventListener('click', (event) => {
                if (!compactQuery.matches || searchForm.classList.contains('is-expanded')) {
                    return;
                }
                event.preventDefault();
                setExpanded(true);
                searchInput.focus();
            });

            searchInput.addEventListener('focus', () => {
                if (compactQuery.matches) {
                    setExpanded(true);
                }
            });

            searchInput.addEventListener('keydown', (event) => {
                if (event.key !== 'Escape' || !compactQuery.matches) {
                    return;
                }
                event.preventDefault();
                searchInput.value = '';
                searchInput.blur();
                setExpanded(false);
                searchButton?.focus();
            });

            document.addEventListener('pointerdown', (event) => {
                if (
                    compactQuery.matches
                    && !searchForm.contains(event.target)
                    && !searchInput.value.trim()
                ) {
                    setExpanded(false);
                }
            });

            compactQuery.addEventListener('change', syncExpandableState);
            syncExpandableState();
        }

        searchForm.addEventListener('submit', (event) => {
            event.preventDefault();

            if (collapsible && compactQuery.matches && !searchForm.classList.contains('is-expanded')) {
                setExpanded(true);
                searchInput.focus();
                return;
            }

            const searchTerm = searchInput.value.trim();

            if (searchTerm) {
                const language = document.documentElement.dataset.listingLanguage
                    || (document.documentElement.lang === 'ko' ? 'kor' : 'eng');
                window.location.href = `/blogs/search/?q=${encodeURIComponent(searchTerm)}&lang=${language}`;
            }
        });

        searchForm.dataset.initialized = 'true';
    }

    function initBlogShell() {
        if (document.querySelector('a#lang-toggle-main')) {
            // The requested listing URL always wins over an earlier preference.
            try {
                localStorage.setItem('language', document.documentElement.lang === 'ko' ? 'kor' : 'eng');
            } catch (error) {}
        }
        setupDestinations();
        setupScrollTop();
        setupHomeTopbar();
        document.querySelectorAll('form[data-collapsible-search]').forEach(setupSearchForm);
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initBlogShell, { once: true });
    } else {
        initBlogShell();
    }
})();
