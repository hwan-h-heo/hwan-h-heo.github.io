document.addEventListener('DOMContentLoaded', function() {
    const featureContainer = document.querySelector('#blog-home-feature');
    const languageLink = document.getElementById('lang-toggle-main');
    const alternateHome = languageLink.getAttribute('href');
    const tabControls = Array.from(document.querySelectorAll('[role="tab"][data-tab-target]'));
    let featureFitFrame = 0;

    function fitFeaturedCopy() {
        const card = featureContainer?.querySelector('.blog-feature-card');
        const cover = card?.querySelector('.blog-feature-cover');
        const copyElement = card?.querySelector('.blog-feature-copy');
        const titleElement = copyElement?.querySelector('h2');
        const subtitleElement = copyElement?.querySelector('.blog-feature-subtitle');

        if (!cover || !copyElement || !titleElement || !subtitleElement) {
            return;
        }

        copyElement.classList.remove('is-height-fitted');
        copyElement.style.removeProperty('height');
        titleElement.style.removeProperty('font-size');
        subtitleElement.style.removeProperty('font-size');

        const coverRect = cover.getBoundingClientRect();
        const copyRect = copyElement.getBoundingClientRect();
        if (Math.abs(coverRect.top - copyRect.top) > 2) {
            return;
        }

        const titleBase = Number.parseFloat(getComputedStyle(titleElement).fontSize);
        const subtitleBase = Number.parseFloat(getComputedStyle(subtitleElement).fontSize);
        const titleFloor = titleBase * 0.9;
        const subtitleFloor = subtitleBase * 0.9;
        let titleSize = titleBase;
        let subtitleSize = subtitleBase;

        copyElement.style.height = `${coverRect.height}px`;
        copyElement.classList.add('is-height-fitted');

        while (copyElement.scrollHeight > copyElement.clientHeight + 0.5) {
            let resized = false;
            if (titleSize > titleFloor) {
                titleSize = Math.max(titleFloor, titleSize - 0.25);
                titleElement.style.fontSize = `${titleSize}px`;
                resized = true;
            }
            if (subtitleSize > subtitleFloor) {
                subtitleSize = Math.max(subtitleFloor, subtitleSize - 0.125);
                subtitleElement.style.fontSize = `${subtitleSize}px`;
                resized = true;
            }
            if (!resized) {
                break;
            }
        }
        if (copyElement.scrollHeight > copyElement.clientHeight + 0.5) {
            copyElement.style.removeProperty('height');
            copyElement.classList.remove('is-height-fitted');
        }
    }

    function scheduleFeaturedCopyFit() {
        cancelAnimationFrame(featureFitFrame);
        featureFitFrame = requestAnimationFrame(fitFeaturedCopy);
    }

    function activateTab(control, { focus = false } = {}) {
        if (!control) {
            return;
        }

        tabControls.forEach((tab) => {
            const isActive = tab === control;
            const panel = document.querySelector(tab.dataset.tabTarget);
            tab.classList.toggle('is-active', isActive);
            tab.setAttribute('aria-selected', String(isActive));
            tab.tabIndex = isActive ? 0 : -1;

            if (panel) {
                panel.classList.toggle('is-active', isActive);
                panel.hidden = !isActive;
            }
        });

        const hash = control.dataset.tabTarget === '#series-tab' ? '#series-tab' : '';
        languageLink.href = alternateHome + hash;
        if (location.hash !== hash && (!location.hash || location.hash === '#series-tab')) {
            history.replaceState(history.state, '', location.pathname + location.search + hash);
        }
        if (focus) {
            control.focus();
        }
    }

    tabControls.forEach((control, index) => {
        control.addEventListener('click', () => activateTab(control));
        control.addEventListener('keydown', (event) => {
            let targetIndex = index;

            if (event.key === 'ArrowLeft') {
                targetIndex = (index - 1 + tabControls.length) % tabControls.length;
            } else if (event.key === 'ArrowRight') {
                targetIndex = (index + 1) % tabControls.length;
            } else if (event.key === 'Home') {
                targetIndex = 0;
            } else if (event.key === 'End') {
                targetIndex = tabControls.length - 1;
            } else {
                return;
            }

            event.preventDefault();
            activateTab(tabControls[targetIndex], { focus: true });
        });
    });

    if (window.location.hash === '#series-tab') {
        activateTab(document.getElementById('series-tab-control'));
    }

    scheduleFeaturedCopyFit();
    window.addEventListener('resize', scheduleFeaturedCopyFit, { passive: true });
    document.fonts?.ready.then(scheduleFeaturedCopyFit);
});
