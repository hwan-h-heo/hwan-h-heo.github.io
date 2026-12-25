(() => {
    'use strict';
    // Without scripting, all comparisons remain visible and demos link to YouTube.
    for (const figure of document.querySelectorAll('.case-switch')) {
        const panels = [...figure.querySelectorAll(':scope > [data-view]')];
        const controls = document.createElement('div');
        controls.className = 'case-options';
        controls.setAttribute('role', 'group');
        controls.setAttribute('aria-label', figure.getAttribute('aria-label'));
        const buttons = panels.map(panel => {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = panel.dataset.view;
            button.addEventListener('click', () => select(panel));
            controls.append(button);
            return button;
        });
        function select(selected) {
            panels.forEach((panel, i) => {
                panel.hidden = panel !== selected;
                buttons[i].setAttribute('aria-pressed', String(!panel.hidden));
                if (panel.hidden) {
                    panel.querySelector('iframe')?.remove();
                    const link = panel.querySelector('.case-demo');
                    if (link) link.hidden = false;
                }
            });
        }
        figure.prepend(controls);
        select(panels[0]);
    }

    for (const link of document.querySelectorAll('.case-demo')) {
        link.addEventListener('click', event => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            const player = document.createElement('iframe');
            const id = new URL(link.href).searchParams.get('v');
            player.src = 'https://www.youtube-nocookie.com/embed/' + encodeURIComponent(id) + '?autoplay=1';
            player.title = link.getAttribute('aria-label');
            player.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
            player.referrerPolicy = 'strict-origin-when-cross-origin';
            link.hidden = true;
            link.after(player);
            player.focus();
        });
    }

    for (const progress of document.querySelectorAll('.pose-progress')) {
        const steps = progress.querySelector('.pose-steps');
        const buttons = steps.querySelectorAll('button');
        steps.hidden = false;
        for (const button of buttons) button.addEventListener('click', () => {
            progress.style.setProperty('--pose-position', button.value + '%');
            buttons.forEach(option => option.setAttribute('aria-pressed', String(button === option)));
        });
    }

    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const videos = [...document.querySelectorAll('.case-study video')];
    const records = videos.map(video => {
        const toggle = video.closest('figure')?.querySelector('.case-media-toggle');
        const record = {video, toggle, visible:false, manualPaused:reduced.matches || !!navigator.connection?.saveData, internalPause:false};
        video.removeAttribute('autoplay');
        if (!toggle) video.controls = true;
        function syncLabel() {
            if (!toggle) return;
            const playing = !video.paused;
            toggle.textContent = playing ? 'Pause' : 'Play';
            toggle.setAttribute('aria-pressed', String(playing));
            toggle.setAttribute('aria-label', `${playing ? 'Pause' : 'Play'} project showcase`);
        }
        record.sync = () => {
            if (record.visible && !document.hidden && !record.manualPaused) {
                video.play().catch(() => {record.manualPaused = true; syncLabel();});
            } else if (!video.paused) {
                record.internalPause = true;
                video.pause();
            }
            syncLabel();
        };
        video.addEventListener('pause', () => {
            if (!record.internalPause) record.manualPaused = true;
            record.internalPause = false; syncLabel();
        });
        video.addEventListener('play', () => {record.manualPaused = false; syncLabel();});
        toggle?.addEventListener('click', () => {record.manualPaused = !video.paused; record.sync();});
        syncLabel();
        return record;
    });
    const observer = new IntersectionObserver(entries => {
        for (const entry of entries) {
            const record = records.find(record => record.video === entry.target);
            record.visible = entry.isIntersecting && entry.intersectionRatio >= .2;
            record.sync();
        }
    }, {threshold:[0,.2]});
    records.forEach(record => observer.observe(record.video));
    document.addEventListener('visibilitychange', () => records.forEach(record => record.sync()));
    addEventListener('pagehide', () => records.forEach(record => {record.visible = false; record.sync();}));
    addEventListener('pageshow', () => records.forEach(record => {
        const rect = record.video.getBoundingClientRect();
        const height = Math.min(rect.bottom,innerHeight) - Math.max(rect.top,0);
        record.visible = rect.width > 0 && height >= rect.height * .2;
        record.sync();
    }));
    reduced.addEventListener('change', () => { if (reduced.matches) records.forEach(record => {record.manualPaused = true; record.sync();}); });

    for (const gallery of document.querySelectorAll('.turntable')) {
        const frame = gallery.querySelector('.turntable-frame');
        const view = gallery.querySelector('.turntable-view');
        const still = gallery.querySelector('.turntable-still');
        const spin = new Image();
        const zoom = gallery.querySelector('.turntable-zoom');
        const hint = gallery.querySelector('.turntable-hint');
        const models = [...gallery.querySelectorAll('.turntable-models button')];
        // Scrub through a single small sheet. Fetch the full-resolution view only at rest.
        const columns = Number(frame.dataset.columns), rows = Number(frame.dataset.rows);
        const count = columns * rows;
        spin.className = 'turntable-spin';
        spin.alt = '';
        spin.style.width = columns * 100 + '%';
        spin.style.height = rows * 100 + '%';
        spin.hidden = true;
        let model = models[0], angle = 0, zoomed = false, x = 50, y = 50;
        let drag, settle;
        const path = () => model.dataset.path + '/' + String(angle).padStart(2, '0') + '.webp';

        function updateLabel() {
            const action = zoomed ? 'pan' : 'rotate';
            frame.setAttribute('aria-label', model.getAttribute('aria-label') + ', ' + (angle * 360 / count) +
                '°. Drag or use arrow keys to ' + action + '. Press Enter to toggle zoom.');
            hint.textContent = 'Drag to ' + action;
        }

        function pan(left, top) {
            x = Math.max(0, Math.min(100, left));
            y = Math.max(0, Math.min(100, top));
            view.style.transformOrigin = x + '% ' + y + '%';
        }

        function setZoom(active, left = 50, top = 50) {
            zoomed = active;
            pan(left, top);
            frame.classList.toggle('is-zoomed', active);
            zoom.setAttribute('aria-pressed', String(active));
            updateLabel();
        }

        function prepareSpin(priority = 'high') {
            spin.fetchPriority = priority;
            if (spin.hasAttribute('src')) return;
            spin.src = model.dataset.path + '/spin.webp';
            view.append(spin);
        }

        // Warm only the selected sheet after its high-resolution poster is visible.
        let visible = false;
        function warmSelected() {
            const connection = navigator.connection;
            if (!visible || document.hidden || reduced.matches || connection?.saveData ||
                ['slow-2g', '2g'].includes(connection?.effectiveType)) return;
            if (still.complete && still.naturalWidth && still.getAttribute('src') === path() && !spin.hasAttribute('src')) {
                prepareSpin('low');
            }
        }

        if ('IntersectionObserver' in window) {
            const visibility = new IntersectionObserver(([entry]) => {
                visible = entry.isIntersecting;
                warmSelected();
            });
            visibility.observe(frame);
            document.addEventListener('visibilitychange', warmSelected);
            reduced.addEventListener('change', warmSelected);
            navigator.connection?.addEventListener?.('change', warmSelected);
        }

        function showAngle(next) {
            angle = ((next % count) + count) % count;
            spin.style.left = -(angle % columns) * 100 + '%';
            spin.style.top = -Math.floor(angle / columns) * 100 + '%';
            spin.hidden = !spin.complete || !spin.naturalWidth || (still.getAttribute('src') === path() && still.complete && !!still.naturalWidth);
            updateLabel();
        }

        function showStill() {
            clearTimeout(settle);
            if (still.getAttribute('src') !== path()) still.src = path();
            if (still.complete && still.naturalWidth) {
                spin.hidden = true;
                warmSelected();
            }
        }

        still.addEventListener('load', () => {
            if (still.getAttribute('src') === path()) {
                spin.hidden = true;
                warmSelected();
            }
        });
        spin.addEventListener('error', () => {
            spin.hidden = true;
            spin.removeAttribute('src');
        });
        spin.addEventListener('load', () => {
            if (spin.getAttribute('src') !== model.dataset.path + '/spin.webp') return;
            showAngle(angle);
            // Decoding a large sprite on the first pointermove causes a visible hitch.
            if (spin.hidden) spin.decode().catch(() => {});
        });
        for (const button of models) button.addEventListener('click', () => {
            if (model !== button) {
                spin.remove();
                spin.removeAttribute('src');
            }
            model = button;
            drag = null;
            angle = 0;
            for (const option of models) option.setAttribute('aria-pressed', String(option === model));
            still.alt = model.dataset.alt;
            spin.hidden = true;
            setZoom(false);
            showStill();
        });

        zoom.addEventListener('click', () => setZoom(!zoomed));
        frame.addEventListener('pointerdown', event => {
            if (!event.isPrimary || event.button !== 0) return;
            clearTimeout(settle);
            frame.setPointerCapture(event.pointerId);
            drag = {id:event.pointerId, startX:event.clientX, startY:event.clientY, angle, x, y};
        });
        // Keep a completed turn or pan from swallowing the next tap as a
        // scroll stop. Leave vertical page scrolling and pinch zoom native.
        frame.addEventListener('touchmove', event => {
            if (!drag || event.touches.length !== 1 || !event.cancelable) return;
            const touch = event.touches[0];
            if (zoomed || Math.abs(touch.clientX - drag.startX) > Math.abs(touch.clientY - drag.startY)) {
                event.preventDefault();
            }
        }, {passive:false});
        frame.addEventListener('pointermove', event => {
            if (drag?.id !== event.pointerId) return;
            const dx = event.clientX - drag.startX, dy = event.clientY - drag.startY;
            if (!drag.moved && Math.hypot(dx, dy) < 4) return;
            if (!zoomed && !drag.moved && Math.abs(dy) > Math.abs(dx)) return;
            drag.moved = true;
            if (zoomed) pan(drag.x - dx * 100 / frame.clientWidth, drag.y - dy * 100 / frame.clientHeight);
            else {
                const steps = Math.round(dx * count / frame.clientWidth);
                if (steps) prepareSpin();
                showAngle(drag.angle - steps);
            }
        });
        function release(event) {
            if (drag?.id !== event.pointerId) return;
            if (!drag.moved && event.type === 'pointerup') {
                const rect = frame.getBoundingClientRect();
                setZoom(!zoomed, (event.clientX - rect.left) * 100 / rect.width, (event.clientY - rect.top) * 100 / rect.height);
            }
            drag = null;
            showStill();
        }
        frame.addEventListener('pointerup', release);
        frame.addEventListener('pointercancel', release);
        frame.addEventListener('lostpointercapture', release);
        frame.addEventListener('keydown', event => {
            if (event.key === 'Enter' || event.key === ' ') setZoom(!zoomed);
            else if (event.key === 'Escape' && zoomed) setZoom(false);
            else if (zoomed && ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) {
                pan(x + (event.key === 'ArrowRight' ? 10 : event.key === 'ArrowLeft' ? -10 : 0),
                    y + (event.key === 'ArrowDown' ? 10 : event.key === 'ArrowUp' ? -10 : 0));
            } else if (!zoomed && ['ArrowLeft', 'ArrowRight', 'Home'].includes(event.key)) {
                prepareSpin();
                showAngle(event.key === 'Home' ? 0 : angle + (event.key === 'ArrowRight' ? 1 : -1));
                clearTimeout(settle);
                settle = setTimeout(showStill, 100);
            } else return;
            event.preventDefault();
        });
        frame.tabIndex = 0;
        frame.setAttribute('role', 'group');
        updateLabel();
        gallery.querySelector('.turntable-controls').hidden = false;
    }

    for (const comparison of document.querySelectorAll('.mesh-comparison')) {
        const controls = comparison.querySelector('.mesh-controls');
        const zoom = controls.querySelector('.mesh-zoom');
        const slider = comparison.querySelector('input[type="range"]');
        const modes = [...controls.querySelectorAll('button[aria-controls]')];
        function selectMode(selected) {
            for (const button of modes) {
                const active = button === selected;
                document.getElementById(button.getAttribute('aria-controls')).hidden = !active;
                button.setAttribute('aria-pressed', String(active));
            }
        }
        function updateSplit() {
            const value = slider.valueAsNumber;
            comparison.style.setProperty('--split', value + '%');
            slider.setAttribute('aria-valuetext', value + '% original, ' + (100 - value) + '% quad remesh');
        }
        slider.addEventListener('input', updateSplit);
        for (const button of modes) button.addEventListener('click', () => selectMode(button));
        zoom.addEventListener('click', () => {
            const magnified = comparison.classList.toggle('is-zoomed');
            zoom.setAttribute('aria-pressed', String(magnified));
        });
        function openLinkedMode() {
            const mode = modes.find(button => '#' + button.getAttribute('aria-controls') === location.hash);
            if (!mode) return;
            selectMode(mode);
            comparison.scrollIntoView({block: 'start'});
        }
        controls.hidden = slider.hidden = false;
        updateSplit();
        addEventListener('hashchange', openLinkedMode);
        openLinkedMode();
    }

    const headings = [...document.querySelectorAll('#overview,#contributions,.case-article h2')];
    const contents = [...document.querySelectorAll('.case-contents a')];
    let queued = false;
    function markSection() {
        queued = false;
        const active = headings.filter(heading => heading.getBoundingClientRect().top <= 175).at(-1) || headings[0];
        for (const link of contents) {
            if (link.hash === '#' + active.id) link.setAttribute('aria-current', 'location');
            else link.removeAttribute('aria-current');
        }
    }
    addEventListener('scroll', () => {if (!queued) {queued = true; requestAnimationFrame(markSection);}}, {passive:true});
    markSection();
})();
