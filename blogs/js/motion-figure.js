// Most illustrations need only a themed still. Only mount a runtime when
// a diagram actually plays, or when a reader asks for a specific step.
(() => {
    const theme = () => document.documentElement.dataset.theme || 'light';

    function loadDeck(figure, url, ready, failure) {
        const frame = document.createElement('iframe');
        frame.title = figure.getAttribute('aria-label');
        frame.tabIndex = -1;
        frame.setAttribute('aria-hidden', 'true');
        frame.hidden = true;
        figure.setAttribute('aria-busy', 'true');
        frame.addEventListener('load', async () => {
            try {
                const player = frame.contentWindow;
                await player.motionDeckReady;
                const deck = player.motionDeck;
                if (!deck) throw new Error('No figure runtime');
                player.document.getElementById('navigation').style.display = 'none';
                deck.setTheme(theme(), false);
                document.addEventListener('site:theme-change', () => deck.setTheme(theme(), false));
                frame.hidden = false;
                player.dispatchEvent(new player.Event('resize'));
                ready(deck);
            } catch {
                frame.remove();
                failure();
            } finally {
                figure.removeAttribute('aria-busy');
            }
        }, { once: true });
        url.searchParams.set('theme', theme());
        frame.src = url.href;
        figure.querySelector('.motion-stage').append(frame);
    }

    function mountOnce(figure, tr) {
        const button = figure.querySelector('.motion-once');
        const stage = figure.querySelector('.motion-stage');
        const reduced = matchMedia('(prefers-reduced-motion: reduce)');
        const last = Number(figure.dataset.steps) - 1;
        let visible = false, playing = false, ended = false, loading = false;
        let automatic = !reduced.matches && !navigator.connection?.saveData;
        let deck, timer, raf;

        function showState(value) {
            playing = value;
            button.classList.toggle('playing', playing);
            button.classList.toggle('ended', ended);
            const label = playing ? tr('Pause', '일시 정지') :
                ended ? tr('Replay', '다시 재생') : tr('Play', '재생');
            button.title = label;
            button.setAttribute('aria-label', label);
        }
        function pause() {
            clearTimeout(timer);
            cancelAnimationFrame(raf);
            deck?.pause();
            showState(false);
        }
        function finish() {
            ended = true;
            automatic = false;
            showState(false);
        }
        function failed() {
            loading = false;
            automatic = false;
            showState(false);
        }
        function watch() {
            if (deck.running) raf = requestAnimationFrame(watch);
            else if (deck.stepIndex >= last) finish();
            else timer = setTimeout(advance, 650);
        }
        function advance() {
            if (!playing) return;
            if (!deck.paused) deck.go(0, deck.stepIndex + 1, 0);
            deck.resume();
            watch();
        }
        function play() {
            clearTimeout(timer);
            if (playing) return;
            if (ended) {
                deck.go(0, 0);
                ended = false;
            }
            showState(true);
            if (deck) advance();
            else if (!loading) {
                loading = true;
                loadDeck(figure, new URL(figure.dataset.deck, location.href), runtime => {
                    loading = false;
                    deck = runtime;
                    advance();
                }, failed);
            }
        }
        button.hidden = false;
        showState(false);
        button.addEventListener('click', () => {
            automatic = false;
            if (playing) pause();
            else play();
        });
        function visibility() {
            if (!visible || document.hidden) {
                if (playing) automatic = true;
                pause();
            } else if (automatic && !playing) {
                clearTimeout(timer);
                timer = setTimeout(play, 380);
            }
        }
        reduced.addEventListener('change', () => {
            if (reduced.matches) { automatic = false; pause(); }
        });
        document.addEventListener('visibilitychange', visibility);
        if ('IntersectionObserver' in window) {
            new IntersectionObserver(([entry]) => {
                visible = entry.intersectionRatio >= 0.45;
                visibility();
            }, { threshold: [0, 0.45] }).observe(stage);
        }
    }

    function mountInteractive(figure, tr) {
        const find = selector => figure.querySelector(selector);
        const surface = find('.motion-surface');
        const play = find('.motion-play');
        const next = find('.motion-next');
        const prev = find('.motion-prev');
        const seek = find('input');
        const count = find('.motion-count');
        const caption = find('.motion-status');
        const open = find('.motion-open');
        const url = new URL(open.href);
        const captions = JSON.parse(figure.dataset.captions);
        const last = captions.length - 1;
        let deck, pending, loading, raf, timer, continuous = false;
        let position = 0, active = -1;

        function syncTheme() {
            url.searchParams.set('theme', theme());
            open.href = url.href;
        }
        function update(positionNow) {
            position = positionNow;
            // Reveal a result once the corresponding drawing has landed.
            const stop = deck?.running ? active : Math.floor(position);
            const playing = continuous || Boolean(deck?.running);
            const label = playing ? tr('Pause', '일시 정지') :
                position >= last ? tr('Replay', '다시 재생') : tr('Play', '재생');
            if (play.querySelector('span').textContent !== label) {
                play.querySelector('span').textContent = label;
            }
            play.classList.toggle('playing', playing);
            surface.setAttribute('aria-label', playing || position >= last ? label : next.getAttribute('aria-label'));
            prev.disabled = position <= 0;
            next.disabled = position >= last;
            seek.value = Math.round(position * 1000);
            seek.style.setProperty('--played', (100 * position / last) + '%');
            if (active !== stop) {
                active = stop;
                count.textContent = (stop + 1) + ' / ' + captions.length;
                caption.classList.add('visually-hidden');
                caption.textContent = captions[stop];
                seek.setAttribute('aria-valuetext', count.textContent + ' · ' + captions[stop]);
                url.hash = 'scene=1&step=' + (stop + 1);
                open.href = url.href;
            }
        }
        function pause() {
            continuous = false;
            clearTimeout(timer);
            cancelAnimationFrame(raf);
            deck?.pause();
            update(position);
        }
        function observe() {
            if (deck.running) raf = requestAnimationFrame(observe);
            else if (continuous && deck.stepIndex < last) {
                // Give readers time to inspect the landed drawing and its caption.
                timer = setTimeout(() => { deck.next(); observe(); }, 2100);
            } else continuous = false;
            update(Math.max(0, deck.stepIndex - 1 + deck.progress));
        }
        function activate(action) {
            if (deck) return action();
            pending = action;
            if (loading) return;
            loading = true;
            loadDeck(figure, url, runtime => {
                loading = false;
                deck = runtime;
                pending?.();
                pending = null;
            }, () => {
                loading = false;
                pending = null;
                caption.classList.remove('visually-hidden');
                caption.textContent = tr('Unable to load the animation. Try again or open it in a new tab.',
                    '애니메이션을 불러오지 못했습니다. 다시 시도하거나 새 탭에서 열어 보세요.');
                active = -1;
            });
        }
        function toggle() {
            if (continuous || deck?.running) return pause();
            activate(() => {
                if (position >= last) deck.go(0, 0);
                continuous = true;
                deck.next();
                observe();
            });
        }
        function advance(direction) {
            pause();
            activate(() => {
                if (direction > 0) deck.next();
                else deck.prev();
                observe();
            });
        }
        function seekTo(value) {
            pause();
            activate(() => {
                const step = Math.ceil(value);
                deck.go(0, step, 1 - (step - value));
                update(value);
            });
        }
        play.addEventListener('click', toggle);
        prev.addEventListener('click', () => advance(-1));
        next.addEventListener('click', () => advance(1));
        surface.addEventListener('click', () => {
            if (continuous || deck?.running || position === last) toggle();
            else advance(1);
        });
        seek.addEventListener('input', () => seekTo(Number(seek.value) / 1000));
        seek.addEventListener('keydown', event => {
            if (!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)) return;
            event.preventDefault();
            const delta = ['ArrowLeft','ArrowDown'].includes(event.key) ? -1 : 1;
            seekTo(Math.max(0, Math.min(last, position + delta * (event.shiftKey ? 1 : 0.05))));
        });
        const suspend = () => {
            pending = null;
            if (deck && (continuous || deck.running)) pause();
        };
        document.addEventListener('site:theme-change', syncTheme);
        document.addEventListener('visibilitychange', () => { if (document.hidden) suspend(); });
        if ('IntersectionObserver' in window) {
            new IntersectionObserver(([entry]) => {
                if (!entry.isIntersecting) suspend();
            }).observe(figure);
        }
        syncTheme();
        update(0);
        figure.querySelectorAll('[hidden]').forEach(control => { control.hidden = false; });
    }

    function mount(figure) {
        const ko = figure.dataset.motionFigure === 'ko';
        const tr = (en, kor) => ko ? kor : en;
        const source = figure.querySelector('source');
        const syncTheme = () => { source.media = theme() === 'dark' ? 'all' : 'not all'; };
        document.addEventListener('site:theme-change', syncTheme);
        syncTheme();
        if (figure.dataset.mode === 'auto') mountOnce(figure, tr);
        if (figure.dataset.mode === 'interactive') mountInteractive(figure, tr);
    }
    document.querySelectorAll('figure[data-motion-figure]').forEach(mount);

    // Fonts and equations can move a deep-linked figure after the browser
    // has positioned the fragment, including links to ordinary images.
    const figure = document.getElementById(location.hash.slice(1));
    if (figure?.matches('.main-content [id^="figure-"]')) {
        const initial = new AbortController();
        for (const type of ['wheel', 'touchstart', 'pointerdown', 'keydown']) {
            window.addEventListener(type, () => initial.abort(), { passive: true, signal: initial.signal });
        }
        window.addEventListener('load', async () => {
            await document.fonts.ready;
            requestAnimationFrame(() => {
                if (!initial.signal.aborted && location.hash === '#' + figure.id) {
                    figure.scrollIntoView({ block: 'center', behavior: 'instant' });
                }
                initial.abort();
            });
        }, { once: true, signal: initial.signal });
    }
})();
