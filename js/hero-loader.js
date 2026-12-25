/* Keep the cover interactive while the sculpture initializes off the UI thread. */
(() => {
    const bundle = document.currentScript.dataset.bundle;
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const fine = matchMedia('(pointer: fine)');
    const capture = new URLSearchParams(location.search).has('capture');
    const directReading = ['portfolio', 'blog', 'about'].includes(location.hash.slice(1));
    let cover, host, motion, worker, update, canvas;
    let active = !directReading, visible = true, intro = !directReading;
    let scheduled = false, loading = false, loaded = false, failed = false;
    let manualPaused = false, projection = [];
    try { manualPaused = localStorage.getItem('portfolio-motion') === 'off'; } catch {}
    let state = {ready:false, settled:true, frames:0, framePending:false, decoding:{phase:'static', progress:1, plays:0}};
    const staticPreferred = () => reduced.matches || !!navigator.connection?.saveData;
    const canStart = () => host && active && visible && !document.hidden && !failed && !manualPaused && !staticPreferred();
    const size = () => ({width:host.clientWidth, height:host.clientHeight, devicePixelRatio});
    const send = (type, value) => update?.({type, value});

    function syncMotion() {
        const paused = manualPaused || staticPreferred();
        motion.hidden = failed || (!state.ready && (!manualPaused || staticPreferred()));
        motion.disabled = staticPreferred();
        motion.textContent = paused ? 'Motion off' : 'Motion on';
        motion.setAttribute('aria-pressed', String(!paused));
    }
    function fail(error) {
        failed = true;
        worker?.terminate();
        update = null;
        cover.classList.add('pbr-static');
        cover.classList.remove('pbr-entering');
        host.replaceChildren();
        syncMotion();
        console.warn('Using the static portfolio cover:', error?.message || error);
    }
    function receive(next) {
        if (failed) return;
        if (next.error) { fail(next.error); return; }
        if (next.layout) projection = next.layout;
        if (next.performancePaused) manualPaused = true;
        if (next.ready && !state.ready) host.classList.add('is-ready');
        if (next.decoding.phase !== state.decoding.phase) {
            cover.classList.toggle('pbr-entering', next.decoding.phase === 'intro');
        }
        const changed = next.ready !== state.ready || next.paused !== state.paused;
        state = next;
        if (changed) syncMotion();
    }
    function start() {
        // Navigation, visibility and motion preferences may change during download.
        if (!canStart() || update || !loaded || !host.clientWidth || !host.clientHeight) return;
        canvas = document.createElement('canvas');
        host.replaceChildren(canvas);
        const options = {size:size(), capture, intro};
        try {
            if (worker) {
                const surface = canvas.transferControlToOffscreen();
                worker.postMessage({type:'init', value:{...options, canvas:surface}}, [surface]);
                update = message => worker.postMessage(message);
            } else {
                update = window.createPortfolioRenderer({...options, canvas}, receive);
            }
        } catch (error) {
            if (worker) loadInline();
            else fail(error);
        }
    }
    function loadedBundle() {
        loaded = true;
        start();
    }
    function loadInline() {
        worker?.terminate();
        worker = update = null;
        loaded = false;
        host.replaceChildren();
        const script = document.createElement('script');
        script.src = bundle;
        script.onload = loadedBundle;
        script.onerror = () => fail('Renderer bundle unavailable');
        document.head.append(script);
    }
    function load() {
        scheduled = false;
        if (!canStart() || loading) return;
        loading = true;
        // Synchronous PNG capture and browsers without worker WebGL share the
        // same bundle. No canvas is transferred until the worker is listening.
        if (!capture && window.Worker && HTMLCanvasElement.prototype.transferControlToOffscreen) {
            try {
                worker = new Worker(bundle, {name:'portfolio-sculpture'});
                worker.onmessage = ({data}) => data.loaded ? loadedBundle() : receive(data);
                worker.onerror = event => {
                    event.preventDefault();
                    if (!state.ready) loadInline();
                    else fail(event.message);
                };
                return;
            } catch { /* Worker blocked or unsupported. */ }
        }
        loadInline();
    }
    function schedule() {
        if (loaded) { start(); return; }
        if (!canStart() || scheduled || loading) return;
        scheduled = true;
        // Let the poster and type paint first. Even worker WebGL initialization
        // can briefly stall the compositor, so skip it on a quick chapter exit.
        // A stalled font request must not hold the sculpture indefinitely.
        const pageLoaded = document.readyState === 'complete' ? Promise.resolve()
            : new Promise(resolve => addEventListener('load', resolve, {once:true}));
        const timeout = setTimeout(load, 1200);
        Promise.all([pageLoaded, document.fonts.ready]).then(() => {
            clearTimeout(timeout);
            if (scheduled) setTimeout(load, 250);
        });
    }
    function preferencesChanged() {
        if (staticPreferred() || manualPaused) intro = false;
        syncMotion();
        send('pause', manualPaused || staticPreferred());
        schedule();
    }
    function visibilityChanged() {
        send('visible', visible && !document.hidden);
        schedule();
    }
    function initialize() {
        if (host) return;
        cover = document.querySelector('.pbr-hero');
        host = cover?.querySelector('.pbr-scene');
        if (!host) return;
        motion = cover.querySelector('.pbr-motion');
        motion.addEventListener('click', () => {
            manualPaused = !manualPaused;
            try { localStorage.setItem('portfolio-motion', manualPaused ? 'off' : 'on'); } catch {}
            preferencesChanged();
        });
        function acceptsPointer(event) {
            return state.ready && active && !manualPaused && !staticPreferred() && fine.matches && event.pointerType !== 'touch';
        }
        cover.addEventListener('pointermove', event => {
            if (!acceptsPointer(event)) return;
            send('pointer', {x:event.clientX / host.clientWidth * 2 - 1, y:1 - event.clientY / host.clientHeight * 2});
        });
        cover.addEventListener('pointerleave', event => {
            if (acceptsPointer(event)) send('pointer', {x:0, y:0});
        });
        new ResizeObserver(() => {
            if (update) send('resize', size());
            else schedule();
        }).observe(host);
        new IntersectionObserver(([entry]) => {
            const next = entry.isIntersecting && entry.intersectionRect.width > 0 && entry.intersectionRect.height > 0;
            if (next === visible) return;
            visible = next;
            visibilityChanged();
        }, {threshold:[0, .01]}).observe(cover);
        reduced.addEventListener('change', preferencesChanged);
        navigator.connection?.addEventListener?.('change', () => {
            if (staticPreferred() !== motion.disabled) preferencesChanged();
        });
        document.addEventListener('visibilitychange', visibilityChanged);
        preferencesChanged();
    }
    window.portfolioHero = {
        setChapterActive(value) {
            active = !!value;
            if (!active) intro = false;
            send('chapter', active);
            schedule();
        },
        state: () => ({...state, engine:'WebGL rasterization', worker:!!worker, failed,
            deferred:!loading && !staticPreferred(), staticPreferred:staticPreferred(), suspended:!active,
            paused:manualPaused || staticPreferred(), framePending:!failed && state.framePending}),
        layout: () => {
            if (!host || failed) return [];
            const {left:x, top:y} = host.getBoundingClientRect();
            return projection.map(p => ({name:p.name, left:p.left+x, right:p.right+x, top:p.top+y, bottom:p.bottom+y}));
        },
        capture: () => state.ready && !failed ? (worker ? canvas.toDataURL('image/png') : send('capture')) : null,
    };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initialize, {once:true});
    else initialize();
    document.addEventListener('portfolio:core-ready', initialize, {once:true});
})();
