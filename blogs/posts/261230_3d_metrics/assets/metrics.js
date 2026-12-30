(() => {
    'use strict';

    const figure = document.querySelector('.gm-sampling');
    if (!figure) return;
    const ko = document.documentElement.lang === 'ko';
    const base = new URL('.', document.currentScript.src);
    const url = file => new URL(file, base).href;
    const select = figure.querySelector('select');
    const next = figure.querySelector('button');
    const stage = figure.querySelector('.gm-stage');
    const image = stage.querySelector('img');
    const slider = stage.querySelector('input');
    const canvas = stage.querySelector('canvas');
    const context = canvas.getContext('2d');
    const uniScore = figure.querySelector('[data-uni]');
    const ulipScore = figure.querySelector('[data-ulip]');
    const counter = figure.querySelector('[data-draw]');
    const faces = figure.querySelector('[data-faces]');
    const bank = new Map();
    let sample, draw, selected = figure.dataset.initialMesh;

    async function get(file) {
        const response = await fetch(url(file));
        if (!response.ok) throw new Error(file);
        return file.endsWith('.json') ? response.json() : new Uint8Array(await response.arrayBuffer());
    }

    function showDraw(index) {
        const { points, info } = sample;
        draw = index % info.scores.length;
        const stride = 10000 * 3;
        context.clearRect(0, 0, canvas.width, canvas.height);
        context.fillStyle = '#9be0cb';
        // Each entry packs the measured 2D projection into two 12-bit coordinates.
        for (let i = draw * stride; i < (draw + 1) * stride; i += 3) {
            const p = points[i] | (points[i + 1] << 8) | (points[i + 2] << 16);
            const x = (p & 4095) / 4095 * canvas.width;
            const y = (p >> 12) / 4095 * canvas.height;
            context.fillRect(x - 1.4, y - 1.4, 2.8, 2.8);
        }
        const [uni, ulip] = info.scores[draw];
        uniScore.textContent = uni;
        ulipScore.textContent = ulip;
        counter.textContent = `${draw + 1} / ${info.scores.length}`;
    }

    async function setMesh(key, data) {
        select.disabled = next.disabled = true;
        try {
            if (!bank.has(key)) {
                const info = data[key];
                const img = new Image();
                img.src = url(info.image);
                const [points] = await Promise.all([get(info.points), img.decode()]);
                if (points.length !== info.scores.length * 30000) throw new Error(key);
                bank.set(key, { points, img, info });
            }
            sample = bank.get(key);
            selected = key;
            image.src = sample.img.src;
            image.alt = sample.info.name + (ko ? '의 메시와 점 1만 개' : ' mesh and 10,000 surface samples');
            faces.textContent = sample.info.faces.toLocaleString('en-US') + (ko ? '면' : ' faces');
            showDraw(0);
            figure.querySelectorAll('[hidden]').forEach(el => { el.hidden = false; });
        } catch (error) {
            select.value = selected;
            figure.querySelector('[data-error]').textContent = ko ? '표본을 불러오지 못했습니다.' : 'Sample unavailable.';
            console.warn(error);
        } finally {
            select.disabled = next.disabled = false;
        }
    }

    slider.addEventListener('input', () => stage.style.setProperty('--split', slider.value + '%'));
    next.addEventListener('click', () => showDraw(draw + 1));
    get('samples.json').then(data => {
        for (const [key, info] of Object.entries(data)) {
            select.add(new Option(info.name, key, key === selected, key === selected));
        }
        select.addEventListener('change', () => {
            figure.querySelector('[data-error]').textContent = '';
            setMesh(select.value, data);
        });
        return setMesh(selected, data);
    }).catch(error => console.warn(error));

    const patch = document.querySelector('.gm-patch');
    const board = patch.querySelector('.gm-board');
    const outputs = patch.querySelectorAll('output');
    get('vise-patches.json').then(values => {
        const grid = 37, width = 9, height = 4;
        let x, y;
        function move(col, row) {
            x = Math.max(0, Math.min(grid - width, col));
            y = Math.max(0, Math.min(grid - height, row));
            patch.style.setProperty('--gx', x);
            patch.style.setProperty('--gy', y);
            let count = 0, wins = 0, original = 0, reduced = 0;
            for (let j = y; j < y + height; j++) {
                for (let i = x; i < x + width; i++) {
                    const pair = values[j * grid + i];
                    if (!pair) continue;
                    count++;
                    original += pair[0];
                    reduced += pair[1];
                    if (pair[0] > pair[1]) wins++;
                }
            }
            outputs[0].textContent = count ? (original / count).toFixed(4) : '—';
            outputs[1].textContent = count ? (reduced / count).toFixed(4) : '—';
            outputs[2].textContent = count ? `${wins} / ${count}` : '—';
        }
        const reset = () => move(13, 28);
        const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        board.addEventListener('keydown', event => {
            if (!Object.hasOwn(arrows, event.key)) return;
            event.preventDefault();
            const [dx, dy] = arrows[event.key];
            move(x + dx, y + dy);
        });
        board.addEventListener('click', event => {
            const rect = board.getBoundingClientRect();
            move(Math.round((event.clientX - rect.left) / rect.width * grid - width / 2),
                 Math.round((event.clientY - rect.top) / rect.height * grid - height / 2));
        });
        patch.querySelector('button').addEventListener('click', reset);
        board.tabIndex = 0;
        patch.querySelector('.gm-readout').hidden = false;
        reset();
    }).catch(error => console.warn(error));

    const orc = document.querySelector('.gm-orc');
    const renders = {
        0: ['orc-0-0.webp', 'orc-0-1.webp'],
        3: ['orc-3-0.webp', 'orc-3-1.webp']
    };
    const smooth = orc.querySelector('input');
    smooth.checked = false;
    smooth.addEventListener('change', () => {
        orc.querySelectorAll('[data-mesh]').forEach(column => {
            const i = Number(smooth.checked);
            const img = column.querySelector('img');
            img.src = url(renders[column.dataset.mesh][i]);
            const score = column.querySelector('output');
            score.textContent = column.dataset.scores.split(' ')[i];
            score.toggleAttribute('data-best', smooth.checked === (column.dataset.mesh === '3'));
        });
    });
    orc.querySelector('label').hidden = false;
})();
