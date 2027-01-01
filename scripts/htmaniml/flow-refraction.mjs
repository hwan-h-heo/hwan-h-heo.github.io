export default ({ line, rect, circle, text, math, numberText, tex, expr }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('Which ray arrives first?', '어떤 경로로 빛이 가장 빨리 도달할까?');
    const { add, sub, div, mul, hypot } = expr;
    const a = [186, 630], b = [1414, 102], boundary = 696, n = 1.5, scale = 200;
    const dx = boundary - a[0], dx2 = b[0] - boundary;
    const direct = a[1] + dx / (dx + dx2) * (b[1] - a[1]);
    // Find the zero of d(length in air + n * length in glass)/dy.
    let low = b[1], high = a[1];
    for (let i = 0; i < 52; i++) {
        const y = (low + high) / 2;
        const gradient = (y - a[1]) / Math.hypot(dx, y - a[1]) +
            n * (y - b[1]) / Math.hypot(dx2, y - b[1]);
        if (gradient < 0) low = y;
        else high = y;
    }
    const best = (low + high) / 2;
    const derive = {
        air: hypot(dx, sub('y', a[1])), glass: hypot(dx2, sub('y', b[1])),
        length: div(add('air', 'glass'), scale), time: div(add('air', mul(n, 'glass')), scale)
    };
    const nodes = [
        rect('glass', boundary, 54, 838, 642, { fill: '$accent', opacity: 0.075 }),
        line('surface', boundary, 54, boundary, 696, { stroke: '$muted', strokeWidth: 4 }),
        text('airName', 350, 131, 'Air', { ...mid, size: 54 }),
        math('nAir', 350, 217, 'n=1', { ...mid, size: 63 }),
        text('glassName', 1210, 514, 'Glass', { ...mid, size: 54 }),
        math('nGlass', 1210, 601, 'n=1.5', { ...mid, size: 63 }),
        line('straight', ...a, ...b, { stroke: '$muted', strokeWidth: 5, dash: '12 12' }),
        line('normal', 505, 0, 1000, 0, { stroke: '$muted', strokeWidth: 3, dash: '5 12',
            bind: { y1: 'y', y2: 'y' } }),
        line('in', ...a, boundary, 0, { stroke: '$accent2', strokeWidth: 9, bind: { y2: 'y' } }),
        line('out', boundary, 0, ...b, { stroke: '$accent', strokeWidth: 9, bind: { y1: 'y' } }),
        circle('crossing', boundary, 0, 18, { fill: '$ink', stroke: '$bg', strokeWidth: 5, bind: { y: 'y' } }),
        ...[a, b].map((p, i) => [
            circle('point' + i, ...p, 16, { fill: '$ink' }),
            math('name' + i, p[0] + (i ? 62 : -62), p[1], i ? 'B' : 'A', { ...mid, size: 66 })
        ]),
        ...['length', 'time'].map((id, i) => numberText(id, i ? 1120 : 476, 791, 0, {
            ...mid, inlineMath: true, prefix: i ? '$cT=$ ' : '$L=$ ', size: 72, precision: 3,
            fill: i ? '$accent' : '$ink', bind: { number: id }
        }))
    ];
    const captions = [
        L('The straight ray minimizes distance L. Travel time T also depends on the refractive index.', '직선은 거리 L을 최소화한다. 이동 시간 T에는 각 매질의 굴절률도 영향을 준다.'),
        L('Moving the crossing toward B shortens the part in slower glass. Moving it too far adds time in air.', '경계의 점을 B 쪽으로 옮기면 유리 속 경로가 짧아진다. 너무 옮기면 공기 중 이동 시간이 늘어난다.'),
        L('At the minimum, Snell’s law holds. This ray is slightly longer but arrives sooner than the straight ray.', '시간이 최소인 지점에서는 스넬의 법칙이 성립한다. 직선보다 경로가 조금 더 길어도 먼저 도착한다.')
    ];
    const steps = [direct, 192, best].map((y, k) => ({
        caption: captions[k], params: { y }, nodes, duration: 1760,
        expect: [{ target: 'time', equals: (Math.hypot(dx, a[1] - y) + n * Math.hypot(dx2, b[1] - y)) / scale,
            tolerance: 0.00051 }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-refraction', bare: true, title, steps, derive }] };
};
