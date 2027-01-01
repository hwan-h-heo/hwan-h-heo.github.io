export default ({ circle, line, math, polyline, numberText, tex, expr }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('The action of a detour', '우회 경로의 action');
    // z(t) = (2t, 4ht(1-t)), unit mass and duration. Integrating
    // |z'(t)|²/2 gives S = 2 + 8h²/3, with the same endpoints for every h.
    const { add, mul, sub } = expr;
    const derive = { action: add(2, mul(8 / 3, 'h', 'h')) };
    const point = t => [260 + 1080 * t, sub(627, mul(2160 * t * (1 - t), 'h'))];
    const points = Array.from({ length: 65 }, (_, i) => point(i / 64));
    const nodes = [
        line('chord', 260, 627, 1340, 627, { stroke: '$muted', dash: '12 14', strokeWidth: 5 }),
        polyline('ghost', Array.from({ length: 65 }, (_, i) => [260 + 1080 * i / 64,
            627 - 2160 * (i / 64) * (1 - i / 64)]), { stroke: '$line', strokeWidth: 5 }),
        polyline('path', [], { stroke: '$accent', strokeWidth: 9, bind: { points } }),
        ...Array.from({ length: 9 }, (_, i) => circle('time' + i, 0, 0, i === 4 ? 21 : 15, {
            fill: i === 4 ? '$accent2' : '$ink', stroke: '$bg', strokeWidth: 5,
            bind: { position: point(i / 8) }
        })),
        math('start', 165, 627, 'z_0', { ...mid, size: 83 }),
        math('end', 1435, 627, 'z_1', { ...mid, size: 83 }),
        math('trajectory', 551, 788, tex`z_t=(2t,4ht(1-t))`, { ...mid, size: 69 }),
        numberText('value', 1230, 788, 0, { ...mid, size: 74, precision: 3, inlineMath: true,
            prefix: '$S=$ ', fill: '$accent', bind: { number: 'action' } })
    ];
    const captions = [
        L('A unit mass has one second to travel two units. Dots mark equal time intervals on a detour of height 1.', '질량이 1인 입자가 1초 동안 두 단위를 이동한다. 높이가 1인 우회 경로에 같은 시간 간격으로 점을 찍었다.'),
        L('Halving the height cuts the extra kinetic action by a factor of four.', '우회 높이를 절반으로 줄이면 직선 경로보다 더 드는 작용은 4분의 1이 된다.'),
        L('At zero height the dots are evenly spaced. Constant velocity minimizes the free-particle action.', '높이가 0이면 점의 간격이 일정하다. 이 등속 직선 운동이 자유 입자의 작용을 최소화한다.')
    ];
    const steps = [1, 0.5, 0].map((h, k) => ({
        caption: captions[k], params: { h }, duration: 1500,
        nodes: [
            nodes,
            k === 2 && math('minimum', 800, 365, tex`\dot z_t=(2,0)`,
                { ...mid, size: 86, fill: '$ink', delay: 0.72 })
        ],
        expect: [{ target: 'value', equals: [4.667, 2.667, 2][k] },
            { target: 'time4', equals: [800, 627 - 540 * h] }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-action', bare: true, title, steps, derive }] };
};
