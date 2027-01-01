export default ({ circle, line, math, polyline, tex, expr }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('From a saddle to its velocity field', 'Saddle potential 과 velocity field');
    const { add, sub, mul } = expr;
    // Orthographic projection of a quadratic saddle. Positive y points up
    // in the field diagram. The article uses v = -grad(phi).
    const project = (a, b) => [406 + 108 * a - 67 * b, 414 + 28 * a + 47 * b - 44 * (a * a - b * b)];
    const field = (a, b) => [1190 + 133 * a, 413 - 133 * b];
    const derive = {
        phi: sub(mul('a', 'a'), mul('b', 'b')),
        surfacePoint: [add(406, mul(108, 'a'), mul(-67, 'b')),
            sub(add(414, mul(28, 'a'), mul(47, 'b')), mul(44, 'phi'))],
        point: [add(1190, mul(133, 'a')), sub(413, mul(133, 'b'))],
        tip: add('point', [mul(-90, 'a'), mul(-90, 'b')]),
        base: add('tip', [mul(26, 'a'), mul(26, 'b')]),
        side: [mul(-13, 'b'), mul(13, 'a')]
    };
    const mesh = [], arrows = [];
    for (let i = -10; i <= 10; i++) {
        const c = i / 5;
        for (const mode of [0, 1]) {
            const points = Array.from({ length: 49 }, (_, j) =>
                mode ? project(c, (j - 24) / 12) : project((j - 24) / 12, c));
            mesh.push(polyline('mesh' + mode + '-' + i, points, {
                stroke: i === 0 ? '$ink' : mode ? '$accent' : '$muted',
                strokeWidth: i === 0 ? 4 : 2.5, opacity: i === 0 ? 0.88 : 0.6
            }));
        }
    }
    for (let i = -4; i <= 4; i++) {
        for (let j = -4; j <= 4; j++) {
            if (!i && !j) continue;
            const [x, y] = field(i / 2, j / 2);
            arrows.push(line('v' + i + '-' + j, x, y, x - 9 * i, y - 9 * j, {
                stroke: '$muted', arrow: true, strokeWidth: 3, opacity: 0.7
            }));
        }
    }
    const nodes = [
        mesh, arrows,
        circle('saddle', 0, 0, 18, { fill: '$accent2', stroke: '$bg', strokeWidth: 5, bind: { position: 'surfacePoint' } }),
        line('vector', 0, 0, 0, 0, { stroke: '$accent2', arrow: true, strokeWidth: 6,
            bind: { from: 'point', to: 'tip' } }),
        polyline('head', [], { fill: '$accent2', stroke: 'none',
            bind: { points: ['tip', add('base', 'side'), sub('base', 'side'), 'tip'] } }),
        circle('sample', 0, 0, 14, { fill: '$accent2', stroke: '$bg', strokeWidth: 4, bind: { position: 'point' } }),
        math('potential', 402, 792, tex`\phi=x^2-y^2`, { ...mid, size: 72 }),
        math('field', 1162, 792, tex`-\nabla\phi=(-2x,2y)`, { ...mid, size: 67 })
    ];
    const captions = [
        L('The scalar potential is on the left. At (1, 0) its negative gradient points left.', '왼쪽은 스칼라 퍼텐셜이다. (1, 0)에서 음의 기울기는 왼쪽을 가리킨다.'),
        L('At (1, 1) the potential is zero, but the velocity is (−2, 2). The slope sets the velocity.', '(1, 1)에서 퍼텐셜은 0이지만 속도는 (−2, 2)다. 속도는 기울기에 따라 정해진다.'),
        L('At (0, 1) the downhill direction is straight up in the field diagram.', '(0, 1)에서 퍼텐셜이 가장 빠르게 감소하는 방향은 오른쪽 그림의 위쪽이다.')
    ];
    const steps = [[1, 0], [1, 1], [0, 1]].map(([a, b], i) => ({
        caption: captions[i], params: { a, b }, nodes, duration: 1460,
        expect: [{ target: 'vector', anchor: 'end', equals: [1190 + 43 * a, 413 - 223 * b] },
            { target: 'saddle', equals: project(a, b) }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-potential', bare: true, title, steps, derive }] };
};
