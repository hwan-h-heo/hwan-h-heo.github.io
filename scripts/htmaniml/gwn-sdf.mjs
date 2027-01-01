// An exact signed distance field for a disk. One world unit is 120 stage units.
export default ({ circle, line, math, text, numberText, expr }) => {
    const title = { en: 'Signed distance across a boundary', ko: '경계를 지날 때의 signed distance' };
    const { add, mul, fixed, bucket, choose } = expr;
    const x = 440, y = 450, radius = 288, edge = x + radius;
    const derive = {
        point: [add(edge, mul(120, 'd')), y],
        side: bucket(fixed('d', 1), [-.05, .05]),
        label: choose('side', [
            { en: 'Inside', ko: '내부' }, { en: 'Boundary', ko: '경계' }, { en: 'Outside', ko: '외부' }
        ])
    };
    const field = [];
    for (let i = -4; i <= 5; i++) {
        for (let j = -4; j <= 4; j++) {
            const X = x + 85 * i, Y = y + 85 * j;
            const r = Math.hypot(X - x, Y - y);
            if (Math.abs(r - radius) < 30 || !j && i > 0 || r < 45 || r > 460) continue;
            const id = i + '_' + j;
            const style = { strokeWidth: 4, stroke: r > radius ? '$muted' : '$accent', opacity: .57 };
            field.push(line('h' + id, X - 10, Y, X + 10, Y, style));
            if (r > radius) field.push(line('v' + id, X, Y - 10, X, Y + 10, style));
        }
    }
    const nodes = [
        circle('inside', x, y, radius, { fill: '$accent', opacity: .12 }),
        field,
        circle('boundary', x, y, radius, { fill: 'none', stroke: '$accent', strokeWidth: 7 }),
        line('radius', x, y, edge, y, { stroke: '$muted', dash: '10 12', strokeWidth: 3 }),
        circle('center', x, y, 7, { fill: '$muted' }),
        line('distance', edge, y, 0, 0, { stroke: '$accent2', strokeWidth: 9, bind: { to: 'point' } }),
        circle('nearest', edge, y, 11, { fill: '$bg', stroke: '$accent', strokeWidth: 5 }),
        circle('sample', 0, 0, 19, { fill: '$accent2', stroke: '$bg', strokeWidth: 5, bind: { position: 'point' } }),
        math('p', 0, 0, 'p', { size: 66, align: 'middle', fill: '$accent2', bind: { position: add('point', [0, -52]), opacity: expr.min(1, mul(4, expr.abs('d'))) } }),
        text('region', 1240, 338, '', { align: 'middle', size: 56, weight: 600, bind: { text: 'label' } }),
        math('d', 1270, 495, 'd({\\color{#ffbe72}{p}})=', { size: 80, align: 'end' }),
        numberText('reading', 1302, 495, 0, { size: 76, precision: 1, weight: 600, fill: '$accent2', bind: { number: 'd' } })
    ];
    const steps = [
        [1.5, 'Outside the disk, the nearest point on the boundary is 1.5 units away. The sign is positive.',
            '원 밖의 점에서 경계까지의 거리는 1.5이고, 부호는 양수이다.'],
        [0, 'On the boundary, the distance is zero.', '점이 경계에 닿으면 거리는 0이 된다.'],
        [-1.5, 'The point is just as far from the boundary on the inside. Only the sign changes.',
            '원 안쪽으로 같은 거리만큼 이동하면 부호만 음수로 바뀐다.']
    ].map(([d, en, ko]) => ({
        params: { d }, duration: 1550, caption: { en, ko }, nodes,
        expect: [{ target: 'reading', equals: d }, { target: 'sample', equals: [edge + d * 120, y] }]
    }));
    // Keep the two equal distances side by side in the article.
    steps.push({
        params: { d: 1.5 }, duration: 1000,
        caption: { en: 'Equal distances on opposite sides.', ko: '경계 양쪽에서 같은 거리만큼 떨어진 두 점.' },
        nodes: [
            nodes.slice(0, 5),
            ...[[-1, 'q', '$accent'], [1, 'p', '$accent2']].flatMap(([sign, id, color]) => {
                const px = edge + sign * 180;
                return [
                    line(id + '-distance', edge, y, px, y, { stroke: color, strokeWidth: 9 }),
                    circle(id + '-dot', px, y, 18, { fill: color, stroke: '$bg', strokeWidth: 4 }),
                    math(id + '-label', px, y - 47, id, { size: 62, align: 'middle', fill: color }),
                    math(id + '-value', 1250, y - sign * 90, 'd(' + id + ')=' + (sign === 1 ? '+' : '-') + '1.5',
                        { size: 77, align: 'middle', fill: color })
                ];
            }),
            circle('zero', edge, y, 12, { fill: '$bg', stroke: '$ink', strokeWidth: 5 })
        ]
    });
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, derive, steps }] };
};
