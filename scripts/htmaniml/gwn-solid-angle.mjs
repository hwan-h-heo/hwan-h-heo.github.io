// The cone axis lies in the picture plane. Viewed side-on, its circular rim
// projects to a chord. A is the area of the curved cap, not the planar disk.
export default ({ circle, line, math, numberText, polyline, expr }) => {
    const title = { en: 'The solid angle of a cone', ko: 'Cone 의 solid angle' };
    const { PI } = Math;
    const { mul, sub, add, sin, cos } = expr;
    const x = 448, y = 463, R = 338, phi = .62;
    const flat = (u, v) => [x + R * (u * Math.cos(phi) - v * Math.sin(phi)),
        y - R * (u * Math.sin(phi) + v * Math.cos(phi))];
    const polar = angle => [add(x, mul(R, cos(angle))), sub(y, mul(R, sin(angle)))];
    const samples = f => Array.from({ length: 81 }, (_, i) => f(i / 80));
    const derive = {
        omega: mul(2 * PI, sub(1, cos('alpha'))),
        start: polar(sub(phi, 'alpha')), end: polar(add(phi, 'alpha'))
    };
    const arc = samples(t => polar(add(phi, mul(2 * t - 1, 'alpha'))));
    const wire = { stroke: '$muted', opacity: .4, strokeWidth: 2.4 };
    const grid = [];
    for (let k = -4; k <= 4; ++k) {
        const a = k * PI / 10;
        grid.push(line('lat-' + k, ...flat(Math.sin(a), Math.cos(a)), ...flat(Math.sin(a), -Math.cos(a)), wire));
        grid.push(polyline('lon-' + k, samples(t => flat(Math.cos(PI * t), Math.sin(a) * Math.sin(PI * t))), wire));
    }
    const nodes = [
        circle('sphere', x, y, R, { fill: '$accent', opacity: .06 }),
        grid,
        circle('outline', x, y, R, { fill: 'none', stroke: '$muted', strokeWidth: 5 }),
        polyline('sector', [], { fill: '$accent', stroke: 'none', opacity: .15, bind: { points: [[x, y], ...arc] } }),
        polyline('cap', [], { fill: '$accent', stroke: 'none', opacity: .52, bind: { points: arc } }),
        polyline('arc', [], { stroke: '$accent', strokeWidth: 9, bind: { points: arc } }),
        line('chord', 0, 0, 0, 0, { stroke: '$accent', strokeWidth: 5, bind: { from: 'start', to: 'end' } }),
        ['start', 'end'].map(id => line(id, x, y, 0, 0, { stroke: '$accent', strokeWidth: 5, bind: { to: id } })),
        line('radius', x, y, ...flat(-1, 0), { stroke: '$ink', strokeWidth: 4, dash: '12 12' }),
        math('r', ...flat(-.6, .12), 'r', { size: 63, align: 'middle' }),
        circle('center', x, y, 15, { fill: '$accent2', stroke: '$bg', strokeWidth: 5 }),
        math('area', ...flat(1.18, 0), 'A', { size: 73, align: 'middle', fill: '$accent' }),
        math('definition', 1190, 306, '\\Omega = \\frac{A}{r^2}', { size: 96, align: 'middle' }),
        math('label', 1082, 589, '\\Omega \\approx', { size: 72, align: 'end' }),
        numberText('value', 1114, 589, 0, { precision: 2, suffix: ' sr', size: 76, weight: 600, fill: '$accent', bind: { number: 'omega' } })
    ];
    const steps = [
        [PI / 6, (2 - Math.sqrt(3)) * PI, 'A cone cuts out a curved patch of area A on a sphere of radius r. Dividing A by r² gives its solid angle.',
            '반지름이 r인 구에서 원뿔이 잘라 낸 곡면의 넓이 A를 r²으로 나누면 입체각이 된다.'],
        [PI / 3, PI, 'As the cone widens, the cap grows to a quarter of the sphere. Its solid angle is π steradians.',
            '원뿔을 넓혀 구의 표면을 1/4만큼 덮으면 입체각은 π 스테라디안이다.'],
        [PI / 2, 2 * PI, 'A hemisphere subtends 2π steradians, half of the full sphere’s 4π.',
            '반구의 입체각은 2π로, 구 전체의 입체각 4π의 절반이다.']
    ].map(([alpha, value, en, ko], i) => ({
        params: { alpha }, nodes, duration: 1700, caption: { en, ko },
        expect: [{ target: 'value', equals: value, tolerance: .005 },
            { target: 'arc', anchor: 'end', distanceTo: { target: 'end', anchor: 'end' }, at: i ? [.25, .5, .75, 1] : 1, equals: 0 }]
    }));
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, derive, steps }] };
};
