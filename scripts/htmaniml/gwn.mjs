// Orthographic views of a cube and its radial projection onto the unit sphere.
// The two inputs are the hole's half-width a and the height h of p. The cube
// spans [-1,1] on each axis, with outward normals and its top in the plane y=1.
export default ({ circle, line, polyline, math, numberText, expr }) => {
    const { add, sub, mul, div, min, max, abs, hypot, atan2, sin, cos, tan, acos } = expr;
    const { PI, SQRT2 } = Math;
    const samples = (count, fn) => Array.from({ length: count + 1 }, (_, i) => fn(i / count));
    const stroke = (color, width, opacity = 1) => ({ stroke: color, strokeWidth: width, opacity });
    const surface = (fill, opacity) => ({ fill, opacity, stroke: 'none' });
    const dynamic = (id, points, style) => polyline(id, [], { ...style, bind: { points } });

    const pitch = PI / 8, yaw = PI / 6;
    const s = Math.sin(pitch), c = Math.cos(pitch);
    const x0 = 401, y0 = 498, unit = 222;
    const derive = {
        d: sub(1, 'h'),
        tilt: mul(pitch, 'd'),
        S: sin('tilt'), C: cos('tilt'),
        p: [x0, sub(y0, mul(unit * c, 'h'))],
        // For the square, Ω = 4 atan2(a², d√(d²+2a²)). The continuous
        // branch also counts the signed projection after p leaves the cube.
        winding: sub(1, div(atan2(mul('a', 'a'), mul('d', hypot('d', mul(SQRT2, 'a')))), PI))
    };

    const project = (x, y, z) => [
        x0 + unit * (x * Math.cos(yaw) - z * Math.sin(yaw)),
        y0 + unit * ((x * Math.sin(yaw) + z * Math.cos(yaw)) * s - y * c)
    ];
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    const ring = y => corners.map(([x, z]) => project(x, y, z));
    const top = ring(1), floor = ring(-1), center = project(0, 1, 0);
    const hole = top.map(([x, y]) => add(center, mul('a', [x - center[0], y - center[1]])));
    const cube = [
        polyline('base', floor, surface('$muted', .11)),
        polyline('hidden', [floor[1], floor[0], floor[3]], { ...stroke('$muted', 3, .7), dash: '10 11' }),
        line('back', ...top[0], ...floor[0], { ...stroke('$muted', 3, .7), dash: '10 11' }),
        corners.map((_, i) => {
            const j = (i + 1) % 4;
            return polyline('wall-' + i, [top[i], top[j], floor[j], floor[i]],
                surface('$accent', [.07, .15, .05, .03][i]));
        }),
        [1, 2].map(i => [1, 2, 3].map(k => {
            const side = [top[i], top[i + 1]];
            const step = k / 4;
            const [x, y] = side[0].map((v, axis) => v + step * (side[1][axis] - v));
            const drop = 2 * unit * c;
            return [
                line('u-' + i + k, x, y, x, y + drop, stroke('$muted', 1.6, .25)),
                line('v-' + i + k, side[0][0], side[0][1] + step * drop,
                    side[1][0], side[1][1] + step * drop, stroke('$muted', 1.6, .25))
            ];
        })),
        corners.map((_, i) => {
            const j = (i + 1) % 4;
            return dynamic('lid-' + i, [top[i], top[j], hole[j], hole[i]], surface('$accent', .48));
        }),
        [1, 2, 3].map(i => line('edge-' + i, ...top[i], ...floor[i], stroke('$ink', 4.5, .85))),
        polyline('foot', [floor[1], floor[2], floor[3]], stroke('$ink', 4.5, .85)),
        polyline('rim', [...top, top[0]], stroke('$accent', 5)),
        top.map((corner, i) => line('ray-' + i, 0, 0, ...corner, {
            ...stroke('$accent', 3.2, .85), dash: '10 9', bind: { from: 'p' }
        })),
        polyline('aperture', [], {
            ...stroke('$accent', 6), bind: { points: [...hole, hole[0]], opacity: min(1, mul(10, 'a')) }
        }),
        circle('query', 0, 0, 17, { fill: '$accent2', stroke: '$bg', strokeWidth: 5, bind: { position: 'p' } }),
        math('point-label', 0, 0, 'p', {
            size: 64, fill: '$accent2', bind: {
                position: add('p', [32, mul(26, 'd')]),
                opacity: max(0, sub(mul(4, abs('d')), 3))
            }
        })
    ];

    const X = 1163, Y = 368, R = 292;
    // Follow the opening from above to below. Both halves of the journey
    // have the same viewing angle, so the two 1/6 patches are mirror images.
    const globe = (x, y, z) => [add(X, mul(R, x)), sub(Y, mul(R, sub(mul('C', y), mul('S', z))))];
    const grid = [];
    for (let i = -4; i <= 4; ++i) {
        const lat = i * PI / 12;
        const end = acos(mul(-Math.tan(lat), tan('tilt')));
        grid.push(dynamic('latitude-' + i, samples(32, t => {
            const lon = mul(2 * t - 1, end);
            return globe(mul(Math.cos(lat), sin(lon)), Math.sin(lat), mul(Math.cos(lat), cos(lon)));
        }), stroke('$muted', i ? 1.8 : 2.6, i ? .34 : .6)));
    }
    for (let i = 0; i < 9; ++i) {
        const lon = i * PI / 9;
        const middle = atan2('S', mul('C', Math.cos(lon)));
        grid.push(dynamic('longitude-' + i, samples(32, t => {
            const lat = add(middle, (t - .5) * PI);
            return globe(mul(cos(lat), Math.sin(lon)), sin(lat), mul(cos(lat), Math.cos(lon)));
        }), stroke('$muted', 1.8, .34)));
    }
    // Look along a diagonal of the square. Its edges satisfy |x| + |z| = L.
    // Keep only directions facing the viewer, then close their contour along
    // the visible limb. At d = 0 the boundary is precisely the equator.
    function cap(a) {
        const L = mul(SQRT2, a);
        const start = max(mul(-1, L), mul(-1, tan('tilt'), 'd'));
        const mid = max(start, 0);
        const edge = (sign, z) => {
            const x = mul(sign, sub(L, abs(z)));
            const r = hypot(x, 'd', z);
            return globe(div(x, r), div('d', r), div(z, r));
        };
        const side = sign => [
            ...samples(8, t => edge(sign, add(mul(1 - t, start), mul(t, mid)))),
            ...samples(20, t => edge(sign, add(mul(1 - t, mid), mul(t, L))))
        ];
        const angle = atan2(sub(L, abs(start)), div('d', 'C'));
        const horizon = samples(64, t => {
            const theta = mul(1 - 2 * t, angle);
            return [add(X, mul(R, sin(theta))), sub(Y, mul(R, cos(theta)))];
        });
        const boundary = [...side(-1), ...side(1).reverse()];
        return { boundary, patch: [...boundary, ...horizon] };
    }
    const lid = cap(1), opening = cap('a');
    const sphere = [
        circle('globe', X, Y, R, surface('$accent', .21)),
        dynamic('top-projection', lid.patch, surface('$accent', .44)),
        dynamic('missing', opening.patch, surface('$bg', 1)),
        grid,
        dynamic('top-contour', lid.boundary, stroke('$accent', 5)),
        dynamic('opening-contour', opening.boundary, stroke('$accent', 5)),
        circle('limb', X, Y, R, { fill: 'none', ...stroke('$ink', 4.5, .85) }),
        math('w', X + 12, 773, 'w({\\color{#ffbe72}{p}}) \\approx', { size: 79, align: 'end' }),
        numberText('value', X + 42, 773, 0, {
            precision: 3, size: 80, weight: 600, fill: '$accent', bind: { number: 'winding' }
        })
    ];

    const nodes = [cube, math('projection', 793, 420, '\\longrightarrow', {
        size: 61, align: 'middle', fill: '$muted'
    }), sphere];
    const poses = [
        [0, 0, 'At the center of a closed cube, each face covers one sixth of the sphere.',
            '정육면체의 중심에서 보면 여섯 면이 구의 표면을 각각 1/6씩 덮는다.'],
        [.5, 0, 'Cut out a quarter of the top face. The hole uncovers just 6.4% of the sphere.',
            '윗면의 1/4을 도려내도 구의 표면에서 비는 부분은 약 6.4%에 불과하다.'],
        [1, 0, 'Remove the whole top face. The other five still cover 5/6 of the sphere.',
            '윗면을 모두 떼어내도 나머지 다섯 면이 구의 표면을 5/6만큼 덮는다.'],
        [1, 1, 'At the center of the opening, the five faces cover exactly the lower hemisphere.',
            '구멍의 중심에 이르면 다섯 면이 정확히 아래쪽 반구만 덮는다.'],
        [1, 2, 'Half an edge length above the opening, only rays through the hole count. They cover 1/6 of the sphere.',
            '구멍에서 모서리 길이의 절반만큼 더 올라가면 구멍을 통해 보이는 1/6만 남는다.']
    ];
    const steps = poses.map(([a, h, en, ko], i) => {
        // Cross-check the midpoint and stop via the spherical square's
        // angular excess. Smooth easing is exactly halfway at t = 0.5.
        const [a0, h0] = poses[Math.max(i - 1, 0)];
        const expected = t => {
            const r2 = (a0 + t * (a - a0)) ** 2;
            const d = 1 - (h0 + t * (h - h0));
            const fraction = Math.asin(r2 / (r2 + d * d)) / PI;
            return d < 0 ? fraction : 1 - fraction;
        };
        return {
            params: { a, h }, nodes, duration: i < 3 ? 1300 : 1700, caption: { en, ko },
            expect: [
                { target: 'value', at: i ? [.5, 1] : 1, equals: expected, tolerance: .00051 },
                { target: 'ray-2', anchor: 'start', distanceTo: 'query', at: i ? [.25, .5, .75, 1] : 1, equals: 0 }
            ]
        };
    });
    const title = { en: 'Winding number through a hole in a cube', ko: '정육면체의 구멍을 지날 때의 winding number' };
    return { title, lang: 'en', languages: ['en', 'ko'], appearance: 'auto',
        scenes: [{ id: 'cube', bare: true, title, derive, steps }] };
};
