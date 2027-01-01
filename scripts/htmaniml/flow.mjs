// A two-point conditional distribution at a single training input.
// After t = 1/2 we keep that input fixed and work in velocity space.
export default ({ circle, line, math, numberText, polyline, tex, expr }) => {
    const { add, sub, mul, div, x, y, hypot } = expr;
    const title = {
        en: 'Two target velocities at the same point',
        ko: '한 지점에 주어진 두 개의 target velocity'
    };
    const samples = [
        { id: 'A', from: [-2, -1], to: [2, 1], color: '$accent' },
        { id: 'B', from: [-2, 1], to: [2, -1], color: '$accent2' }
    ];
    const center = [800, 368];
    const origin = [451, center[1]];
    const position = ([a, b]) => [center[0] + 240 * a, center[1] - 240 * b];
    const middle = { align: 'middle' };
    const derive = {
        // Round once so the displayed coefficients always add to one.
        p: expr.fixed('prob', 3),
        other: sub(1, 'p'),
        scale: add(88, mul(45, 'focus'))
    };
    for (const { id, from, to } of samples) {
        const v = to.map((d, j) => d - from[j]);
        derive['v' + id] = v;
        derive['point' + id] = add(position(from),
            mul('t', [240 * v[0], -240 * v[1]]),
            mul('focus', sub(origin, center)));
        derive['delta' + id] = mul('scale', [v[0], -v[1]]);
    }
    derive.mean = add(mul('p', 'vA'), mul('other', 'vB'));
    derive.delta = mul('scale', [x('mean'), mul(-1, y('mean'))]);
    derive.tip = add(origin, 'delta');

    // The tip and its two wings follow the same velocity, even when its
    // angle changes. The shaft finishes inside the head.
    function arrow(id, tail, vector, color, extent = 1) {
        const axis = mul(extent, div(vector, hypot(x(vector), y(vector))));
        const normal = [mul(-1, y(axis)), x(axis)];
        const tip = add(tail, mul(extent, vector));
        const base = sub(tip, mul(51, axis));
        return [
            line(id, 0, 0, 0, 0, {
                stroke: color, strokeWidth: 14, bind: { from: tail, to: sub(tip, mul(34, axis)) }
            }),
            polyline(id + 'Head', [], {
                fill: color, stroke: 'none', bind: { points: [
                    tip, add(base, mul(24, normal)), sub(tip, mul(40, axis)), sub(base, mul(24, normal)), tip
                ] }
            })
        ];
    }

    // The path is a position interpolation. Each arrow uses the same
    // separate scale for velocity, so its length does not imply another step.
    function paths() {
        return [
            samples.map(({ id, from, to, color }) => [
                line('path' + id, ...position(from), ...position(to), {
                    stroke: color, strokeWidth: 5, opacity: 0.62, dash: '12 16'
                }),
                line('trace' + id, ...position(from), 0, 0, {
                    stroke: color, strokeWidth: 6, opacity: 0.8, bind: { to: 'point' + id }
                }),
                [from, to].map((point, j) => {
                    const [px, py] = position(point);
                    return [
                        circle('end' + id + j, px, py, 15, { fill: '$bg', stroke: color, strokeWidth: 6 }),
                        math('coord' + id + j, px + (j ? 44 : -44), py, '(' + point.join(',') + ')',
                            { fill: color, size: 62, align: j ? 'start' : 'end' })
                    ];
                })
            ]),
            circle('crossing', ...center, 18, { fill: '$bg', stroke: '$ink', strokeWidth: 5 })
        ];
    }

    const targets = () => samples.map(({ id, color }) =>
        arrow('target' + id, 'point' + id, 'delta' + id, color));
    const state = shared => [
        targets(),
        samples.map(({ id, color }) =>
            circle('sample' + id, 0, 0, 25, {
                fill: shared ? '$ink' : color, stroke: '$bg', strokeWidth: 6,
                bind: { position: 'point' + id }
            }))
    ];

    const time = () => numberText('clock', 412, 773, 0, {
        ...middle, prefix: '$t = $', inlineMath: true, precision: 2, size: 71, bind: { number: 't' }
    });
    const input = (cx, cy) => math('input', cx, cy, tex`x_t=(0,0)`, { ...middle, size: 74 });
    const labels = () => samples.map(({ id, color }, i) => math('velocity' + id, 1048,
        center[1] + (i ? 266 : -266), tex`u_${id}=(4,${i ? '-2' : '2'})`, { size: 81, fill: color }));
    function weights() {
        return [
            math('equals', 408, 789, 'u=', { ...middle, size: 82 }),
            numberText('pA', 801, 789, 0, {
                suffix: '$\\,u_A$', inlineMath: true, fill: '$accent', align: 'end', precision: 3,
                size: 76, bind: { number: 'p' }
            }),
            math('plus', 864, 789, '+', { ...middle, size: 82 }),
            numberText('pB', 932, 789, 0, {
                suffix: '$\\,u_B$', inlineMath: true, fill: '$accent2', precision: 3,
                size: 76, bind: { number: 'other' }
            })
        ];
    }

    // Trace inward from both target tips. When the probabilities change,
    // the meeting point stays on the segment between the same two tips.
    function comparison(showMean) {
        return [
            state(true), labels(),
            math('when', 223, 299, tex`t=\tfrac12`, { ...middle, size: 70, fill: '$muted' }),
            input(223, 424),
            weights(),
            samples.map(({ id }, i) => [
                polyline('span' + id, [], {
                    stroke: '$muted', strokeWidth: 4, dash: '8 11', draw: showMean ? 1 : 0,
                    bind: { points: [add(origin, 'delta' + id), 'tip'] }
                }),
                circle(i ? 'lowerPoint' : 'meanPoint', 0, 0, 11, {
                    fill: '$ink', follow: 'span' + id, opacity: showMean ? 1 : 0
                })
            ]),
            showMean && [
                arrow('average', origin, 'delta', '$ink', 'reach'),
                numberText('meanValue', 1048, 0, 0, {
                    prefix: '$u = (4,$ ', suffix: '$)$', inlineMath: true, precision: 2, size: 77,
                    bind: { number: y('mean'), y: y('tip') }
                })
            ]
        ];
    }

    const arrived = { t: 0.5, focus: 0, prob: 0.5, reach: 0 };
    const fixed = { ...arrived, focus: 1 };
    const steps = [
        {
            caption: {
                en: 'Each line joins one training pair. Its arrow shows the target velocity.',
                ko: '두 sample pair 를 각각 직선으로 이었다. 화살표는 각 경로의 target velocity 다.'
            },
            params: { ...arrived, t: 0 },
            nodes: [
                paths(), state(false), time(),
                math('interpolation', 1031, 773, tex`x_t=(1-t)x_0+tx_1`, { ...middle, size: 75 })
            ],
            expect: [{ target: 'sampleA', equals: [320, 608] }, { target: 'sampleB', equals: [320, 128] }]
        },
        {
            caption: {
                en: 'Halfway along, both pairs give the network exactly the same position and time.',
                ko: '두 경로의 중간 지점에서는 network 에 들어가는 위치와 시간이 같다.'
            },
            duration: 1840,
            params: arrived,
            nodes: [paths(), state(true), time(), input(1031, 773)],
            timeline: { tracks: [
                { target: '@param.t', to: 1472, ease: 'linear' },
                { target: ['sampleA', 'sampleB'], from: 1320, to: 1510 },
                { target: 'interpolation', from: 1130, to: 1472 },
                { target: 'input', from: 1472, to: 1800 }
            ] },
            expect: [
                ...[1, -1].map(sign => ({
                    target: sign === 1 ? 'sampleA' : 'sampleB', at: [0.2, 0.4, 0.6, 0.8],
                    equals: t => [320 + 480 * t / 0.8, 368 + sign * 240 * (1 - t / 0.8)]
                })),
                { target: 'clock', equals: 0.5 },
                { target: 'sampleA', distanceTo: 'sampleB', equals: 0 }
            ]
        },
        {
            caption: {
                en: 'Each training pair supplies one target. Suppose A and B are equally likely here.',
                ko: '한 쌍을 뽑으면 두 속도 중 하나가 정답이다. 이 지점에서 A와 B가 나올 확률이 같다고 하자.'
            },
            duration: 1640,
            params: fixed,
            nodes: comparison(false),
            beats: [
                { at: 0.2, params: arrived, nodes: state(true) },
                { at: 0.69, nodes: state(true) }
            ],
            expect: [{ target: 'velocityB', contains: '(4,-2)' }, { target: 'pA', equals: 0.5 }]
        },
        {
            caption: {
                en: 'The conditional mean minimizes expected squared error. Here the vertical components cancel.',
                ko: 'MSE 를 최소화하는 값은 conditional mean 이다. 두 velocity 의 수직 성분이 상쇄된다.'
            },
            duration: 1680,
            params: { ...fixed, reach: 1 },
            nodes: comparison(true),
            timeline: { tracks: [
                { target: ['meanPoint', 'lowerPoint'], to: 170 },
                { target: ['spanA', 'spanB'], channel: 'draw', from: 100, to: 780 },
                { target: '@param.reach', from: 790, to: 1350 },
                { target: 'meanValue', from: 1320, to: 1640 }
            ] },
            expect: [
                { target: 'meanPoint', at: 0.5, equals: [983, 368] },
                { target: 'meanPoint', at: 0.5, distanceTo: 'lowerPoint', equals: 0 },
                { target: 'meanValue', at: 0.75, visible: false },
                { target: 'meanValue', after: 'meanPoint', contains: '0.00' }
            ]
        },
        {
            caption: {
                en: 'If A is three times as likely as B here, the mean tilts toward A.',
                ko: '같은 지점에서 A가 나올 확률이 B의 세 배라면 평균 velocity 는 A 쪽으로 기운다.'
            },
            duration: 1570,
            params: { ...fixed, prob: 0.75, reach: 1 },
            ease: 'linear',
            nodes: comparison(true),
            expect: [
                { target: 'meanPoint', at: [0.15, 0.37, 0.77, 1], equals: t => [983, 368 - 133 * t] },
                { target: 'meanValue', contains: '1.00' },
                { target: 'pA', at: 0.25, equals: 0.563 }, { target: 'pB', at: 0.25, equals: 0.437 },
                { target: 'pA', equals: 0.75 }, { target: 'pB', equals: 0.25 }
            ]
        }
    ];
    return { title, lang: 'en', languages: ['en', 'ko'], appearance: 'auto',
        scenes: [{ id: 'flow', title, bare: true, derive, steps }] };
};
