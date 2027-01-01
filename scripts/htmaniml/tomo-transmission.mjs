// Two homogeneous slabs. Each has optical depth ln 2, with vacuum elsewhere.
// NeRF integrates along the same line in tomo-radiance.mjs.
export const pair = (en, ko) => ({ en, ko });
const start = 186, first = 364, width = 292, gap = 280, end = 1424, y = 250;
const exit = first + width, second = exit + gap;
const stepsInside = 16;
const range = n => Array.from({ length: n }, (_, i) => i);

export function rayStudy(api, transmission) {
    const { text, line, circle, rect, polyline, math, numberText, expr } = api;
    const { add, sub, mul, pow, min, max } = expr;
    const label = (id, x, z, value, size, options) =>
        text(id, x, z, value, { size, align: 'middle', weight: 600, ...options });
    const eq = (id, x, z, value, options) =>
        math(id, x, z, value, { size: 56, align: 'middle', ...options });
    const depth = x => min(1, max(0, mul(1 / width, sub('front', x))));
    const derive = {
        near: depth(first), far: depth('second'),
        through: pow(.5, add('near', 'far')),
        w1: sub(1, pow(.5, 'near')),
        w2: mul(.5, sub(1, pow(.5, 'far')))
    };
    // Sample each exponential in material coordinates. Clip BOTH graph axes
    // at the live tip so the displayed value never runs ahead of the ray.
    const slab = (x, a) => range(stepsInside + 1).map(i =>
        [add(x, width * i / stepsInside), a * .5 ** (i / stepsInside)]);
    const profile = [[start, 1], ...slab(first, 1), ...slab('second', .5), [end, .25]];
    const samples = profile.map(([x, t]) => [min(x, 'front'), max(t, 'through')]);
    const edge = side => samples.map(([x, t]) => [x, add(y, mul(side * 23, t))]);
    const layer = (id, left, color, i) => [
        rect(id, 0, 144, width, 212, { rx: 6, fill: color, opacity: .13, bind: { x: left } }),
        rect(id + '-rim', 0, 144, width, 212, { rx: 6, fill: 'none', stroke: color,
            strokeWidth: 3, bind: { x: left } }),
        range(4).map(r => range(8).map(c => circle(id + '-dot-' + r + '-' + c, 0,
            172 + 32 * r + (r >= 2 ? 60 : 0), 5, { fill: color, opacity: .35,
                bind: { x: add(left, 20 + c * 34 + (r % 2) * 14) } }))),
        eq(id + '-legend', 0, 76, (transmission ? 'T' : '\\alpha') + '_' + i + '=0.5',
            { fill: color, bind: { x: add(left, width / 2) } })
    ];
    const apparatus = [
        layer('near-slab', first, '$accent', 1), layer('far-slab', 'second', '$accent2', 2),
        label('origin', 143, 76, transmission ? 'Source' : 'Camera', 48),
        label('receiver', 1430, 76, transmission ? 'Detector' : 'Background', 46),
        line('path', start, y, end, y, { stroke: '$muted', strokeWidth: 3, dash: '10 12' }),
        transmission ? [
            circle('tube-ring', 128, y, 57, { fill: '$surface', stroke: '$muted', strokeWidth: 4 }),
            circle('tube', 128, y, 26, { fill: '$ink' }),
            line('collimator', 128, y, start, y, { stroke: '$ink', strokeWidth: 15 }),
            range(5).map(i => rect('sensor' + i, end, y - 131 + i * 54, 53, 46,
                { rx: 4, fill: i === 2 ? '$ink' : '$line' }))
        ] : [
            rect('camera', 46, y - 47, 100, 94, { rx: 13, fill: '$ink' }),
            polyline('lens', [[144, y-20], [start, y-42], [start, y+42], [144, y+20]],
                { fill: '$ink', stroke: 'none' }),
            rect('backdrop', end, 148, 58, 204, { rx: 5, fill: '$muted' })
        ],
        polyline('beam', [], { fill: '$ink', stroke: 'none', opacity: .85,
            bind: { points: [...edge(-1), ...edge(1).reverse()] } }),
        circle('tip', 0, y, 18, { fill: '$ink', stroke: '$bg', strokeWidth: 5, bind: { x: 'front' } })
    ];

    function xray() {
        const bottom = 817, height = 278;
        const plotY = t => sub(bottom, mul(height, t));
        return [
            ...[first, exit, 'second', add('second', width)].map((x, i) =>
                line('guide' + i, 0, 366, 0, bottom, { stroke: '$line', strokeWidth: 2.7,
                    dash: '8 9', bind: { x1: x, x2: x } })),
            ...[1, .5, .25].map((t, i) => [
                line('rule' + i, start, bottom - height*t, end, bottom - height*t,
                    { stroke: '$line', strokeWidth: 2.5 }),
                label('tick' + i, 151, bottom - height*t, t * 100 + '%', 42, { align: 'end', fill: '$muted' })
            ]),
            line('axis', start, bottom, end + 61, bottom, { stroke: '$muted', strokeWidth: 3.5, arrow: true }),
            eq('depth', end+103, bottom, 't', { size: 53, fill: '$muted' }),
            line('cursor', 0, y+26, 0, 0, { stroke: '$accent', strokeWidth: 3, dash: '9 10',
                bind: { x1:'front', x2:'front', y2:plotY('through') } }),
            rect('paper', 556, 384, 488, 104, { fill: '$bg' }),
            eq('intensity-label', 765, 432, 'I(t) / I_0 =', { align: 'end', size: 63 }),
            numberText('intensity', 787, 432, 0, { size: 64, weight: 650, fill: '$accent',
                suffix: '%', precision: 1, bind: { number: mul(100, 'through') } }),
            polyline('history', [], { stroke: '$accent', strokeWidth: 9, fill: 'none',
                bind: { points: samples.map(([x,t]) => [x, plotY(t)]) } }),
            circle('signal', 0, 0, 17, { fill: '$accent', stroke: '$bg', strokeWidth: 5,
                bind: { position: ['front', plotY('through')] } })
        ];
    }
    return { apparatus, derive, numberText, eq, label, xray, start, exit, second, end };
}

export default api => {
    const { apparatus, derive, xray, start, exit, second, end } = rayStudy(api, true);
    const title = pair('What reaches the X-ray detector?', 'Detector에 도달하는 X-ray의 세기');
    const nodes = [...apparatus, ...xray()];
    const states = [
        [start, second, 100, 0, pair('Each slab transmits half of the incident intensity. What fraction will reach the detector?',
            '두 slab은 각각 입사한 X-ray의 절반을 통과시킨다. Detector에는 얼마가 도달할까?')],
        [exit, second, 50, 1850, pair('The intensity decays exponentially through the first slab, down to 50% of the original.',
            '첫 slab을 통과하는 동안 intensity가 지수적으로 감소해 처음의 50%가 된다.')],
        [end, second, 25, 2600, pair('The vacuum gap leaves the intensity unchanged. The second slab transmits half of the remaining 50%.',
            '진공에서는 intensity가 그대로 유지된다. 두 번째 slab을 통과하면 남은 50%의 절반인 25%가 된다.')],
        [end, exit, 25, 2000, pair('Slide the slabs together. The curve changes, but the detector still reads 25%. The total optical depth is unchanged.',
            '두 slab을 붙이면 그래프는 바뀌지만 detector에는 여전히 25%가 도달한다. 전체 optical depth가 같기 때문이다.')]
    ];
    const steps = states.map(([front, back, value, duration, caption], i) => ({
        params: { front, second: back }, nodes, duration, caption,
        expect: [
            { target: 'intensity', equals: value },
            { target: 'signal', equals: [front, 817 - 2.78 * value], tolerance: .1 },
            ...(i === 3 ? [{ target: 'intensity', at: .5, equals: 25 }] : [])
        ]
    }));
    return { title, languages: ['en','ko'], appearance: 'auto',
        scenes: [{ title, bare: true, derive, steps }] };
};
