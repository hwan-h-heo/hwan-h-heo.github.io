// Follow a single image sample as its three projected Gaussians separate in depth.
export default ({ rect, path, line, polyline, math, tex, text, group, numberText, circle }) => {
    const title = { en: 'Blending three Gaussians at one pixel', ko: '한 pixel 에서 세 Gaussian 을 합성하는 과정' };
    const center = { align: 'middle' };
    const ink = '#080c16';
    const rgb = channels => '#' + channels.map(value => Math.round(value).toString(16).padStart(2, '0')).join('');
    const layers = [
        { color: [255, 116, 83], direction: -151, major: 2.15, minor: 1.26 },
        { color: [87, 176, 255], direction: -30, major: 2.50, minor: 1.38 },
        { color: [255, 201, 63], direction: 90, major: 2.35, minor: 1.32 }
    ];
    // One standard deviation from each mean in Mahalanobis distance.
    const opacity = 0.5 * Math.exp(0.5);
    const response = radius => opacity * Math.exp(-radius * radius / 2);
    const sample = response(1);
    const states = [{ T: 1, color: [0, 0, 0] }];
    for (const layer of layers) {
        const { T, color } = states.at(-1);
        layer.weight = T * sample;
        states.push({
            T: T * (1 - sample),
            color: color.map((value, channel) => value + layer.weight * layer.color[channel])
        });
    }

    // Affine projection of a 16 × 16 tile. The same pixel (7, 7) is marked on each copy.
    const column = i => 300 + 500 * i;
    const origin = (i, split) => split ? [column(i), 282 - i * 19] : [426, 426];
    const plot = (layer, i, split) => {
        const [x, y] = origin(i, split);
        const point = (u, v) => split ? [x + 21 * u, y + 5 * u + 23 * v] : [x + 48 * u, y + 48 * v];
        const box = (lo, hi) => [[lo, lo], [hi, lo], [hi, hi], [lo, hi], [lo, lo]].map(p => point(...p));
        const grid = [];
        for (let t = -7.5; t <= 8.5; t++) {
            grid.push('M', ...point(t, -7.5), 'L', ...point(t, 8.5),
                      'M', ...point(-7.5, t), 'L', ...point(8.5, t));
        }
        const { major, minor } = layer;
        const angle = layer.direction * Math.PI / 180;
        const tilt = 0.305;
        const radius = 1 / Math.hypot(Math.cos(tilt) / major, Math.sin(tilt) / minor);
        const mx = radius * Math.cos(angle), my = radius * Math.sin(angle);
        const c = Math.cos(angle - tilt), s = Math.sin(angle - tilt);
        // Transform each control point, keeping the skew of both the grid and the ellipse.
        const ellipse = r => {
            const arc = (u, v) => point(mx + r * (c * major * u - s * minor * v),
                                        my + r * (s * major * u + c * minor * v))
                .map(n => +n.toFixed(1)).join(' ');
            const k = 0.552285;
            return `M ${arc(1, 0)} C ${arc(1, k)} ${arc(k, 1)} ${arc(0, 1)}
                C ${arc(-k, 1)} ${arc(-1, k)} ${arc(-1, 0)}
                C ${arc(-1, -k)} ${arc(-k, -1)} ${arc(0, -1)}
                C ${arc(k, -1)} ${arc(1, -k)} ${arc(1, 0)} Z`;
        };
        // Nested translucent contours reproduce the Gaussian at each sampled radius.
        const splat = [];
        let outside = 0;
        for (let band = 25; band >= 0; band--) {
            const value = response(band / 10);
            splat.push(path(`splat-${i}-${band}`, ellipse((band + 0.5) / 10), {
                fill: rgb(layer.color), opacity: (value - outside) / (1 - outside)
            }));
            outside = value;
        }
        return [
            polyline('plane-' + i, box(-7.5, 8.5), { fill: '#000000', stroke: '$muted',
                strokeWidth: 2, opacity: split || i === 2 ? 1 : 0 }),
            splat,
            path('contour-' + i, ellipse(1.65), {
                stroke: rgb(layer.color), strokeWidth: split ? 2.5 : 3, opacity: 0.9
            }),
            path('grid-' + i, grid.join(' '), {
                stroke: '#ffffff', strokeWidth: 1.6, opacity: split || i === 0 ? 0.17 : 0
            }),
            polyline('pixel-' + i, box(-0.5, 0.5), {
                stroke: '#ffffff', strokeWidth: split ? 5 : 6, opacity: split || i === 0 ? 1 : 0
            })
        ];
    };

    const drawing = (count, split) => {
        const done = count === 3;
        const here = states[count];
        const chip = split ? [1459, 763, 108] : [1200, 426, 228];
        const [cx, cy, side] = chip;
        const start = [75, 282 + 225 * 19 / 500];
        const cursor = count ? origin(count - 1, true) : start;
        const parts = [
            [2, 1, 0].map(i => plot(layers[i], i, split)),
            split && group('depth', [
                [0, 1, 2].map(i => {
                    const [x, y] = i ? origin(i - 1, true) : start;
                    const [u, v] = origin(i, true);
                    return line('ray-' + i, x + 20, y - 0.76, u - 20, v + 0.76,
                        { stroke: '#b5bcc8', strokeWidth: 3, dash: '12 12', arrow: true });
                }),
                circle('cursor', ...cursor, count ? 7 : 12, { fill: '#ffffff', stroke: ink, strokeWidth: 3 })
            ]),
            !split && [-1, 1].map(sign => line(sign < 0 ? 'zoom-top' : 'zoom-bottom', 453, 426 + sign * 24, cx - side / 2, cy + sign * side / 2,
                { stroke: '#9099a4', strokeWidth: 3 })),
            rect('result', cx - side / 2, cy - side / 2, side, side,
                { fill: split || done ? rgb(here.color) : '$bg', stroke: '$muted', strokeWidth: 3,
                  via: !split || !count ? [1600, 430] : undefined }),
            !split && !done && text('unknown', cx, cy, '?', { ...center, size: 125, weight: 600 }),
            math(split ? 'accumulator' : 'query', cx, split ? 859 : 248, tex`C(\mathbf{x})`, { ...center, size: split ? 54 : 82 }),
            layers.map(({ color, weight }, i) => {
                const x = split ? column(i) : 1000 + 200 * i;
                const y = split ? 570 : 684;
                const arc = offset => !split || !count ? [(1000 + 200 * i + column(i)) / 2 + offset, 1005] : undefined;
                return [
                    rect('swatch-' + i, x - 65, y - 23, 46, 46, { fill: rgb(color), via: arc(-42) }),
                    math('color-' + i, x - 1, y, tex`\mathbf{c}_${i + 1}`, { size: 66, via: arc(-1) }),
                    !split && done && math('weight-' + i, x, 783, String(weight), { ...center, size: 58 })
                ];
            }),
            !split && !done && math('opacity', 1200, 785, tex`g_i^{2D}(x)\,\alpha_i = ${sample}`, { ...center, size: 65 })
        ];
        if (!split) return parts;

        const left = 75, width = 1224, top = 719, height = 94;
        const edge = k => left + width * (1 - states[k].T);
        parts.push(
            rect('transmission', edge(count), top, width * here.T, height, { fill: '$line' }),
            math('remaining', edge(count) + width * here.T / 2, 858, tex`T_${count + 1}`, { ...center, size: 55, morph: false }),
            numberText('residual', edge(count) + width * here.T / 2, top + height / 2, here.T * 100,
                { ...center, size: 46, weight: 650, suffix: '%', precision: 1 })
        );
        for (let i = 0; i < layers.length; i++) {
            const { weight, color } = layers[i];
            const started = i < count;
            const length = width * weight;
            parts.push(
                math('factor-' + i, column(i), 655,
                    started ? tex`${states[i].T} \times ${sample} = ${weight}` : tex`g_${i + 1}^{2D}(x)\,\alpha_${i + 1} = ${sample}`,
                    { ...center, size: 56, maxWidth: 465, morph: false, fill: started ? '$ink' : '$muted' }),
                rect('portion-' + i, edge(i), top, started ? length : 0, height, { fill: rgb(color) }),
                started && text('percent-' + i, edge(i) + length / 2, top + height / 2, weight * 100 + '%',
                    { ...center, size: 46, fill: ink, weight: 650 })
            );
        }
        return parts;
    };

    const captions = [
        { en: 'Three splats overlap at the outlined pixel. Each has an effective opacity of 0.5 there.',
          ko: '흰 테두리로 표시한 pixel 에서 세 Gaussian 의 density 와 opacity 를 곱한 값은 모두 0.5이다.' },
        { en: 'The closest splat is on the left. The gray bar starts at 100% transmittance.',
          ko: '왼쪽이 camera 에 가장 가까운 Gaussian 이다. 회색 막대로 표시한 transmittance 는 처음에는 100%이다.' },
        { en: 'The first splat takes half the weight. Half remains for everything behind it.',
          ko: '첫 번째 Gaussian 의 weight 는 0.5이다. 그 뒤로는 절반만 투과된다.' },
        { en: 'The second splat takes half of the remaining 50%, so its weight is 25%.',
          ko: '두 번째 Gaussian 의 weight 는 남은 50%의 절반인 25%이다.' },
        { en: 'The third splat gets 12.5%. The last 12.5% reaches the black background.',
          ko: '세 번째 Gaussian 의 weight 는 12.5%이다. 남은 12.5%는 검은 배경의 몫이다.' },
        { en: 'At the same pixel, the nearest splat contributes four times the weight of the farthest.',
          ko: '같은 pixel 에서 가장 가까운 Gaussian 의 weight 는 가장 먼 Gaussian 의 네 배이다.' }
    ];

    const steps = [
        { nodes: drawing(0, false), caption: captions[0] },
        { nodes: drawing(0, true), caption: captions[1], duration: 1650,
          timeline: { tracks: [
              { target: ['unknown', 'query', 'opacity', 'zoom-top', 'zoom-bottom'], to: 225 },
              { target: '$depth', from: 920 },
              { target: ['transmission', 'residual', 'remaining', 'accumulator', 'factor-0', 'factor-1', 'factor-2'], from: 1210 }
          ] },
          expect: [{ target: 'residual', equals: 100 }] }
    ];
    for (let i = 0; i < 3; i++) {
        const expected = ['50%', '25%', '12.5%'][i];
        steps.push({
            nodes: drawing(i + 1, true), caption: captions[i + 2], duration: 1280,
            timeline: { tracks: [
                { target: 'cursor', to: 460 },
                { target: 'factor-' + i, from: 210, to: 670 },
                { target: ['portion-' + i, 'transmission', 'remaining', 'residual', 'result'], from: 530, to: 1150 },
                { target: 'percent-' + i, from: 990 }
            ] },
            expect: [
                { target: 'cursor', at: [0.4, 1], equals: [[300, 282], [800, 263], [1300, 244]][i] },
                { target: 'percent-' + i, equals: expected },
                { target: 'residual', equals: parseFloat(expected) },
                { target: 'portion-' + i, anchor: 'right', distanceTo: { target: 'transmission', anchor: 'left' },
                  at: [0.45, 0.6, 0.8, 1], equals: 0 }
            ]
        });
    }
    steps.push({
        nodes: drawing(3, false), caption: captions[5], duration: 1500,
        timeline: { tracks: [
            { target: ['factor-0', 'factor-1', 'factor-2', '$depth', 'remaining', 'residual', 'transmission',
                'portion-0', 'portion-1', 'portion-2', 'percent-0', 'percent-1', 'percent-2', 'accumulator'], to: 250 },
            { target: ['zoom-top', 'zoom-bottom', 'query', 'weight-0', 'weight-1', 'weight-2'], from: 1060 }
        ] },
        expect: [{ target: 'weight-0', equals: '0.5' }, { target: 'weight-2', equals: '0.125' }]
    });
    return { title, appearance: 'auto', languages: ['en', 'ko'], scenes: [{ id: 'pixel', title, bare: true, steps }] };
};
