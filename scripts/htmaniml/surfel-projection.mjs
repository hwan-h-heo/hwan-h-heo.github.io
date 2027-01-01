// One surfel observed from above and by a pinhole at the origin.
// P(u,v) = (s_u u cos θ, s_v v, z₀ + s_u u sin θ). The two samples are
// one standard deviation away from the center in opposite directions.
export default ({ circle, line, polyline, text, math, numberText, expr }) => {
    const { add, sub, mul, div, sin, cos } = expr;
    const title = {
        en: 'How a tilted surfel projects onto the image plane',
        ko: 'Surfel의 기울기에 따라 달라지는 perspective projection'
    };
    const su = 2.5, sv = 1.7, z0 = 4, f = 352, scale = 102;
    const center = [403, 389], image = [1200, 389];
    const elevation = Math.asin(0.67);
    const eye = [center[0], center[1] + scale * z0 * Math.sin(elevation)];
    const derive = {
        width: mul(su, cos('angle')),
        depth: mul(su, sin('angle')),
        uAxis: [mul(scale, 'width'), mul(-scale * Math.sin(elevation), 'depth')],
        zA: sub(z0, 'depth'), zB: add(z0, 'depth'),
        pixelsA: div(mul(f, 'width'), 'zA'), pixelsB: div(mul(f, 'width'), 'zB')
    };
    const map = (right, u, v) => right
        ? add(image, mul(div(f, add(z0, mul(u, 'depth'))), [mul(u, 'width'), -sv * v]))
        : add(center, mul(u, 'uAxis'), [0, -scale * Math.cos(elevation) * sv * v]);
    const dot = (id, position, r, fill) =>
        circle(id, 0, 0, r, { fill, stroke: '$bg', strokeWidth: 4, bind: { position } });
    const segment = (id, from, to, stroke, strokeWidth, style = {}) =>
        line(id, 0, 0, 0, 0, { stroke, strokeWidth, ...style, bind: { from, to } });
    const label = (id, position, value, fill, size = 49) =>
        math(id, 0, 0, value, { size, align: 'middle', fill, bind: { position } });
    const samples = [['A', -1, '$accent2'], ['B', 1, '$accent']];
    const plane = (right, origin, prefix) => {
        const point = (u, v) => map(right, u, v);
        // Every ring has its own perspective center. Scaling a single
        // projected ellipse around p_k would give the wrong inner contours.
        const ring = radius => Array.from({ length: 49 }, (_, i) => {
            const t = 2 * Math.PI * i / 48;
            return point(radius * Math.cos(t), radius * Math.sin(t));
        });
        const border = [[-1,-1], [1,-1], [1,1], [-1,1], [-1,-1]];
        return [
            !right && polyline('patch', [], {
                stroke: '$muted', strokeWidth: 3, fill: '$surface', opacity: .7,
                bind: { points: border.map(([u,v]) => point(u,v)) }
            }),
            [1, .8, .6, .4, .2].map((r, i) => polyline(prefix + '-ring' + i, [], {
                fill: '$accent', stroke: 'none', opacity: .08 + i * .025, bind: { points: ring(r) }
            })),
            polyline(prefix + '-outline', [], {
                fill: 'none', stroke: '$accent', strokeWidth: 4, bind: { points: ring(1) }
            }),
            segment(prefix + '-v', point(0,-1), add(origin, [0, 85]), '$muted', 3, { dash: '8 9' }),
            right && segment('pixel-v-top', point(0,1), origin, '$muted', 3, { dash: '8 9' }),
            !right && segment('tangent-v', origin, point(0,1), '$ink', 5, {arrow:true}),
            !right && label('v-scale', add(point(0,1), [0,-68]), 's_v t_v', '$ink'),
            !right && label('u-scale', add(point(.45,0), [0,-51]), 's_u t_u', '$ink', 44),
            samples.map(([id, sign, color]) => [
                segment(prefix + '-u-' + id, origin, point(sign,0), color, 8),
                dot(prefix + id, point(sign,0), 16, color),
                label(prefix + '-label-' + id, add(point(sign,0), [sign * 42, 2]), id, color, 50)
            ]),
            dot(prefix + '-origin', origin, 14, '$ink'),
            label(prefix + '-center', add(origin, [0,52]), 'p_k' + (right ? "^{\\prime}" : ''), '$ink')
        ];
    };
    const nodes = [
        text('left', 403, 72, 'Tangent frame (u, v)', { size: 51, weight: 660, align: 'middle' }),
        text('right', 1200, 72, 'Image frame (x, y)', { size: 51, weight: 660, align: 'middle' }),
        line('divider', 800, 45, 800, 852, {stroke: '$line', strokeWidth: 2}),
        Array.from({length: 13}, (_, i) => line('x'+i, 900+50*i, 139, 900+50*i, 639, {stroke:'$line', strokeWidth:2})),
        Array.from({length: 11}, (_, i) => line('y'+i, 900, 139+50*i, 1500, 139+50*i, {stroke:'$line', strokeWidth:2})),
        samples.map(([id, sign, color]) => segment('ray'+id, eye, map(false, sign, 0), color, 3, {dash:'10 9'})),
        segment('ray-center', eye, add(center, [0,85]), '$muted', 2, {dash:'8 9'}),
        plane(false, center, 'world'), plane(true, image, 'pixel'),
        dot('eye', eye, 15, '$ink'),
        text('camera', eye[0], eye[1]+53, 'Camera', {align:'middle', size:39, weight:600, fill:'$muted'}),
        samples.map(([id, sign, color]) => {
            const endpoint = map(true, sign, 0);
            const q = add(endpoint, [0, 320]);
            return [
                segment('guide'+id, endpoint, q, color, 2, {opacity:.55, dash:'8 10'}),
                segment('width'+id, add(image,[0,320]), q, color, 6),
                segment('tick'+id, add(q,[0,-12]), add(q,[0,12]), color, 5),
                label('depth'+id, [324+sign*176, 828], 'z_'+id+'=', color, 55),
                numberText('value'+id, 399+sign*176, 828, 0, {size:52, precision:1, fill:color, bind:{number:'z'+id}}),
                // Keep the three-digit offset clear of the inline replay control on phones.
                label('dist'+id, [1040+sign*142, 828], id, color, 52),
                numberText('span'+id, 1084+sign*142, 828, 0, {size:52, precision:0, suffix:' px', fill:color, bind:{number:'pixels'+id}})
            ];
        }),
        line('tick-center', 1200, 693, 1200, 725, {stroke:'$ink', strokeWidth:5})
    ];
    const theta = Math.asin(.8);
    const steps = [
        [theta, 2, 6, 264, 88,
            'A and B are equally far from the surfel center. A has one third the depth of B, so its projected offset is three times as large.',
            'Surfel의 중심에서 A와 B까지의 거리는 같다. A의 depth가 B의 1/3이라 image frame에서는 A가 중심에서 세 배 더 멀다.'],
        [0, 4, 4, 220, 220,
            'Turn the surfel parallel to the image plane. Both points now have depth 4 and project 220 pixels from the center.',
            'Surfel을 image plane과 평행하게 두면 두 점의 depth가 모두 4가 된다. 중심에서 양쪽으로 220 px씩 떨어진다.'],
        [-theta, 6, 2, 88, 264,
            'Tilt it the other way. The same B now lies at depth 2, and its image moves 264 pixels from the projected center.',
            '반대로 기울이면 이번엔 B의 depth가 2가 된다. Image frame에서 중심과 B 사이의 거리는 264 px로 늘어난다.']
    ].map(([angle, za, zb, a, b, en, ko], i) => ({
        nodes, params: {angle}, duration: 2450, caption: {en,ko},
        expect: [
            {target:'valueA', equals:za}, {target:'valueB', equals:zb},
            {target:'spanA', equals:a}, {target:'spanB', equals:b},
            {target:'pixelA', equals:[1200-a,389]}, {target:'pixelB', equals:[1200+b,389]},
            {target:'widthA', anchor:'end', distanceTo:{target:'pixelA'}, equals:320, at:i?[.25,.5,.75,1]:1}
        ]
    }));
    return {title, appearance:'auto', languages:['en','ko'], scenes:[{id:'surfel', title, bare:true, derive, steps}]};
};
