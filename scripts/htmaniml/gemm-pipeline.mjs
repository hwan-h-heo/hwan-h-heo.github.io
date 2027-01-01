// A legacy register-fed GEMM. The bars are illustrative, not measured cycles.
// Three K tiles, four register fragments per tile. The two scales below are
// always tied to the selected compute interval in the upper schedule.
export default ({ rect, text, line, polyline, circle }) => {
    const tr = (en, ko) => ({ en, ko });
    const title = tr('Double buffering in GEMM', 'GEMM의 double buffering');
    const paint = ['#137c70', '#a9501c', '#4068bb'];
    const appearance = {
        [paint[0]]: ['#087466', '#63ddc2'],
        [paint[1]]: ['#a44d15', '#ffb467'],
        [paint[2]]: ['#385caa', '#98baff']
    };
    const x0 = 355, unit = 195, x1 = x0 + 6 * unit;
    const size = x1 - x0, N = 4, frag = size / (N + 1);
    const loadY = 178, computeY = 297, writeY = 491, readY = 637, mmaY = 796;
    const range = count => Array.from({ length: count }, (_, i) => i);
    const label = (id, x, y, s, size, fill = '$ink', extra = {}) =>
        text(id, x, y, s, { align: 'middle', weight: 660, size, fill, ...extra });
    const row = (id, y, name, fill) => label(id, x0 - 25, y, name, 39, fill, { align: 'end' });
    const stroke = (color, width = 3, opacity = 1) => ({ stroke: color, strokeWidth: width, opacity });
    const bar = (id, x, y, w, color, word, strength = 1, h = 91, track = false) => [
        rect(id, x + 5, y - h / 2, w - 10, h, {
            fill: color, stroke: 'none', rx: 10, opacity: track ? .06 : .13 * strength
        }),
        !track && rect(id + '-edge', x + 5, y - h / 2, w - 10, h, {
            fill: 'none', rx: 10, ...stroke(color, 3.3, strength)
        }),
        !track && label(id + '-word', x + w / 2, y, word, 46, color, { opacity: strength })
    ];
    // Phase 1 moves the second tile first. The third follows into the space
    // it vacates. Once phase 2 lands, each subsequent tile needs just one slot.
    function overview(phase, active, focus = -1) {
        const center = x0 + (1.5 + active) * unit;
        const left = center - unit / 2, right = center + unit / 2;
        return [
            row('load-label', loadY, 'Load'),
            row('compute-label', computeY, 'Compute'),
            ...range(7).map(j => line('tick-' + j, x0 + j * unit, 116,
                x0 + j * unit, 358, { ...stroke('$muted', 2, .36), dash: '8 10' })),
            rect('selected', left - 4, 114, unit + 8, 247, {
                fill: '$ink', opacity: .045, rx: 8, stroke: 'none'
            }),
            rect('lens', left - 4, 114, unit + 8, 247, {
                ...stroke('$ink', 4), fill: 'none', rx: 8
            }),
            ...range(3).flatMap(i => {
                const offset = (2 * i - Math.min(phase, i)) * unit;
                const x = x0 + offset;
                return [
                    bar('load-' + i, x, loadY, unit, paint[i], 'Tile ' + i, 1, 83),
                    bar('compute-' + i, x + unit, computeY, unit, paint[i], 'Tile ' + i, 1, 83)
                ];
            }),
            !phase && label('empty-slot', center, loadY, 'idle', 42, '$muted'),
            line('lens-left', left - 4, 361, x0 + 5, 425, stroke('$muted', 2.6, .67)),
            line('lens-right', right + 4, 361, x1 - 5, 425, stroke('$muted', 2.6, .67)),
            focus >= 0 && rect('zoom-slot', x0 + focus * frag, 571, frag, 293, {
                fill: '$ink', stroke: 'none', rx: 10, opacity: .058
            })
        ];
    }

    // Show the common time window, then separate the two rows into fragments.
    // A register load is one column ahead of the instruction that consumes it.
    function detail(tile, split, highlight = -1) {
        const color = paint[tile], readWidth = N * frag;
        return [
            row('read-label', readY, 'SMEM → Reg.'),
            row('mma-label', mmaY, 'MMA'),
            // Retain each continuous track while the individual fragments appear.
            bar('buffer-' + tile, x0, readY, readWidth, color, 'Tile ' + tile + ' · Buffer ' + tile, 1, 91, split),
            bar('math-' + tile, x0 + frag, mmaY, readWidth, color, 'Tile ' + tile, 1, 91, split),
            split && [
                label('read-bank', x1 - frag / 2, readY, 'Buffer ' + tile, 39, color),
                ...range(N).map(i => {
                    const read = 'read-' + tile + '-' + i, use = 'use-' + tile + '-' + i;
                    const x = x0 + i * frag;
                    const strong = highlight < 0 || highlight === i;
                    return [
                        bar(read, x, readY, frag, color, 'frag ' + i, strong ? 1 : .47),
                        bar(use, x + frag, mmaY, frag, color, 'frag ' + i, strong ? 1 : .47),
                        polyline('dependency-' + tile + '-' + i, [
                            [x + .73 * frag, readY + 50], [x + 1.27 * frag, mmaY - 53]
                        ], { ...stroke(color, strong ? 4 : 3, strong ? .95 : .40), arrow: true })
                    ];
                })
            ]
        ];
    }

    function schedule(phase, split, { tile = 0, highlight = -1, focus = -1, swapping = false } = {}) {
        const name = !phase ? 'Single buffering' : swapping ? 'Buffer swap' :
            tile ? 'Next iteration' : split ? 'Register prefetch' : 'Double buffering';
        const incoming = tile + 1, slot = incoming % 2;
        return [
            label('header', 70, 58, name, 59, '$ink', { align: 'start', weight: 740 }),
            label('time', 1392, 58, tr('Time (not to scale)', '시간 (개념도)'), 38, '$muted', { align: 'end' }),
            polyline('time-arrow', [[1420, 58], [1520, 58]], { ...stroke('$muted', 4), arrow: true }),
            overview(phase, tile, focus),
            row('global-label', writeY, 'Global → SMEM'),
            !phase ? [
                rect('waiting', x0 + 5, writeY - 45, size - 10, 90,
                    { ...stroke('$muted', 3, .6), dash: '11 10', fill: 'none', rx: 10 }),
                label('wait', x0 + size / 2, writeY,
                    tr('Tile 1 waits for Buffer 0', 'Buffer 0이 빌 때까지 Tile 1은 대기'), 45, '$muted')
            ] : !swapping && bar('buffer-' + incoming, x0, writeY, size, paint[incoming],
                'Tile ' + incoming + ' · Buffer ' + slot),
            detail(tile, split, highlight),
            phase === 2 && !swapping && [
                line('ready', x1 + 16, 437, x1 + 16, 854, { ...stroke('$muted', 3), dash: '8 10' }),
                circle('ready-dot', x1 + 16, writeY, 9, { fill: paint[incoming] })
            ]
        ];
    }

    const steps = [
        {
            nodes: schedule(0, false),
            caption: tr('One shared buffer holds tile 0. In this serial schedule, tile 1 has to wait.',
                '하나뿐인 shared buffer에 Tile 0이 들어 있다. 이 순차 실행에서는 Tile 1이 기다린다.'),
            expect: [{ target: 'load-1-word', contains: 'Tile 1' }, { target: 'empty-slot', visible: true }]
        },
        {
            duration: 2350,
            beats: [{ at: .47, nodes: schedule(1, false) }],
            nodes: schedule(2, false),
            caption: tr('While tile 0 feeds the MMA instructions, tile 1 loads into the other shared buffer.',
                'Buffer 0의 Tile 0으로 MMA를 실행하는 동안 Buffer 1에 Tile 1을 미리 읽어 둔다.'),
            expect: [{ target: 'load-1-edge', distanceTo: 'compute-0-edge', equals: computeY - loadY, tolerance: 2 }, { target: 'buffer-1-word', contains: 'Buffer 1' }]
        },
        {
            duration: 2950,
            beats: [
                { at: .31, nodes: schedule(2, true) },
                { at: .50, nodes: schedule(2, true, { highlight: 0 }) },
                { at: .73, nodes: schedule(2, true, { highlight: 1 }) }
            ],
            nodes: schedule(2, true, { focus: 2 }),
            caption: tr('MMA uses fragment 1 while fragment 2 enters registers. The arrows show the dependency for each fragment.',
                'MMA가 fragment 1을 쓰는 동안 fragment 2를 register로 가져온다. 화살표는 같은 fragment의 이동을 보여 준다.'),
            expect: [{ target: 'read-0-2-word', contains: 'frag 2' }, { target: 'use-0-1-word', contains: 'frag 1' },
                { target: 'read-0-2-edge', distanceTo: 'use-0-1-edge', equals: mmaY - readY, tolerance: 2 }]
        },
        {
            duration: 2750,
            beats: [
                { at: .20, nodes: schedule(2, true, { highlight: 3 }) },
                { at: .60, nodes: schedule(2, false, { tile: 1, swapping: true }) }
            ],
            nodes: schedule(2, true, { tile: 1 }),
            caption: tr('After tile 1 is ready and reads of tile 0 finish, the buffers trade roles. Tile 2 can now fill buffer 0.',
                'Tile 1이 준비되고 Tile 0을 다 읽으면 두 buffer가 역할을 바꾼다. 이제 Buffer 0에 Tile 2가 들어간다.'),
            expect: [{ target: 'buffer-2-word', contains: 'Buffer 0' }, { target: 'read-bank', contains: 'Buffer 1' }]
        }
    ];
    return { title, languages: ['en', 'ko'], appearance, scenes: [{ id: 'pipeline', title, bare: true, steps }] };
};
