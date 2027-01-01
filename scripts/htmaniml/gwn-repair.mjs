// Schematic of the article's open contour and the two sign assignments.
// The notch illustrates the local classification error in the source example.
export default ({ path, line, circle, text, frame2d }) => {
    const title = { en: 'Classifying a gap in a mesh', ko: '구멍이 난 mesh 의 내부와 외부' };
    const outline = 'M -25 65 A 25 25 0 0 0 25 65 V -135 A 80 80 0 0 1 185 -135 V 65 ' +
        'A 185 185 0 0 1 -185 65 V -135 A 80 80 0 0 1 -25 -135 V -60';
    const labels = ['Open contour', 'Pseudo normal', 'GWN'];
    const column = i => 285 + i * 515;
    const draw = step => [
        labels.map((label, i) => {
            const id = 'shape-' + i;
            const visible = i <= step;
            const ink = i === 1 ? '$accent2' : '$accent';
            return frame2d(id, [
                text(id + '-label', 0, -333, label, { size: 51, align: 'middle', weight: 600, fill: visible ? '$ink' : '$muted' }),
                i > 0 && path(id + '-inside', outline + (i === 1 ? ' L -80 3 L -25 65 Z' : ' Z'),
                    { fill: ink, stroke: 'none', opacity: visible ? .24 : 0 }),
                path(id + '-outline', outline, {
                    stroke: i && visible ? ink : '$muted', fill: 'none', strokeWidth: 8, opacity: visible ? 1 : .34
                }),
                i === 1 && path('notch', 'M -25 -60 L -80 3 L -25 65',
                    { stroke: '$accent2', fill: 'none', strokeWidth: 5, opacity: visible ? 1 : 0 }),
                i === 2 && line('closure', -25, -60, -25, 65,
                    { stroke: '$accent', strokeWidth: 6, dash: '10 11', opacity: visible ? 1 : 0 }),
                i === 0 && [-60, 65].map(y => circle('endpoint-' + y, -25, y, 10, { fill: '$accent2' }))
            ], { x: column(i), y: 480 });
        }),
        circle('focus', column(step) - 38, 483, 92, {
            stroke: step === 2 ? '$accent' : '$accent2', strokeWidth: 4, fill: 'none', dash: '10 10', span: .8
        })
    ];
    const captions = [
        ['A break in the inner wall leaves the contour open. How should we classify points next to the gap?',
            '안쪽 벽이 끊어져 윤곽선이 열려 있다. 이 틈 주변의 점은 어떻게 판별할까?'],
        ['In this example, the nearest pseudo normal misclassifies a wedge of the interior as outside.',
            '이 예에서는 가장 가까운 곳의 pseudo normal 을 사용하면 안쪽의 쐐기 모양 영역을 바깥으로 잘못 판별한다.'],
        ['The winding number takes the whole contour into account. The interior extends up to the gap.',
            'Winding number 는 윤곽선 전체를 고려하므로 틈 바로 옆까지 내부로 판별한다.']
    ];
    const steps = captions.map(([en, ko], i) => ({
        nodes: draw(i), caption: { en, ko }, duration: 1450,
        expect: [{ target: 'focus', equals: [column(i) - 38, 483] }]
    }));
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, steps }] };
};
