// Lift the argument continuously, starting from the positive real axis.
export default ({ circle, line, polyline, math, numberText, expr }) => {
    const title = { en: 'Following the argument around the unit circle', ko: 'Unit circle 을 따라 변하는 argument' };
    const { add, mul, sin, cos } = expr;
    const x = 425, y = 450, r = 290;
    const polar = (radius, t) => [add(x, mul(radius, cos(t))), add(y, mul(-radius, sin(t)))];
    const derive = { angle: mul('degrees', Math.PI / 180), z: polar(r, 'angle') };
    const arc = radius => Array.from({ length: 97 }, (_, i) => polar(radius, mul(i / 96, 'angle')));
    const axis = { stroke: '$muted', strokeWidth: 3.5, arrow: true };
    const nodes = [
        circle('unit', x, y, r, { fill: 'none', stroke: '$line', strokeWidth: 6 }),
        line('real', 65, y, 791, y, axis), line('imaginary', x, 818, x, 78, axis),
        math('re', 798, 504, '\\Re', { size: 55 }), math('im', 475, 89, '\\Im', { size: 55 }),
        polyline('sweep', [], { fill: '$accent', stroke: 'none', opacity: .12, bind: { points: [[x, y], ...arc(r)] } }),
        polyline('trace', [], { stroke: '$accent', strokeWidth: 9, bind: { points: arc(r) } }),
        polyline('angle', [], { stroke: '$accent', strokeWidth: 5, arrow: true, bind: { points: arc(112) } }),
        line('ray', x, y, 0, 0, { stroke: '$accent2', strokeWidth: 6, bind: { to: 'z' } }),
        circle('origin', x, y, 9, { fill: '$ink' }),
        circle('point', 0, 0, 17, { fill: '$accent2', stroke: '$bg', strokeWidth: 5, bind: { position: 'z' } }),
        math('polar', 1190, 245, 'w=e^{i\\theta}', { align: 'middle', size: 93 }),
        math('modulus', 1190, 450, '\\ln |w|=0', { align: 'middle', size: 69, fill: '$muted' }),
        math('angle-label', 1150, 645, '\\theta =', { align: 'end', size: 80 }),
        numberText('degrees', 1180, 645, 0, { bind: { number: 'degrees' }, precision: 0, suffix: '°', size: 80, weight: 600, fill: '$accent' })
    ];
    const steps = [
        [0, 'The orange vector starts on the positive real axis.',
            '주황색 벡터는 양의 실수축에서 출발한다.'],
        [180, 'At the negative real axis the angle reaches π. The length still equals one.',
            '음의 실수축에 이르면 편각은 π가 된다. 벡터의 길이는 여전히 1이다.'],
        [270, 'Track the angle continuously across the negative real axis. It reaches 270° instead of resetting to −90°.',
            '음의 실수축을 지나서도 각도를 연속으로 세면 −90°가 아니라 270°가 된다.'],
        [360, 'The vector returns to its starting direction after a full turn. Its angle has increased by 2π.',
            '한 바퀴 돌아 처음 방향으로 돌아오면 편각은 2π만큼 증가해 있다.']
    ].map(([degrees, en, ko], i) => ({
        params: { degrees }, duration: 1700, caption: { en, ko }, nodes,
        expect: [{ target: 'degrees', equals: degrees }, { target: 'ray', anchor: 'end', distanceTo: 'point', equals: 0, at: i ? [.25, .5, .75, 1] : 1 }]
    }));
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, derive, steps }] };
};
