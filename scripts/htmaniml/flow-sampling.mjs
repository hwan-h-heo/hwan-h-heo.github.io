export default ({ line, circle, math, numberText, polyline, tex, expr }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('One draw, one conditional path', '하나의 sample 과 conditional path');
    const { add, sub, mul } = expr;
    const derive = { x: add(-1, mul(3, 't')), cursor: add(305, mul(1020, 't')) };
    const y = v => 390 - 110 * v;
    // The fan gives context for a fixed endpoint, with one common time slice.
    const fan = Array.from({ length: 53 }, (_, i) => {
        const v = (i - 26) / 11;
        return line('ray' + i, 305, y(v), 1325, y(2), {
            stroke: '$muted', strokeWidth: 3, opacity: 0.12 + 0.28 * Math.exp(-v * v / 2)
        });
    });
    const curve = Array.from({ length: 101 }, (_, i) => {
        const z = i / 20 - 2.5;
        return [266 - 170 * Math.exp(-z * z / 2), y(z)];
    });
    const nodes = [
        polyline('density', curve, { stroke: '$muted', strokeWidth: 5 }),
        line('baseline', 266, 115, 266, 665, { stroke: '$line', strokeWidth: 3 }),
        fan,
        line('path', 305, y(-1), 1325, y(2), { stroke: '$accent', strokeWidth: 8 }),
        line('slice', 0, 145, 0, 685, { stroke: '$ink', dash: '9 11', strokeWidth: 3,
            bind: { x1: 'cursor', x2: 'cursor' } }),
        math('noise', 173, 79, 'p_0', { ...mid, size: 65 }),
        math('target', 1350, 98, 'x_1=2', { ...mid, size: 64 }),
        circle('end', 1325, y(2), 16, { fill: '$bg', stroke: '$ink', strokeWidth: 6 }),
        circle('sample', 0, 0, 23, { fill: '$accent', stroke: '$bg', strokeWidth: 6,
            bind: { x: 'cursor', y: sub(390, mul(110, 'x')) } }),
        numberText('time', 365, 788, 0, { ...mid, size: 72, inlineMath: true, prefix: '$t=$ ',
            precision: 2, bind: { number: 't' } }),
        numberText('value', 1004, 788, 0, { ...mid, size: 72, inlineMath: true, prefix: '$x_t=3t-1=$ ',
            fill: '$accent', precision: 2, bind: { number: 'x' } })
    ];
    const captions = [
        L('Fix the target at 2 and draw −1 from the noise distribution.', '목표를 2로 고정하고 노이즈 분포에서 −1을 뽑았다.'),
        L('On this linear path, the midpoint is 0.5. The same formula works for every noise sample.', '이 직선 경로의 중간값은 0.5다. 다른 노이즈 샘플에도 같은 보간식을 쓸 수 있다.'),
        L('At the final time the noise coefficient vanishes. Every path here ends at 2.', '마지막에는 노이즈의 계수가 0이 되어 모든 경로가 2에서 끝난다.')
    ];
    const steps = [0, 0.5, 1].map((t, i) => ({
        caption: captions[i], params: { t }, duration: 1460, nodes,
        expect: [{ target: 'value', equals: [-1, 0.5, 2][i] },
            { target: 'sample', equals: [305 + 1020 * t, 500 - 330 * t] }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-sampling', bare: true, title, steps, derive }] };
};
