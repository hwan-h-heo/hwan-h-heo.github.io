export default ({ circle, line, polyline, math, tex }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('One training pair', '한 쌍의 training sample');
    const derive = {};
    const contours = (id, x, y, color, r, aspect) => [1, 2, 3, 4].map(k =>
        polyline(id + k, Array.from({ length: 73 }, (_, i) => {
            const a = i * Math.PI / 36;
            return [x + r * k * Math.cos(a), y + r * k * aspect * Math.sin(a)];
        }), { stroke: color, strokeWidth: 3, opacity: 0.64 - k * 0.1, fill: color }));
    const dot = (id, x, y, fill) => circle(id, x, y, 21, { fill, stroke: '$bg', strokeWidth: 6 });
    function drawing(k) {
        return [
            contours('p', 243, 530, '$muted', 40, 0.92),
            contours('q', 1357, 186, '$accent', 37, 0.78),
            contours('r', 1357, 549, '$accent', 29, 1.22),
            math('start', 225, 287, 'x_0=(-1,0)', { ...mid, size: 60 }),
            math('end', 1335, 351, 'x_1=(2,1)', { ...mid, size: 60 }),
            line('pair', 260, 540, 1340, 180, { stroke: '$muted', dash: '12 15', strokeWidth: 5 }),
            dot('source', 260, 540, '$ink'), dot('target', 1340, 180, '$accent'),
            dot('sample', k ? 800 : 260, k ? 360 : 540, '$ink'),
            k > 0 && math('position', 765, 190, tex`x_{1/2}=(0.5,0.5)`, { ...mid, size: 60, delay: 0.6 }),
            k >= 2 && [
                line('velocity', 800, 360, 1115, 255, { stroke: '$accent', strokeWidth: 7, arrow: true }),
                line('prediction', 800, 360, 1115, 465, { stroke: '$accent2', strokeWidth: 7, arrow: true }),
                ...[-1, 1].map((sign, i) => polyline('head' + i, [
                    [1115, 360 + sign * 105], [1085, 360 + sign * 111],
                    [1076, 360 + sign * 81], [1115, 360 + sign * 105]
                ], { fill: i ? '$accent2' : '$accent', stroke: 'none' })),
                line('error', 1115, 255, 1115, 465, { stroke: '$ink', dash: '10 10', strokeWidth: 4, delay: 0.43 }),
                math('u', 530, 620, 'u=(3,1)', { size: 64, fill: '$accent' }),
                math('v', 863, 620, tex`v_\theta=(3,-1)`, { size: 64, fill: '$accent2' })
            ],
            math('loss', 800, 788, [tex`x_0\sim p_0,\qquad x_1\sim p_1`,
                tex`x_t=(1-t)x_0+tx_1`, tex`\|v_\theta-u\|^2=0^2+(-2)^2=4`][k],
                { ...mid, size: 72, morph: false, delay: k === 2 ? 0.56 : 0 })
        ];
    }
    const steps = [
        L('Draw one noise sample and one data sample. Here we use a linear path.', '노이즈와 데이터에서 한 점씩 뽑는다. 여기서는 두 점을 직선으로 잇는다.'),
        L('For a sampled time of 0.5, interpolation gives the network input directly.', '시간을 0.5로 뽑았다면 보간만으로 신경망의 입력을 구할 수 있다.'),
        L('The prediction misses the target by 2 vertically, so this sample contributes 4 to the squared loss.', '예측과 목표 속도의 수직 성분이 2만큼 다르므로 이 샘플의 제곱 오차는 4다.')
    ].map((caption, k) => ({
        caption, nodes: drawing(k), duration: 1380,
        expect: k === 2 ? [{ target: 'loss', contains: '=4' }] : [{ target: 'sample', equals: k ? [800, 360] : [260, 540] }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-training', bare: true, title, steps, derive }] };
};
