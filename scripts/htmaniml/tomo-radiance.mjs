// Front-to-back compositing. At each depth stop, let the background account
// for the transmittance left after the part of the ray already integrated.
import { rayStudy, pair } from './tomo-transmission.mjs';

export default api => {
    const { expr: { add, sub, mul, min, max }, rect } = api;
    const { apparatus, derive, eq, numberText, start, exit, second, end } = rayStudy(api, false);
    const title = pair('How much of each layer reaches the camera?', '각 layer의 색은 얼마나 보일까?');
    const k = 1240, left = 180, barY = 631, barHeight = 159;
    const weights = [
        ['w1', '$accent', 'c_1', left, 410],
        ['w2', '$accent2', 'c_2', add(left, mul(k, 'w1')), 829],
        ['through', '$muted', 'c_{\\mathrm{bg}}', add(left, mul(k, add('w1', 'w2'))), 1248]
    ];
    const nodes = [
        ...apparatus,
        eq('output', 187, 490, 'C=', { size: 78 }),
        eq('plus1', 659, 490, '+', { size: 71 }),
        eq('plus2', 1078, 490, '+', { size: 71 }),
        ...weights.flatMap(([w, fill, tex, x, mid]) => [
            numberText('weight-' + w, mid, 490, 0, { size: 77, precision: 2, weight: 650,
                align: 'middle', fill, bind: { number: w } }),
            eq('color-' + w, mid + 97, 490, tex, { size: 76, fill, align: 'start' }),
            rect('bar-' + w, 0, barY, 1, barHeight, { fill, bind: { x, w: mul(k, w) } }),
            eq('part-' + w, 0, barY + barHeight/2, tex, { size: 74, fill: '$bg',
                bind: { x: add(x, mul(k/2, w)), opacity: min(1, max(0, sub(mul(15, w), 1))) } })
        ])
    ];
    const stages = [
        [start, 0, 0, 0, pair('Before the ray hits either layer, only the background contributes.',
            'Ray가 두 layer를 만나기 전에는 배경색만 보인다.')],
        [exit, .5, 0, 2100, pair('The first layer contributes half of the pixel color. The other half is still visible through it.',
            '첫 layer의 색이 절반을 차지한다. 나머지 절반만큼은 뒤가 비친다.')],
        [end, .5, .25, 2850, pair('The second layer contributes half of what remains. The background accounts for the last quarter.',
            '두 번째 layer의 색은 남은 절반의 절반만큼 기여한다. 마지막 25%는 배경색이다.')]
    ];
    const steps = stages.map(([front, a, b, duration, caption]) => ({
        params: { front, second }, nodes, duration, caption,
        expect: weights.map(([id], i) => ({ target: 'weight-' + id, equals: [a, b, 1-a-b][i] }))
    }));
    return { title, languages: ['en','ko'], appearance: 'auto',
        scenes: [{ title, bare: true, derive, steps }] };
};
