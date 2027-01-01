export default ({ circle, line, rect, polyline, math, tex }) => {
    const L = (en, ko) => ({ en, ko });
    const mid = { align: 'middle' };
    const title = L('Two ways to move the same soil', '같은 흙을 옮기는 두 가지 방법');
    const derive = {};
    // Two separate unit piles at x = 0 and 1, two holes at x = 3 and 4.
    // Heights separate the routes. The cost uses horizontal distance only.
    const xs = [176, 488, 1112, 1424];
    const colors = ['$accent', '$accent2'];
    const arc = (i, j) => Array.from({ length: 81 }, (_, k) => {
        const t = k / 80;
        return [xs[i] + (xs[j] - xs[i]) * t, 448 - (i ? 264 : 361) * 4 * t * (1 - t)];
    });
    function plan(k) {
        const route = k ? [2, 3] : [3, 2];
        const distance = route.map((j, i) => (xs[j] - xs[i]) / 312);
        const cost = distance.reduce((sum, d) => sum + d * d, 0);
        return [
            line('ground', 70, 584, 1530, 584, { stroke: '$muted', strokeWidth: 4 }),
            ...xs.map((x, i) => [
                math('location' + i, x, 647, String((x - 176) / 312), { ...mid, size: 56 }),
                i > 1 && rect('slot' + i, x - 95, 476, 190, 108, {
                    fill: '$surface', stroke: '$muted', dash: '10 9', strokeWidth: 3
                })
            ]),
            ...route.map((j, i) => [
                polyline('route' + i, arc(i, j), { stroke: colors[i], strokeWidth: 6, arrow: true }),
                ...Array.from({ length: 18 }, (_, n) => {
                    const row = Math.floor(n / 6), col = n % 6;
                    const x = xs[k === 2 ? j : i];
                    return circle('soil' + i + '-' + n, x + (col - 2.5) * 30, 566 - row * 33, 14, {
                        fill: colors[i],
                        ...(k === 2 ? { via: [0.5 * (xs[j] + xs[i]) + (col - 2.5) * 30,
                            -190 + 188 * i - row * 33] } : {})
                    });
                })
            ]),
            math('cost', 800, 787, tex`C=${distance[0]}^2+${distance[1]}^2=${cost}`,
                { ...mid, size: 86 })
        ];
    }
    const steps = [
        L('Two equal loads travel 4 and 2 units. With squared horizontal distance, the total cost is 20.', '같은 양의 흙을 각각 4칸, 2칸 옮긴다. 수평 거리의 제곱을 비용으로 두면 합은 20이다.'),
        L('Swap the destinations. Each load travels 3 units and the cost falls to 18.', '목적지를 바꾸면 각각 3칸씩 옮기게 되어 비용이 18로 줄어든다.'),
        L('Both plans fill the same two holes. The second plan avoids the longest trip.', '두 계획 모두 같은 두 구덩이를 채운다. 두 번째 계획에서는 가장 긴 이동이 사라진다.')
    ].map((caption, k) => ({
        caption, nodes: plan(k), duration: k === 2 ? 1920 : 1280,
        // Neither assignment applies while the destinations are switching.
        ...(k === 1 ? { beats: [
            { at: 0.16, nodes: plan(0).slice(0, -1) },
            { at: 0.79, nodes: plan(1).slice(0, -1) }
        ] } : {}),
        expect: [{ target: 'cost', contains: k ? '=18' : '=20' }]
    }));
    return { title, appearance: 'auto', lang: 'en', languages: ['en', 'ko'],
        scenes: [{ id: 'flow-transport', bare: true, title, steps, derive }] };
};
