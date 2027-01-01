// Drawing vocabulary shared by the eight worked illustrations in the rasterization article.
export const pair = (en, ko) => ({ en, ko });
export const colors = ['$accent2', '#508ee5', '$accent'];
export const range = n => Array.from({ length: n }, (_, i) => i);

export function diagram(api, title, captions, frame, options = {}) {
    const { circle, path, line, text, math } = api;
    const label = (id, x, y, value, size = 48, fill = '$ink', style = {}) =>
        text(id, x, y, value, { align: 'middle', size, fill, weight: 600, ...style });
    const eq = (id, x, y, value, size = 60, style = {}) =>
        math(id, x, y, value, { align: 'middle', size, morph: false, ...style });
    const segment = (id, a, b, stroke = '$muted', strokeWidth = 4, style = {}) =>
        line(id, ...a, ...b, { stroke, strokeWidth, ...style });
    const dot = (id, at, fill, r = 12, style = {}) =>
        circle(id, ...at, r, { fill, stroke: '$bg', strokeWidth: 3, ...style });
    const oval = (id, [x, y], a, b, angle, style) => path(id,
        'M ' + [x-a, y] + ' a ' + [a,b] + ' 0 1 0 ' + [2*a,0] + ' a ' + [a,b] + ' 0 1 0 ' + [-2*a,0] + ' Z',
        { angle, pivot: [x, y], ...style });
    const splat = (id, at, a, b, angle, color, strength = 1) => [
        range(12).map(i => {
            const r = (12 - i) / 12;
            return oval(id + '-' + i, at, a*r, b*r, angle,
                { fill: color, opacity: strength * (0.035 + i * 0.024) });
        }),
        oval(id + '-ring', at, a, b, angle, { stroke: color, strokeWidth: 4, opacity: strength }),
        dot(id + '-mean', at, color, 9, { opacity: strength })
    ];
    const grid = (id, x, y, side, n, stroke = '$line') => range(n + 1).map(i => {
        const p = i * side / n;
        return [segment(id + 'x' + i, [x+p, y], [x+p, y+side], stroke, 2),
            segment(id + 'y' + i, [x, y+p], [x+side, y+p], stroke, 2)];
    });
    const steps = captions.map((caption, i) => ({ duration: 1180, caption, ...frame(i,
        { ...api, label, eq, segment, dot, oval, splat, grid }) }));
    return { title, languages: ['en', 'ko'], appearance: 'auto',
        scenes: [{ title, bare: true, steps, ...options }] };
}

export default api => diagram(api, pair('Ray samples and Gaussian primitives', 'Ray 샘플과 Gaussian primitive'), [
    pair('NeRF samples the ray at five points. The lower scene stores three Gaussians with their own shapes.',
         '위에서는 ray 위의 다섯 점을 sampling 한다. 아래에는 모양이 서로 다른 Gaussian 세 개가 저장되어 있다.'),
    pair('Halving the sample spacing adds four queries between the original five. The three primitives stay put.',
         '샘플 간격을 절반으로 줄이면 기존 다섯 점 사이에 네 점이 더 생긴다. Gaussian 세 개는 그대로다.'),
    pair('Move both rays upward. The query points follow the ray, while the Gaussian centers stay in the scene.',
         '두 ray 를 위로 옮겨 보자. 샘플은 ray 를 따라 움직이지만 Gaussian 의 중심은 제자리에 남는다.')
], (i, { label, segment, dot, splat, eq }) => {
    const shift = i === 2 ? -112 : 0;
    const ray = (x, y) => [x, y + shift - 0.125 * (x - 450)];
    return { nodes: [
        label('nerf', 190, 250, 'NeRF', 66), label('gs', 190, 655, '3D GS', 66),
        segment('separator', [80, 430], [1520, 430], '$line', 2),
        [[610,650,193,85,-35], [946,583,180,114,28], [1290,585,171,77,-57]].map(([x,y,a,b,theta],j) =>
            splat('g'+j,[x,y],a,b,theta,colors[j])),
        [300,690].map((y, j) => [
            segment('ray'+j, ray(385,y), ray(1500,y), '$ink', 5, { arrow: true }),
            dot('eye'+j,ray(385,y),'$ink',16)
        ]),
        range(9).map(j => (i || j % 2 === 0) ? dot('query'+j, ray(510 + 110*j,300),
            j % 2 ? '$accent2' : '$accent', 19) : null),
        eq('count', 950, 364, 'N = ' + (i ? 9 : 5), 56)
    ], expect: [{ target:'count', contains: i ? '9' : '5' }] };
});
