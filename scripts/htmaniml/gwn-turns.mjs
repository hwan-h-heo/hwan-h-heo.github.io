// Each successive circle starts and ends at the same rightmost point.
export default ({ circle, polyline, math, text }) => {
    const title = { en: 'Counting signed turns', ko: '방향에 따라 달라지는 winding number' };
    const cases = [
        [271, 1, 'Counterclockwise'],
        [795, -1, 'Clockwise'],
        [1320, 0, 'Point outside']
    ];
    const drawing = n => cases.map(([cx, sign, label], column) => {
        const id = 'case-' + column;
        const anchor = cx + 190, cy = 414;
        const stroke = sign < 0 ? '$muted' : '$accent';
        const loops = [190, 151, 112].map((r, i) => {
            const name = id + '-turn-' + i;
            const at = t => [anchor + r * (Math.cos(t) - 1), cy - (sign || 1) * r * Math.sin(t)];
            const points = Array.from({ length: 121 }, (_, k) => at(2 * Math.PI * k / 120));
            const X = anchor - 2 * r, rise = 14 * (sign || 1);
            return [
                polyline(name, points, { stroke, strokeWidth: 7, draw: i < n ? 1 : 0, span: .84 }),
                polyline(name + '-arrow', [[X - 14, cy - rise], [X, cy + rise], [X + 14, cy - rise]], {
                    stroke, strokeWidth: 7, opacity: i < n ? 1 : 0, delay: .41, span: .1
                })
            ];
        });
        const point = sign ? cx : cx - 242;
        return [
            text(id + '-label', cx, 113, label, { align: 'middle', weight: 600, size: 46 }),
            loops,
            circle(id + '-p', point, cy, 16, { fill: '$accent2', stroke: '$bg', strokeWidth: 4 }),
            math(id + '-value', cx, 747, 'w=' + (n * sign), { size: 80, align: 'middle', delay: .66, span: .34 })
        ];
    });
    const captions = [
        ['A single lap counts as +1 or −1 depending on its direction. A point outside the loop gets zero.',
            '한 바퀴 돌면 방향에 따라 +1 또는 −1이 된다. 바깥에 있는 점에서는 0이다.'],
        ['A second lap in the same direction doubles the count for each enclosed point.',
            '같은 방향으로 한 바퀴 더 돌면 안쪽 점의 회전수가 두 배가 된다.'],
        ['After three laps, the outside point still has a winding number of zero.',
            '세 바퀴를 돌아도 바깥에 있는 점의 winding number 는 여전히 0이다.']
    ];
    const steps = captions.map(([en, ko], i) => ({
        duration: 1750, nodes: drawing(i + 1), caption: { en, ko },
        expect: cases.map(([, sign], k) => ({ target: 'case-' + k + '-value', equals: 'w=' + (i + 1) * sign }))
    }));
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, steps }] };
};
