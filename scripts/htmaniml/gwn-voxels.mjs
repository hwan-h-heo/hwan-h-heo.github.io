// The article's original results share one raster. Move two registered viewing
// windows through it, keeping the wireframe and voxel details at the same scale.
export default ({ image, text, frame2d }) => {
    const source = new URL('../../blogs/posts/250809_gwn/assets/image-5.png', import.meta.url);
    const title = { en: 'From polygon meshes to voxel grids', ko: 'Polygon mesh 에서 voxel grid 로' };
    const panels = [
        'Polygon mesh',
        'Voxel grid'
    ];
    const pair = (left, right, y, scale, height) => panels.map((label, i) => {
        const x = 433 + 734 * i;
        const cx = i ? right : left;
        return [
            text('label-' + i, x, 96, label, { size: 53, weight: 600, align: 'middle' }),
            frame2d('pane-' + i, image('result-' + i, -cx * scale, -y * scale, 1426 * scale, 1218 * scale,
                source, { alt: label }), { x, y: 493, clip: [705, height] })
        ];
    });
    const rabbit = pair(373, 1051, 396, 1.04, 692);
    const steps = [
        { nodes: rabbit, caption: {
            en: 'The polygon mesh gives the surface. The winding number supplies an inside test for each voxel.',
            ko: '토끼의 polygon mesh를 기준으로 winding number 를 계산해 각 voxel 이 내부에 있는지 판별한다.'
        } },
        { nodes: pair(223, 885, 235, 1.90, 667), duration: 1850, caption: {
            en: 'Along the ears, the sloping outline becomes a staircase of occupied cells.',
            ko: '귀를 확대해 보면 비스듬한 윤곽이 voxel grid에서는 계단 모양으로 나타난다.'
        } },
        { nodes: pair(369, 1060, 963, 1.02, 482), duration: 2650,
            beats: [{ at: .44, nodes: rabbit }], caption: {
                en: 'The same grid effect appears along the swept edges of the aircraft’s wings.',
                ko: '비행기 날개의 비스듬한 가장자리에서도 같은 계단 모양을 볼 수 있다.'
            } }
    ].map(step => ({ ...step, expect: [{ target: 'result-0' }, { target: 'result-1' }] }));
    return { title, languages: ['en', 'ko'], appearance: 'auto', scenes: [{ title, bare: true, steps }] };
};
