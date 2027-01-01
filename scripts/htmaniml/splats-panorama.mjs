export default ({ image, rect, line, text }) => {
    const title = { en: 'One panorama, two representations', ko: '같은 시점의 파노라마와 Gaussian 렌더링' };
    const source = new URL('../../blogs/posts/240805_gs/assets/', import.meta.url);
    const captions = [
        ['Find the tower just right of the middle of the 360° photograph.', '360° 사진의 중앙에서 살짝 오른쪽에 있는 타워를 찾아보자.'],
        ['Keep your eye on the tower. Its location stays fixed as the rendered points replace the photograph.', '타워의 위치를 기준으로 사진을 렌더링 결과와 겹쳐 보자.'],
        ['Compare the skyline in both views. The upper image is the input. The lower one is the rendering.', '위의 입력 사진과 아래의 렌더링에서 건물의 윤곽이 어디까지 맞는지 비교해 보자.']
    ];
    const steps = captions.map(([en,ko], i) => {
        const pair = i === 2, w = pair ? 848 : 1504;
        const left = (1600-w)/2, h = w/2;
        return {
            duration: 1540, caption: { en,ko }, nodes: [
                image('photo', left, pair ? 18 : 74, w, h, new URL('360img.jpg', source),
                    { alt: '360°', opacity: i === 1 ? 0 : 1, delay: pair ? .5 : .25 }),
                image('render', left, pair ? 458 : 74, w, h, new URL('360ptc.jpg', source),
                    { alt: '3D GS', opacity: i === 0 ? 0 : 1 }),
                ...[0,1].map(k => {
                    const y = pair ? 18 + k*440 : 74;
                    return [
                        rect('tower'+k, left+w*.544, y+h*.182, w*.094, h*.33,
                          { fill: 'none', stroke: '#ffcb61', strokeWidth: 4, opacity: pair || i===k ? 1 : 0 }),
                        pair && text('type'+k, left-44, y+h/2, k ? '3D GS' : '360°', { align:'end', fill:'$ink', size:58 })
                    ];
                })
            ]
        };
    });
    return { title, appearance: 'auto', languages: ['en','ko'], scenes: [{id:'panorama',title,bare:true,steps}] };
};
