import { diagram, pair, range } from './splats-kernels.mjs';

export default api => diagram(api, pair('Projecting the Gaussian footprint', 'Gaussian 의 투영'), [
    pair('The center ray locates the projected mean. Here the Gaussian is at depth 5 and the image plane is at 2.',
         '중심을 지나는 ray 로 투영된 평균 위치를 찾는다. 이 예에서 Gaussian 의 깊이는 5, 영상면까지의 거리는 2이다.'),
    pair('Trace the two transverse axes onto the plane. Each axis scales by 2/5 in this local projection.',
         '중심에서 영상면과 평행한 두 축을 투영하면 각각 길이가 2/5로 줄어든다.'),
    pair('Move the image plane from 2 to 3. Each projected length grows by 1.5 and its variance by 2.25.',
         '영상면까지의 거리를 2에서 3으로 늘리면 투영된 길이는 1.5배, 분산은 2.25배가 된다.')
], (i, { segment, dot, splat, oval, label, eq, polyline }) => {
    const f = i === 2 ? 3 : 2, ratio = f / 5;
    const eye = [132, 608], mean = [1242, 347];
    const project = (p, r) => p.map((v, k) => eye[k] + r * (v - eye[k]));
    const [x, y] = project(mean, ratio);
    const xy = (u, v) => [x + u * 42, y + 14*u + v * 65];
    const tilt = -25 * Math.PI / 180;
    const ends = [[224,0],[-224,0],[0,125],[0,-125]].map(([a,b]) =>
        [mean[0]+a*Math.cos(tilt)-b*Math.sin(tilt), mean[1]+a*Math.sin(tilt)+b*Math.cos(tilt)]);
    return { nodes: [
        polyline('plane', [xy(-4,-4),xy(4,-4),xy(4,4),xy(-4,4),xy(-4,-4)],
            { fill: '$surface', stroke: '$muted', strokeWidth: 3 }),
        range(7).map(k => [segment('column'+k, xy(k-3,-4), xy(k-3,4),'$line',2),
            segment('row'+k,xy(-4,k-3),xy(4,k-3),'$line',2)]),
        splat('kernel', mean, 224,125,-25,'$accent'),
        [0.3,0.65].map((t,k)=>oval('meridian'+k,mean,224*t,125,-25,{stroke:'$accent',strokeWidth:2.5,opacity:0.7})),
        oval('equator',mean,224,44,-25,{stroke:'$accent',strokeWidth:2.5}),
        segment('axis',eye,mean,'$ink',4,{dash:'14 10'}),
        ends.map((end,k) => [
            segment('radius'+k, mean,end,'$accent',4),
            i > 0 && segment('guide'+k,eye,end,'$muted',2.5,{dash:'8 10'}),
            dot('extreme'+k,end,'$accent',10)
        ]),
        oval('image', [x,y],224*ratio,125*ratio,-25,{fill:'$accent2',opacity:i ? 0.33 : 0}),
        oval('shape', [x,y],224*ratio,125*ratio,-25,{stroke:'$accent2',strokeWidth:6,opacity:i ? 1 : 0.25}),
        ends.map((end,k) => dot('projected'+k,project(end,i ? ratio : 1),'$accent2',10,{opacity:i ? 1 : 0})),
        dot('camera',eye,'$ink',19), dot('imageMean',[x,y],'$accent2',15), dot('center',mean,'$accent',14),
        label('camera-label',160,699,'Camera',46),
        eq('distance',1242,590,'z=5',62), eq('focal',x,100,'f='+f,62),
        eq('scale',1242,734,'f/z = '+ratio,64,{fill:'$accent2'})
    ], expect: [{ target:'imageMean',equals: i===2 ? [798,451.4] : [576,503.6] }] };
});
