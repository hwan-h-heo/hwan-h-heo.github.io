import { diagram, pair, colors } from './splats-kernels.mjs';

export default api => {
    // Side view. A finite circular bound intersects the wedge if its signed
    // distance from each sloping side is at least minus the radius.
    const eye = [115,450];
    const data = [[526,215,51],[648,474,74],[849,601,64],[1004,159,60],[1242,436,90],[1068,815,50],[832,314,46]];
    const slopes = [0.32,0.32,0.19];
    return diagram(api, pair('Culling against a view frustum','시야 범위 밖의 Gaussian 제거'), [
        pair('Look down on seven bounded splats. The two sloping lines mark the sides of the camera’s field of view.',
             '일곱 Gaussian 을 위에서 본 모습이다. 두 사선 사이가 카메라의 시야이다.'),
        pair('Discard the bounds completely outside the view. A splat that crosses an edge still needs to be tested.',
             '시야를 완전히 벗어난 것만 제외한다. 경계에 걸친 Gaussian 은 중심이 밖에 있어도 남겨 둔다.'),
        pair('Narrow the field of view. More splats move outside the frustum even though their positions never changed.',
             '화각을 좁히면 Gaussian 이 움직이지 않아도 시야 밖으로 나가는 경우가 생긴다.')
    ], (i,{segment,dot,splat,polyline,label,eq})=>{
        const slope = slopes[i];
        const point = (x,side) => [x,450 + side * (x-eye[0])*slope];
        const keep = data.map(([x,y,r])=>Math.abs(y-450) <= (x-eye[0])*slope + r*Math.hypot(1,slope));
        const count = i ? keep.filter(Boolean).length : data.length;
        return {nodes:[
            polyline('frustum',[point(380,-1),point(1400,-1),point(1400,1),point(380,1),point(380,-1)],
                {fill:'$accent',opacity:0.085}),
            [-1,1].map(k=>segment('edge'+k,eye,point(1400,k),'$ink',5)),
            [380,1400].map(x=>segment('plane'+x,point(x,-1),point(x,1),'$muted',4)),
            segment('center',eye,[1400,450],'$muted',2,{dash:'9 12'}),
            dot('lens',eye,'$ink',20),
            data.map(([x,y,r],k)=>splat('bound'+k,[x,y],r,r,0,colors[k%3],i && !keep[k] ? 0.08 : 1)),
            label('label',285,727,i ? 'Retained' : 'Candidates',47),
            eq('retained',285,811,count+'\\,/\\,7',64),
            eq('fov',325,105,'\\theta\\approx '+Math.round(360*Math.atan(slope)/Math.PI)+'^\\circ',54)
        ],expect:[{target:'retained',contains:['7','5','4'][i]}]};
    });
};
