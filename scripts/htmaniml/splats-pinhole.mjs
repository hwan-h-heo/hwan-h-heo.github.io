import { diagram, pair } from './splats-kernels.mjs';

export default api => {
    const { add, mul, div, sub } = api.expr;
    const derive = { px: add(142, mul(210,'z')), u: div(3,'z'), py: sub(560,mul(210,'u')) };
    return diagram(api, pair('One coordinate of the pinhole projection','Pinhole camera 의 한 좌표'), [
        pair('View the camera from the side. The point is 1.5 units off the optical axis and 3 units deep.',
             '카메라를 옆에서 보자. 점은 광축에서 1.5만큼 떨어져 있고 깊이는 3이다.'),
        pair('At depth 4 the ray crosses the same image plane at 0.75. The focal length stays at 2.',
             '초점 거리를 2로 고정하고 깊이를 4로 늘리면 ray 가 영상면을 지나는 좌표는 0.75가 된다.'),
        pair('Doubling the original depth halves the offset from the principal point.',
             '처음보다 깊이가 두 배가 되면 영상면에서 주점까지의 거리는 절반이 된다.')
    ], (i,{segment, dot, eq, numberText, polyline}) => ({
        params:{z:[3,4,6][i]}, nodes:[
            polyline('image',[[492,153],[632,234],[632,695],[492,614],[492,153]],
                {fill:'$surface',stroke:'$line',strokeWidth:4}),
            segment('axis',[75,560],[1510,560],'$muted',4,{arrow:true}),
            segment('sensor',[562,188],[562,654],'$muted',4),
            segment('ray',[142,560],[0,245],'$ink',5,{bind:{x2:'px'}}),
            segment('height',[0,560],[0,245],'$accent',5,{bind:{x1:'px',x2:'px'}}),
            segment('offset',[562,560],[562,0],'$accent2',10,{bind:{y2:'py'}}),
            dot('o',[142,560],'$ink',17), dot('p',[0,245],'$accent',19,{bind:{x:'px'}}),
            dot('q',[562,0],'$accent2',18,{bind:{y:'py'}}),
            eq('p-name',0,170,'X=1.5',58,{bind:{x:'px'},fill:'$accent'}),
            eq('q-name',509,0,'u',65,{bind:{y:'py'},fill:'$accent2'}),
            eq('origin',142,640,'O',64), eq('depthSymbol',1505,633,'Z',55),
            segment('focal',[142,695],[562,695],'$muted',3),
            [142,562].map(x=>segment('tick'+x,[x,681],[x,709])),
            eq('f',352,762,'f=2',60),
            eq('rule',874,759,'u=\\frac{fX}{Z}=',62),
            numberText('reading',1052,759,1,{precision:2,size:68,weight:650,fill:'$accent2',bind:{number:'u'}}),
            numberText('z-value',0,630,0,{size:51,align:'middle',precision:1,bind:{x:'px',number:'z'}})
        ], expect:[{target:'reading',equals:[1,0.75,0.5][i]}, {target:'q',equals:[562,[350,402.5,455][i]]}]
    }), {derive});
};
