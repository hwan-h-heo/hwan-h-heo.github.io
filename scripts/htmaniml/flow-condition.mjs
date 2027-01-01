// The same standardized sample z survives every affine contraction.
export default ({ circle, line, math, tex, numberText, expr }) => {
    const title = {en:'A Gaussian on its way to a target',ko:'목표점으로 모이는 conditional Gaussian'};
    const { add, mul, sub } = expr;
    const derive = { mean:mul('t',2), sigma:sub(1,mul(.9,'t')), cx:add(422,mul(400,'mean')), r:mul(133,'sigma') };
    const draw = () => [
        line('axis', 65, 365, 1510,365, {stroke:'$line',strokeWidth:4}),
        [0,1,2].map((x) => [
            line('tick'+x,422+400*x,341,422+400*x,389,{stroke:'$muted',strokeWidth:3}),
            math('value'+x,422+400*x,708, x===2?'x_1=2':String(x),{size:56,align:'middle'})
        ]),
        [2,1.5,1,.5].map(s=>circle('contour'+s,0,365,1,{stroke:'$accent',strokeWidth:3,fill:'$accent',
            opacity:.14,bind:{x:'cx',r:mul(s,'r')}})),
        Array.from({length:68},(_,i)=>{
            const a = Math.PI*(3-Math.sqrt(5))*i;
            const r = Math.sqrt(-2*Math.log(1-.95*(i+.5)/68));
            return circle('z'+i,0,0,6.7,{fill:'$accent',opacity:.8,bind:{
                position:[add('cx',mul('r',r*Math.cos(a))),add(365,mul('r',r*Math.sin(a)))],
                r:add(2,mul(5,'sigma'))
            }});
        }),
        line('path', 422,365,0,365, {stroke:'$accent2',strokeWidth:6, bind:{x2:'cx'}}),
        circle('target',1222,365,24,{stroke:'$ink',strokeWidth:5,fill:'none'}),
        circle('mean',0,365,14,{fill:'$accent2',bind:{x:'cx'}}),
        ...[['t','t',253],['mean',tex`\mu_t`,776],['sigma',tex`\sigma_t`,1293]].map(([key,label,x])=>[
            math('key'+key,x-8,821,label+'=',{align:'end',size:62,fill:key==='sigma'?'$accent':key==='mean'?'$accent2':'$ink'}),
            numberText('value'+key,x+9,821,0,{size:59,precision:2,bind:{number:key}})
        ])
    ];
    const states = [
        [0,'Fix the target at (2, 0). Each point starts at a different noise sample.',
          '목표를 (2, 0)에 고정한다. 점마다 서로 다른 노이즈에서 출발한다.'],
        [.5,'Halfway through, the mean is at 1. Each offset from the mean is 55% of its original length.',
          '중간 지점에서 평균의 가로 좌표는 1이다. 평균과 각 점 사이의 거리는 처음의 55%다.'],
        [1,'The mean reaches the target. A final standard deviation of 0.10 keeps the cloud from collapsing to a point.',
          '평균이 목표점에 닿았다. 여기서는 마지막 표준편차를 0.10으로 두어 점들이 한 점에 겹치지 않는다.']
    ];
    const steps = states.map(([t,en,ko])=>({nodes:draw(),params:{t},caption:{en,ko},duration:2150,
        expect:[{target:'valuesigma',equals:Number((1-.9*t).toFixed(2))}]}));
    return {title,appearance:'auto',languages:['en','ko'],scenes:[{id:'conditional',title,bare:true,derive,steps}]};
};
