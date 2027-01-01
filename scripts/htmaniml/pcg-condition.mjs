// H = diag(100,1), M = diag(m,1). If s = sqrt(m), then y = (s*x1,x2).
// One scalar s drives the shape, the highlighted sample, and both readings.
export default ({ math, tex, circle, polyline, numberText, expr }) => {
    const title = {
        en: 'Preconditioning the same quadratic. Stretching the first coordinate by 1, 5 and 10 changes the condition number from 100 to 4 to 1.',
        ko: '같은 이차함수의 첫 좌표를 1배, 5배, 10배로 늘리면 condition number는 100, 4, 1로 줄어든다.'
    };
    const { add, mul, div, sub, abs, max, min } = expr;
    const stages = [1,5,10], centers = [264,800,1336], cy = 371, size = 214;
    const derive = {
        m: mul('s','s'), kappa: div(100,'m'),
        sample: [add('cx',size*.6),sub(cy,mul(size*.08,'s'))]
    };
    const eq = (id,x,y,value,opts={}) => math(id,x,y,value,{align:'middle',size:62,...opts});
    const angles = Array.from({length:97},(_,i) => 2*Math.PI*i/96);
    const point = (cx,s,a,r) => [add(cx,r*Math.cos(a)),sub(cy,mul(r*.1*Math.sin(a),s))];
    const graph = (id,cx,s,active) => {
        const color = active ? '$accent' : '$muted';
        const center = [cx,cy];
        // Yield to the translating contour so an intermediate ellipse never
        // gets mistaken for a union of two different coordinate systems.
        const separation = active ? 1 : max(0,min(1,div(sub(abs(sub('cx',cx)),2*size),100)));
        const sample = active ? 'sample' : [add(cx,size*.6),sub(cy,mul(size*.08,s))];
        return [
            [1,.73,.46,.19].map((ratio,i) => polyline(id+'-ring'+i,[[0,0],[1,1]],{
                fill:'none',stroke:color,strokeWidth:active ? 5.6 : 3.5,
                bind:{opacity:mul(separation,(active ? 1 : .62)*(1-i*.11)),points:angles.map(a => point(cx,s,a,size*ratio))}
            })),
            polyline(id+'-ray',[[0,0],[1,1]],{stroke:active ? '$accent2' : color,
                strokeWidth:active ? 6 : 3.5,fill:'none',bind:{points:[center,sample],opacity:mul(separation,active ? 1 : .68)}}),
            circle(id+'-center',0,0,7.5,{fill:'$ink',bind:{position:center,opacity:separation}}),
            circle(id+'-sample',0,0,active ? 13 : 10,{fill:active ? '$accent2' : color,
                stroke:'$bg',strokeWidth:3,bind:{position:sample,opacity:separation}})
        ];
    };
    const nodes = [
        stages.map((s,i) => [
            eq('choice'+i,centers[i],76,'m='+s*s,{size:57}),
            graph('stage'+i,centers[i],s,false),
            eq('ratio'+i,centers[i],664,tex`\kappa=`+(100/(s*s)),{size:64,fill:'$accent'})
        ]),
        graph('live','cx','s',true),
        eq('map',235,812,tex`y=M^{1/2}x`,{size:55}),
        eq('matrix',696,812,tex`M=\operatorname{diag}(m,1)`,{size:54}),
        eq('kappa-formula',1241,812,tex`\kappa(\widetilde H)=`,{size:57,align:'end'}),
        numberText('kappa-now',1262,812,0,{size:63,precision:1,align:'start',weight:650,
            fill:'$accent',bind:{number:'kappa'}})
    ];
    const steps = stages.map((s,i) => {
        const cx = centers[i], previous = stages[Math.max(0,i-1)];
        const at = i ? [.21,.5,.76,1] : [1];
        const stretch = t => previous + (s-previous)*t;
        const start = centers[Math.max(0,i-1)];
        return {
            params:{s,cx},nodes,duration:i ? 2250 : 0,
            ...(i ? {timeline:{tracks:['s','cx'].map(key => ({target:'@param.'+key,ease:'linear'}))}} : {}),
            expect:[
                {target:'kappa-now',at,equals:t => 100/(stretch(t)**2),tolerance:.051},
                {target:'live-sample',at,equals:t => [start+(cx-start)*t+size*.6,cy-size*.08*stretch(t)],tolerance:.2},
                {target:'live-ray',at,anchor:'end',distanceTo:{target:'live-sample',anchor:'center'},equals:0,tolerance:.2}
            ]
        };
    });
    return {title,languages:['en','ko'],appearance:'auto',
        scenes:[{id:'condition',title,bare:true,derive,steps}]};
};
