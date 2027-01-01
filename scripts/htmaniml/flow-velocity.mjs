// Translation of a radially symmetric density, with or without a rigid rotation.
export default ({ circle, line, polyline, math, numberText, tex, expr }) => {
    const title = { en:'Two velocity fields, one density', ko:'Velocity field 가 달라도 같은 분포를 만들 수 있을까?' };
    const { mul, add, cos, sin } = expr;
    const derive = { angle:mul(Math.PI,'t'), offset:mul(224,'t') };
    const middle = {align:'middle'};
    const nodes = [
        line('divider',800,68,800,708,{stroke:'$line',strokeWidth:3}),
        numberText('time',800,816,0,{...middle,prefix:'t = ',precision:2,size:66,bind:{number:'t'}})
    ];
    for (let side=0; side<2;side++) {
        const cx = 288 + 800 * side, cy = 421;
        const angle = side ? 'angle' : 0;
        const center = [add(cx,'offset'),cy];
        nodes.push(math('law'+side,cx+112,82,side ? tex`c_t+R_{\pi t}z` : tex`c_t+z`,{...middle,size:70}));
        nodes.push(line('axis'+side,cx,cy,cx+224,cy,{stroke:'$line',strokeWidth:5}));
        for (let ring=1;ring<=3;ring++) {
            const r=ring*76;
            nodes.push(circle('ring'+side+ring,0,0,r,{fill:'$accent',stroke:'$accent',strokeWidth:4,opacity:.13,bind:{position:center}}));
            for(let j=0;j<ring*8;j++){
                const phase=add(angle,2*Math.PI*j/(ring*8));
                nodes.push(circle('p'+side+'-'+ring+'-'+j,0,0,8,{fill:'$accent',opacity:.78,
                    bind:{position:[add(center[0],mul(r,cos(phase))),add(cy,mul(-r,sin(phase)))]}}));
            }
        }
        // Trace all positions up to t. The tagged particle is initially at the top.
        const probe = t => [add(cx,mul(224,t),side?mul(-152,sin(mul(Math.PI,t))):0),
            add(cy, side?mul(-152,cos(mul(Math.PI,t))):-152)];
        nodes.push(polyline('trail'+side,[],{stroke:'$accent2',fill:'none',strokeWidth:7,
            bind:{points:Array.from({length:33},(_,i)=>probe(mul(i/32,'t')))}}));
        nodes.push(line('spoke'+side,0,0,0,0,{stroke:'$muted',strokeWidth:4,dash:'10 10',bind:{from:center,to:probe('t')}}));
        nodes.push(circle('center'+side,0,0,12,{fill:'$ink',bind:{position:center}}));
        nodes.push(circle('track'+side,0,0,19,{stroke:'$bg',strokeWidth:4,fill:'$accent2',bind:{position:probe('t')}}));
    }
    const states=[
        [0,'Start with two copies of a radially symmetric density. Mark the same particle in orange.',
           '회전 대칭인 분포를 두 개 놓고 같은 위치의 입자를 주황색으로 표시했다.'],
        [.5,'Both centers move together. On the right the particles also turn through a quarter circle.',
           '두 중심은 같은 속도로 이동한다. 오른쪽 입자들만 그 주위를 90도 돌았다.'],
        [1,'The two densities agree at every time. The marked particle arrives at opposite sides of the final cloud.',
           '어느 시점에서 비교해도 두 분포는 같다. 그런데 주황색 입자는 서로 반대편에 도착한다.']
    ];
    return {title,languages:['en','ko'],appearance:'auto',scenes:[{id:'rotate',title,bare:true,derive,
        steps:states.map(([t,en,ko])=>({params:{t},caption:{en,ko},nodes,duration:2400,
            expect:[{target:'time',equals:t}]}))}]};
};
