// An equally weighted mixture at t=.5. Unit-variance components have moved
// from the origin with velocities -2 and +2, so log odds at x equal 2x.
export default ({ math, tex, circle, line, polyline, numberText, expr }) => {
    const title = {en:'Which conditional flow gets more weight?',ko:'각 conditional flow 의 weight 는 얼마일까?'};
    const { sub, mul, add, div, exp, pow } = expr;
    const derive={
        cursor:add(800,mul(214,'x')),
        right:div(1,add(1,exp(mul(-2,'x')))),
        left:sub(1,'right'), velocity:mul(2,sub('right','left')),
        split:add(236,mul(1128,'left'))
    };
    const base=487, height=309;
    const mid={align:'middle'};
    const nodes=[
        line('x-axis',67,base,1533,base,{stroke:'$muted',strokeWidth:4}),
        ...[-1,1].flatMap((mean,k)=>{
            const color=k?'$accent':'$accent2';
            const density = Array.from({length:121},(_,i)=>{
                const x=(i-60)/18;
                return [800+214*x,base-height*Math.exp(-.5*(x-mean)**2)];
            });
            return [
                polyline('area'+k,[[density[0][0],base],...density,[density.at(-1)[0],base]],{fill:color,stroke:'none',opacity:.12}),
                polyline('density'+k,density,{fill:'none',stroke:color,strokeWidth:7}),
                math('law'+k,800+mean*337,85,k?'u_B=+2':'u_A=-2',{size:60,fill:color,...mid}),
                circle('height'+k,0,0,18,{fill:color,stroke:'$bg',strokeWidth:4,
                    bind:{position:['cursor',sub(base,mul(height,exp(mul(-.5,pow(sub('x',mean),2)))))]}})
            ];
        }),
        line('probe',0,139,0,base+12,{stroke:'$ink',strokeWidth:4,dash:'11 10',bind:{x1:'cursor',x2:'cursor'}}),
        math('probe-x',0,543,'x',{...mid,size:56,bind:{x:'cursor'}}),
        line('A-part',236,632,0,632,{stroke:'$accent2',strokeWidth:30,bind:{x2:'split'}}),
        line('B-part',0,632,1364,632,{stroke:'$accent',strokeWidth:30,bind:{x1:'split'}}),
        line('division',0,601,0,663,{stroke:'$ink',strokeWidth:6,bind:{x1:'split',x2:'split'}}),
        numberText('A',140,632,0,{...mid,size:51,precision:2,fill:'$accent2',bind:{number:'left'}}),
        numberText('B',1460,632,0,{...mid,size:51,precision:2,fill:'$accent',bind:{number:'right'}}),
        math('formula',1050,792,tex`u_t(x)=\mathbb E[u_t(x\mid x_1)\mid x]=`,{size:56,align:'end'}),
        numberText('mean',1080,792,0,{precision:2,size:61,bind:{number:'velocity'}})
    ];
    const states = [
        [-1,'Two equally likely components have reached −1 and +1 with unit variance. Near −1, component A has more weight.',
            '같은 확률로 출발한 두 성분의 평균이 −1과 +1에 도착했다. 분산은 둘 다 1이다. −1에서는 A의 비중이 크다.'],
        [0,'At the intersection the densities agree. The two opposite velocities cancel.',
            '두 곡선의 높이가 같은 교점에서는 가중치가 반반이다. 두 속도가 정확히 상쇄된다.'],
        [1,'Move the probe toward B. Its posterior weight grows and the marginal velocity changes sign.',
            '관측 위치를 B 쪽으로 옮기면 B의 사후확률이 커진다. 평균 속도의 부호도 바뀐다.']
    ];
    return {title,languages:['en','ko'],appearance:'auto',scenes:[{id:'mixture',title,bare:true,derive,
        steps:states.map(([x,en,ko])=>({nodes,params:{x},caption:{en,ko},duration:2000,
            expect:[{target:'mean',equals:2*Math.tanh(x),tolerance:.01}]}))}]};
};
