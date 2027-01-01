// Integrate y'=2t from 0 to 1, starting at y=0. Each segment uses
// only its left velocity. The final error is exactly 1/N.
export default ({ circle, line, polyline, math, tex }) => {
    const title = { en: 'From small updates to a flow', ko: '작은 변환들을 이으면' };
    const point = (t,y) => [132+1300*t, 738-534*y];
    const samples = Array.from({length:65}, (_,i) => point(i/64,(i/64)**2));
    const captions = [
        [1, 'Start with one Euler step. The slope at the start is zero, so the point misses the entire rise.',
         '처음 기울기는 0이다. 한 번에 끝까지 가면 높이가 전혀 바뀌지 않는다.'],
        [2, 'Recompute the velocity halfway. The second segment now rises with slope 1.',
         '중간에서 속도를 다시 계산하면 두 번째 구간의 기울기가 1이 된다.'],
        [4, 'Four shorter steps recompute the slope four times. The gap at the end is now 1/4.',
         '네 구간의 시작점에서 각각 기울기를 구했다. 끝점에서의 오차는 1/4로 줄었다.'],
        [16, 'For this velocity field the error is 1/N. The broken line approaches the exact path as the steps shrink.',
         '이 속도장에서는 끝점의 오차가 1/N이다. 구간을 잘게 쪼갤수록 꺾은선이 실제 경로에 가까워진다.']
    ];
    const steps = captions.map(([n,en,ko]) => {
        const pts = Array.from({length:n+1},(_,i) => point(i/n,i*(i-1)/(n*n)));
        // Express every Euler polygon on a common time grid for correspondence.
        const trace = Array.from({length:17},(_,i)=>{
            const t=i/16, a=Math.floor(t*n)/n;
            return point(t,a*(a-1/n)+2*a*(t-a));
        });
        return { duration:1550, caption:{en,ko}, nodes:[
            math('velocity', 96, 86, tex`\dot y=2t`, {size:68}),
            math('count', 800, 86, 'N='+n, {size:70,align:'middle',fill:'$accent'}),
            math('error', 1490, 86, n===1?'e=1':tex`e=\tfrac{1}{${n}}`, {size:64,align:'end',fill:'$accent2'}),
            ...[.25,.5,.75,1].map(t=>line('guide'+t,...point(t,0),...point(t,1),{stroke:'$line',strokeWidth:3,dash:'9 11'})),
            line('axis',...point(0,0),...point(1,0),{stroke:'$muted',strokeWidth:3}),
            polyline('exact',samples,{stroke:'$muted',strokeWidth:6,fill:'none',dash:'14 14'}),
            math('curve',711,416,'y=t^2',{size:68,fill:'$muted',align:'middle'}),
            line('residual',...point(1,1),...pts.at(-1),{stroke:'$accent2',strokeWidth:10}),
            circle('end',...point(1,1),14,{fill:'$accent2'}),
            polyline('trace',trace,{stroke:'$accent',strokeWidth:10,fill:'none'}),
            pts.map((p,i)=>circle('at'+(i/n),...p,14,{fill:'$accent',stroke:'$bg',strokeWidth:4})),
            [0,.5,1].map(t=>math('time'+t,point(t,0)[0],828,'t='+t,{size:52,align:'middle'}))
        ]};
    });
    return {title,appearance:'auto',languages:['en','ko'],scenes:[{id:'euler',title,bare:true,steps}]};
};
