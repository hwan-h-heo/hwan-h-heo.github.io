// The four-variable example from the PCG / Muon talk. These are illustrative
// entries, separate from the article's measurements on remeshing problems.
export default ({ text, math, tex, line, polyline, rect }) => {
    const title = {
        en: 'A local Hessian block and a Gram matrix over all vertices',
        ko: '지역 변수쌍의 Hessian block과 모든 정점의 Gram matrix'
    };
    const H = [[4,0,-3,.25],[0,3,.25,-2],[-3,.25,4,0],[.25,-2,0,3]];
    const G = [[2,1],[1,2]], axes = ['u_1','v_1','u_2','v_2'];
    const two = [0,1], green = '$accent', orange = '$accent2', ink = '$ink', muted = '$muted';
    const label = (id,x,y,value,size,fill = ink) =>
        text(id,x,y,value,{align:'middle',size,fill,weight:620});
    const eq = (id,x,y,value,size=51,fill=ink,extra={}) =>
        math(id,x,y,value,{align:'middle',size,fill,...extra});
    const box = (id,x,y,w,h,fill,opacity) =>
        rect(id,x-w/2,y-h/2,w,h,{fill,opacity,stroke:'none',rx:5});
    const brackets = (id,x0,x1,y0,y1) => [x0,x1].map((x,i) => {
        const end = x + (i ? -15 : 15);
        return polyline(id+i,[[end,y0],[x,y0],[x,y1],[end,y1]],
            {stroke:ink,strokeWidth:4,fill:'none'});
    });
    const result = (id,x,values,fill) => [
        brackets(id+'-bracket',x-132,x+132,695,861),
        values.map((row,i) => row.map((v,j) =>
            eq(id+i+j,x-60+j*120,738+i*80,String(v),55,i===j ? ink : fill,{morph:false})))
    ];
    const panel = (state) => {
        const pair = state===0 ? [0,1] : [0,2], both = state===2;
        const x = i => 223 + i*143, y = i => 231 + 87*i;
        const block = pair.map(i => pair.map(j => H[i][j]));
        const gram = two.map(i => two.map(j => G.slice(0,both?2:1)
            .reduce((sum,row) => sum + row[i]*row[j],0)));
        return [
            label('solver',393,61,'Block-Jacobi PCG',47),
            label('muon',1204,61,'Width-2 Muon',47),
            label('toy',800,61,'Toy example',32,muted),
            line('divider',800,124,800,851,{stroke:'$line',strokeWidth:2}),
            eq('h',92,145,'H',55),
            brackets('h-bracket',148,727,186,537),
            // Move the index guides while keeping every Hessian entry in place.
            // Only the four intersections belong to the selected submatrix.
            pair.map((k,i) => [
                box('select-col'+i,x(k),361,132,339,green,.066),
                box('select-row'+i,437,y(k),552,78,green,.066),
                pair.map((j,b) => box('select'+i+b,x(j),y(k),125,74,green,i===b?.06:.18))
            ]),
            H.map((row,i) => {
                const active = pair.includes(i);
                return [
                    eq('column'+i,x(i),145,axes[i],49,active?green:muted),
                    eq('row'+i,90,y(i),axes[i],49,active?green:muted),
                    row.map((v,j) => eq('h'+i+j,x(j),y(i),String(v),
                        active && pair.includes(j) ? 51 : 43,
                        active && pair.includes(j) ? (i===j ? ink : green) : muted))
                ];
            }),
            eq('g',942,145,'G',55),
            brackets('g-bracket',1047,1462,186,537),
            eq('gu',1156,145,'u',49,orange),eq('gv',1353,145,'v',49,orange),
            G.map((row,i) => {
                const active = i===0 || both, cy = 276 + i*172;
                return [
                    eq('row-gradient'+i,943,cy,'g_'+(i+1),53,active?orange:muted),
                    box('row-bg'+i,1254,cy,383,156,orange,active?.135:0),
                    row.map((v,j) => eq('g'+i+j,1156+197*j,cy,String(v),62,active?orange:muted))
                ];
            }),
            eq('pair',405,614,'B=('+pair.map(i=>axes[i]).join(',\\,')+')',53,green),
            eq('left-source',258,778,'H[B,B]=',50),
            result('local',550,block,green),
            eq('sum',1204,614,both?tex`2\cdot1+1\cdot2=4`:tex`2\cdot1=2`,53,orange),
            eq('right-source',1061,778,both?tex`G^\top G=`:tex`g_1^\top g_1=`,50,ink,{morph:false}),
            result('global',1340,gram,orange)
        ];
    };
    const descriptions = [
        { en:'At vertex 1 the Hessian cross term is zero. The same vertex contributes 2 × 1 to the Gram cross term.',
          ko:'정점 1의 두 좌표 사이 Hessian 교차항은 0이다. 이 정점이 Gram matrix의 교차항에 더하는 값은 2 × 1이다.' },
        { en:'Select the strongest Hessian coupling. The two u coordinates share a cross term of −3. The gradient rows stay fixed.',
          ko:'Hessian에서 절댓값이 가장 큰 비대각 원소는 두 u 좌표를 잇는 −3이다. 변수쌍을 바꿔도 gradient의 두 행은 그대로다.' },
        { en:'Add the second row’s contribution. The dot product of the gradient columns is 4, while the local Hessian entry remains −3.',
          ko:'두 번째 행의 기여분을 더하면 gradient 두 열의 내적은 4가 된다. 왼쪽의 국소 Hessian 교차항은 여전히 −3이다.' }
    ];
    const steps = descriptions.map((caption,i) => ({
        nodes:panel(i),caption,duration:[0,1860,2040][i],
        ...(i ? {timeline:{tracks:i===1 ? [
            {target:['select-col1','select-row1','select01','select10','select11'],from:0,to:950},
            {target:'pair',from:510,to:1210},
            {target:['local01','local10','local11'],from:1050,to:1740}
        ] : [
            {target:['row-gradient1','row-bg1','g10','g11'],from:0,to:720},
            {target:'sum',from:530,to:1340},
            {target:['right-source','global00','global01','global10','global11'],from:1300,to:2000}
        ]}} : {}),
        expect:[
            {target:'h02',contains:'-3'},{target:'h01',contains:'0'},
            ...['01','10'].flatMap(k => [
                {target:'local'+k,contains:i===0?'0':'-3'},
                {target:'global'+k,contains:i===2?'4':'2'}
            ]),
            {target:'local11',contains:i===0?'3':'4'},
            {target:'global00',contains:i===2?'5':'4'},
            {target:'global11',contains:i===2?'5':'1'}
        ]
    }));
    return {title,languages:['en','ko'],appearance:'auto',scenes:[{title,bare:true,steps}]};
};
