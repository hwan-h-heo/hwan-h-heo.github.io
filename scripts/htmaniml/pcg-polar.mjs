// The example in the PCG / Muon talk has V = I and U = R(π/2).
// Use one map for the whole locus, both basis vectors and each tracked point.
export default ({ circle, line, polyline, rect, math, tex, numberText, expr }) => {
    const title = {
        en: 'Muon keeps the rotation and sets both singular values to one',
        ko: 'Muon이 회전은 유지하고 두 singular value를 1로 맞추는 과정'
    };
    const { add, mul, sin, cos } = expr;
    const center = [413, 444], unit = 112;
    const a = '$accent', b = '$accent2', quiet = '$muted';
    const derive = {
        theta: mul(Math.PI / 180, 'degrees'),
        first: [mul(unit, 'gain', cos('theta')), mul(-unit, 'gain', sin('theta'))],
        second: [mul(-unit, sin('theta')), mul(-unit, cos('theta'))]
    };
    const point = (x, y) => add(center, mul(x, 'first'), mul(y, 'second'));
    const sample = i => point(Math.cos(i*Math.PI/48), Math.sin(i*Math.PI/48));
    const ring = Array.from({length:97}, (_, i) => sample(i));
    const label = (id, x, y, value, size, fill = '$ink') =>
        math(id, x, y, value, {align:'middle', size, fill});
    const mark = (id, position, r, fill) =>
        circle(id, 0, 0, r, {fill, stroke:'$bg', strokeWidth:3, bind:{position}});
    const tick = (id, from, to, stroke, width, options = {}) =>
        line(id, 0, 0, 0, 0, {stroke, strokeWidth:width, bind:{from,to}, ...options});
    const rows = [
        ['turn', tex`\theta`, 'degrees', 90, '$ink'],
        ['major', tex`\sigma_1`, 'gain', 3, a],
        ['minor', tex`\sigma_2`, 1, 3, b]
    ];
    const chart = [
        [-3,-2,-1,0,1,2,3].map(i => {
            const x = center[0]+unit*i, y = center[1]-unit*i;
            const stroke = i ? '$line' : quiet;
            const style = {stroke, strokeWidth:i ? 2 : 3, opacity:i ? .58 : .72};
            return [line('vertical'+i,x,82,x,806,style),line('horizontal'+i,51,y,775,y,style)];
        }),
        // Dashed reference is the image of the same circle under B_t.
        line('reference-key',92,164,168,164,{stroke:quiet,strokeWidth:4,dash:'9 12',opacity:.8}),
        label('reference-name',240,164,'B_t',45,quiet),
        polyline('reference', Array.from({length:97},(_, i) => [
            center[0]-unit*Math.sin(i*Math.PI/48), center[1]-3*unit*Math.cos(i*Math.PI/48)
        ]), {fill:'none',stroke:quiet,strokeWidth:4,dash:'9 12',opacity:.64}),
        polyline('wash', [], {stroke:'none',fill:a,opacity:.09,bind:{points:ring}}),
        polyline('locus', [], {fill:'none',stroke:'$ink',strokeWidth:5,bind:{points:ring}}),
        Array.from({length:16},(_, i) => i!==0 && i!==4 && mark('point'+i,sample(6*i),7,quiet)),
        [[1,0,a],[0,1,b]].map(([u,v,fill],i) => [
            tick('radius'+i,center,point(u,v),fill,10),
            mark('basis'+i,point(u,v),15,fill)
        ]),
        mark('origin',center,10,'$ink')
    ];
    const nodes = [
        chart,
        label('raw',974,183,tex`B_t=\begin{bmatrix}0&-1\\3&0\end{bmatrix}`,55),
        label('arrow',1178,183,tex`\to`,53,quiet),
        label('polar',1395,183,tex`Q_t=\begin{bmatrix}0&-1\\1&0\end{bmatrix}`,55),
        label('map',1172,365,tex`R_{\theta}\,\operatorname{diag}(\sigma_1,\sigma_2)`,59),
        rows.map(([id,name,value,limit,fill],i) => {
            const y = 498 + 111*i, start = 965, width = 371;
            const length = mul(width/limit,value);
            return [
                label(id+'-label',884,y,name,59,fill),
                rect(id+'-rail',start,y-7,width,14,{fill:'$line',stroke:'none'}),
                i>0 && [1,2].map(k => line(id+'-tick'+k,start+width*k/3,y-19,start+width*k/3,y+19,
                    {stroke:quiet,strokeWidth:2,opacity:.7})),
                rect(id+'-size',start,y-7,1,14,{fill,stroke:'none',bind:{w:length}}),
                numberText(id,1440,y,1,{align:'middle',fill,weight:620,size:52,
                    precision:i ? 2 : 0, suffix:i ? '' : '°', ...(i!==2 ? {bind:{number:value}} : {})})
            ];
        })
    ];
    const stages = [
        [1,0,0,'The solid circle is the input. The dashed ellipse shows the target image under B.',
            '실선은 입력 단위원이고 점선은 B를 곱했을 때 얻게 될 타원이다.'],
        [3,0,1630,'Stretch the first axis by three. The second axis keeps its unit length.',
            '첫 번째 축의 길이는 세 배가 된다. 두 번째 축의 길이는 여전히 1이다.'],
        [3,90,1980,'Rotate both axes by 90 degrees. The ellipse now matches the image under B.',
            '두 축을 함께 90도 돌리면 B가 만드는 타원과 겹친다.'],
        [1,90,1910,'The polar factor keeps the rotation. Both singular values are now one.',
            'Polar factor는 회전을 유지한다. 두 singular value가 모두 1이 되면서 타원이 다시 원이 된다.']
    ];
    const steps = stages.map(([gain,degrees,duration,en,ko],i) => {
        const expectAt = (g,d,at) => {
            const t = d*Math.PI/180;
            return [
                ['major',g],['minor',1],
                ['basis0',[center[0]+unit*g*Math.cos(t),center[1]-unit*g*Math.sin(t)]],
                ['basis1',[center[0]-unit*Math.sin(t),center[1]-unit*Math.cos(t)]]
            ].map(([target,equals]) => ({target,equals,at,tolerance:.01}));
        };
        return {nodes,params:{gain,degrees},caption:{en,ko},duration,
            expect:[...expectAt(gain,degrees,1),...(i ? expectAt((gain+stages[i-1][0])/2,(degrees+stages[i-1][1])/2,.5) : [])]};
    });
    return {title,languages:['en','ko'],appearance:'auto',scenes:[{title,bare:true,derive,steps}]};
};
