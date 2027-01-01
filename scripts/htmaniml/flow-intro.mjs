// One fixed input, one invertible map and three realizations of a Gaussian kernel.
export default ({ circle, line, text, math, tex, polyline }) => {
    const title = { en: 'What does a second run change?', ko: '같은 입력을 두 번 변환하면?' };
    const runs = [[.6,-1.1,.9,-.45,.8,1.2],[-1,-.55,.9,-1.3,.2,-.9],[.9,.4,-.7,.1,-1.5,-.25]];
    const colors = ['$accent2','$accent','$muted'];
    const tracks = runs.map(noise => {
        const values = [2];
        for (const z of noise) values.push(.8 * values.at(-1) + .6 * z);
        return values.map((x, i) => [355 + i * 184, 671 - x * 72]);
    });
    const label = { size: 58, weight: 640 };
    const draw = k => [
        text('upper', 60, 199, 'Flow', { ...label, fill:'$accent' }),
        text('lower', 60, 536, 'Diffusion', { ...label, fill:'$accent2', size:53 }),
        line('divider', 60, 372, 1540, 372, {stroke:'$line',strokeWidth:3}),
        ...[0,1].map(i => {
            const y = i ? 527 : 199;
            return [circle('seed'+i, 355, y, 22, {fill:'$ink'}),
                math('input'+i, 355, y + (i ? 89 : 95), 'x=2', {size:57,align:'middle'})];
        }),
        line('forward', 390, 199, 874, 199, {arrow:true, stroke:'$accent',strokeWidth:8}),
        math('function', 626, 109, tex`f(x)=\tfrac{x}{2}`, {size:64,align:'middle'}),
        circle('latent', 907, 199, 21, {fill:'$accent'}),
        math('code', 907, 294, 'z=1', {size:57,align:'middle'}),
        k > 0 && [
            line('inverse', 944, 199, 1424, 199, {arrow:true,stroke:'$accent',strokeWidth:8}),
            math('inverse-rule', 1180, 109, 'f^{-1}(z)=2z', {size:60,align:'middle'}),
            circle('original', 1459, 199, 22, {fill:'$ink',delay:.66}),
            math('return', 1459, 294, 'x=2', {size:57,align:'middle',delay:.66})
        ],
        math('gaussian', 913, 447, tex`x_{k+1}=0.8 x_k+0.6\epsilon_k`, {size:54,align:'middle'}),
        tracks.map((points, i) => {
            const count = k ? 6 : 1;
            const trail = points.map((p,j) => points[Math.min(j,count)]);
            const color = colors[i];
            return [
                polyline('sample-'+i,trail,{stroke:color,strokeWidth:6,fill:'none',opacity:i>0&&k<2?.10:.95}),
                ...points.slice(1).map((p,j) => circle('hit-'+i+'-'+j,...trail[j+1],j===count-1?16:9,{
                    fill:color,opacity:j>=count||i>0&&k<2?0:1
                }))
            ];
        })
    ];
    const captions = [
        ['Both rows start at 2. The function fixes the upper output. The lower step also draws a noise value.',
         '두 줄 모두 2에서 출발한다. 위에서는 함수가 출력을 결정하고 아래에서는 노이즈도 하나 뽑는다.'],
        ['The inverse map recovers 2 exactly. Follow the orange sample through six noising steps.',
         '위에서는 역함수로 2를 되찾는다. 아래에서는 주황색 점에 여섯 번 노이즈를 섞었다.'],
        ['Keep the starting point and the rule. New noise draws give different paths through the same process.',
         '시작점과 규칙은 그대로 두고 노이즈만 다시 뽑았다. 같은 과정에서도 경로가 갈라진다.']
    ];
    return {title,appearance:'auto',languages:['en','ko'],scenes:[{id:'compare',title,bare:true,
        steps:captions.map(([en,ko],k)=>({nodes:draw(k),caption:{en,ko},duration:1600}))}]};
};
