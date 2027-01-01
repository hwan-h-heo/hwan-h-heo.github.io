// Isotropic scales in both views preserve GD's right angles.
// x1 is the steep vertical axis. x2 runs horizontally.
export default ({ circle, line, math, polyline, rect, text, tex, expr }) => {
    const title = {
        en: 'Exact line search on a 100:1 quadratic from (−0.01, −1). GD has 36.8% of the original distance left after 50 steps. CG reaches the minimum in two.',
        ko: '곡률비 100∶1인 이차함수에서 (−0.01, −1)로 시작해 exact line search를 썼다. GD는 50회 뒤에도 처음 거리의 36.8%가 남고, CG는 두 번 만에 최소점에 닿는다.'
    };
    const samples = (n, f) => Array.from({ length: n }, (_, i) => f(i));
    const dot = (a,b) => a[0]*b[0] + a[1]*b[1];
    const H = ([u,v]) => [100*u,v];
    const move = (a,b,t) => a.map((v,i) => v + t*b[i]);
    const residual = x => H(x).map(v => -v);
    const best = (x,p) => move(x,p,dot(residual(x),p) / dot(p,H(p)));
    const gd = [[-.01,-1]];
    for (let k = 0; k < 50; k++) {
        const p = residual(gd[k]);
        gd.push(best(gd[k],p));
        if (Math.abs(dot(p,H(gd[k+1]))) > 1e-10) throw Error('GD line minimum');
    }
    const [x0,x1] = gd, p0 = residual(x0), r1 = residual(x1);
    const p1 = move(r1,p0,dot(r1,r1) / dot(p0,p0));
    const optimum = best(x1,p1);
    const left = 100 * Math.hypot(...gd[50]) / Math.hypot(...x0);
    if (left.toFixed(1) !== '36.8' || Math.hypot(...optimum) > 1e-10 ||
        Math.abs(dot(p0,H(p1))) > 1e-10) throw Error('Expected two conjugate steps');
    const orange = '$accent2', green = '$accent', gray = '$muted';
    const main = ([u,v]) => [800+688*v,211-688*u];
    const zoom = ([u,v]) => [237+13700*(1+v),642-13700*u];
    const globalGD = gd.map(main), globalCG = [x0,x1,optimum].map(main);
    const first = gd.slice(0,5).map(zoom);
    const edge = (1490-first[1][0]) / (13700*p1[1]);
    const localCG = [first[1],zoom(move(x1,p1,edge))];
    const exitFraction = edge*p1[1]/(-x1[1]);
    // Both views share one iteration clock. CG exits the inset partway
    // through its second step, then continues to the center in the wide view.
    const { add, sub, mul, min, max, lookup, floor } = expr;
    const length = pts => {
        const d = [0];
        pts.slice(1).forEach(([x,y],i) => d.push(d[i]+Math.hypot(x-pts[i][0],y-pts[i][1])));
        return d.map(v => v/d.at(-1));
    };
    // lookup selects whole entries. Interpolate the arc length between
    // adjacent iterates so even the enlarged path moves continuously.
    const arcAt = (t,values) => {
        const a = lookup(t,values), b = lookup(add(t,1),values);
        return add(a,mul(sub(t,floor(t)),sub(b,a)));
    };
    const depart = max(0,min(1,mul(12,sub('iteration',1))));
    const derive = {
        gdArc: arcAt('iteration',length(globalGD)),
        cgArc: arcAt(min(2,'iteration'),length(globalCG)),
        gdZoom: arcAt(min(3,max(0,sub('iteration',1))),length(first.slice(1))),
        cgZoom: min(1,max(0,mul(sub('iteration',1),1/exitFraction))),
        gdFocus: max(0,min(depart,sub(5,'iteration'))),
        cgFocus: max(0,min(depart,mul(20,sub(1,'cgZoom'))))
    };
    const stroke = (id,path,color,width,opts) => polyline(id,path,{
        fill:'none', stroke:color, strokeWidth:width, ...opts
    });
    const pin = (id,pt,color,r=13,opts) => circle(id,...pt,r,{
        fill:color, stroke:'$bg', strokeWidth:4, ...opts
    });
    const trail = (id,pts,color,arc,width,opacity) => [
        stroke(id+'-path',pts,color,width,{opacity:.55}),
        stroke(id,pts,color,width+1,{bind:{draw:arc}}),
        pin(id+'-tip',[0,0],color,width < 8 ? 6 : 16,{follow:id,strokeWidth:width < 8 ? 1.5 : 4,...(opacity ? {bind:{opacity}} : {})})
    ];
    const label = (id,x,y,value,fill,size=56) =>
        text(id,x,y,value,{size,fill,weight:660,align:'middle'});
    const eq = (id,x,y,value,size=56,fill='$ink') => math(id,x,y,value,{size,fill,align:'middle'});
    const [begin,turn] = first, end = globalGD.at(-1);
    const view = [80,426,1440,432], scale = 688/13700;
    const lens = [112+(view[0]-237)*scale,211-view[3]*scale/2,view[2]*scale,view[3]*scale];
    const nodes = [
        [Math.sqrt(dot(x0,H(x0))),.82,.64,.46,.28].map((a,i) =>
            stroke('level'+i,samples(141,j => {
                const t = j*Math.PI/70;
                return main([a*Math.sin(t)/10,-a*Math.cos(t)]);
            }),gray,3.8,{opacity:.69-i*.065})),
        label('gd-name',340,66,'GD · 50 steps',orange,60),
        label('cg-name',851,66,'CG · 2 steps',green,60),
        stroke('gd-leader',[[end[0],106],[end[0],end[1]-18]],orange,3.5),
        stroke('cg-leader',[[800,110],[800,191]],green,3.5),
        trail('cg',globalCG,green,'cgArc',6),
        trail('gd',globalGD,orange,'gdArc',5),
        pin('minimum',main(optimum),green,13), pin('gd-stop',end,orange,13),
        rect('lens',...lens,{fill:'none',stroke:'$ink',strokeWidth:3,rx:3}),
        line('guide',lens[0],lens[1]+lens[3],view[0],view[1],{stroke:gray,strokeWidth:2.5,dash:'9 9',opacity:.62}),
        eq('curvature',1328,68,tex`\kappa(H)=100`,55,gray),
        eq('start',393,350,tex`x_0=(-0.01,-1)^\top`,50),
        eq('distance',1100,351,tex`\|x_{50}-x^*\|\approx`+left.toFixed(1)+tex`\%\,\|x_0-x^*\|`,51,orange),
        // Level curves through the first five GD iterates.
        rect('inset',...view,{rx:12,fill:'$ink',opacity:.035}),
        first.map((_,i) => stroke('arc'+i,samples(71,j => {
            const u = (j/70-.5)*view[3]/13700;
            return zoom([u,-Math.sqrt(dot(gd[i],H(gd[i]))-100*u*u)]);
        }),gray,3.8,{opacity:.49})),
        trail('turn',first.slice(0,2),'$ink',min(1,'iteration'),8),
        trail('cg-detail',localCG,green,'cgZoom',8,'cgFocus'),
        trail('gd-detail',first.slice(1),orange,'gdZoom',8,'gdFocus'),
        stroke('orthogonal',[[-31,31],[0,62],[31,31]].map(([x,y]) => [turn[0]+x,turn[1]+y]),'$ink',4),
        pin('source',begin,'$ink'), pin('fork',turn,'$ink'),
        eq('x-start',143,776,'x_0',57),
        // Leave the lower right corner free for the article's replay button.
        label('local-cg',1400,580,'CG',green),
        label('local-gd',1400,668,'GD',orange),
        stroke('continue',[[1461,localCG[1][1]-17],localCG[1],[1461,localCG[1][1]+17]],green,7)
    ];
    const stage = (iteration,duration,expect,beats=[]) => ({nodes,params:{iteration},duration,expect,beats});
    const close = (target,pt) => ({target,equals:pt,tolerance:.4});
    const steps = [
        stage(0,0,[close('turn-tip',begin),close('gd-tip',globalGD[0])]),
        stage(1,1300,[close('turn-tip',turn),close('cg-tip',globalCG[1])]),
        stage(50,4250,[close('cg-tip',main(optimum)),close('gd-tip',end),
            {target:'distance',contains:'36.8'}],[
            {at:.14,nodes,params:{iteration:1+exitFraction}},
            {at:.33,nodes,params:{iteration:2}},
            {at:.59,nodes,params:{iteration:4}}
        ])
    ];
    return {title,languages:['en','ko'],appearance:'auto',
        scenes:[{id:'descent',title,bare:true,derive,steps}]};
};
