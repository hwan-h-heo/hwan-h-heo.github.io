// The two charts use identical units. AB is fixed. Only C moves normal to AB,
// so the determinant for ABC is its signed altitude divided by its original one.
export default ({ text, math, tex, line, circle, polyline, numberText, expr }) => {
    const title = { en: 'Signed area across a fold-over', ko: 'Fold-over와 signed area' };
    const { add, mul, max, min, div, neg } = expr;
    const half = 176, height = 204, offset = .22, y = 427;
    const green = '#117f74', purple = '#7253bc', red = '#c43c4a';
    const appearance = { [green]: ['#117f74','#4ac5b4'], [purple]: ['#7253bc','#b29aef'], [red]: ['#c43c4a','#ff7380'] };
    const movingX = 1315, dx = half * offset;
    // Clip the moving face against its neighbour analytically. Until its apex
    // exits the other triangle the entire moving face is the overlap. After
    // that, intersect the two inner slanted edges. The base remains AB.
    const derive = {
        cy: add(y, mul(height, 'det')),
        t: max(0, neg('det')),
        u: min(1, div(2, mul(1 + offset, add(1, 't')))),
        peak: [add(movingX - half, mul(half + dx, 'u')), add(y, mul(-height, 'u', 't'))]
    };
    const label = (id,x,y,s) => text(id,x,y,s,{size:44,weight:640,align:'middle'});
    const tip = (id,x,y,color,bind) => circle(id,x,y,12,{fill:color,stroke:'$bg',strokeWidth:4,bind});
    const edge = (id,a,b) => line(id,...a,...b,{stroke:'$accent2',strokeWidth:9});
    const tri = (id,points,fill,opacity) => polyline(id,[...points,points[0]],{stroke:'none',fill,opacity});
    const letter = (id,x,y,s,style={}) => math(id,x,y,s,{size:53,align:'middle',...style});
    const vertexName = (id,x,y,s,style={}) => [
        circle(id+'Back',x,y,28,{fill:'$bg',opacity:.92,bind:style.bind}),
        letter(id,x,y,s,style)
    ];
    // A small oblique view of the two faces in their original one-ring.
    const a=[390,422], b=[171,467], d=[231,272], c=[309,584];
    const ring=[[35,443],[93,302],[199,209],[360,236],[478,356],[503,485],[410,590],[325,673],[157,644],[75,557]];
    const inner=[b,d,d,d,a,a,c,c,c,b];
    const patch = ring.flatMap((point,i) => {
        const j=(i+1)%ring.length;
        const face=(suffix,ps) => polyline('patch'+i+suffix,[...ps,ps[0]],{
            fill:i%3===0?'$surface':'$line',stroke:'$muted',strokeWidth:2.5,opacity:.56
        });
        return [face('outer',[point,ring[j],inner[i]]),
            ...(inner[i]===inner[j]?[]:[face('inner',[inner[i],ring[j],inner[j]])])];
    });
    const chart=(x,live) => {
        const id=live?'live':'ref';
        const A=[x+half,y],B=[x-half,y],D=[x-dx,y-height],C=[x+dx,y+height];
        const tipY=live?'cy':C[1];
        // Reserve the bottom right corner for the article replay control.
        const valueX=x-(live?74:30);
        const dot=[x+dx,tipY];
        return [
            [-3,-2,-1,0,1,2,3].map(i=>[
                line(id+'gridX'+i,x+i*70,183,x+i*70,671,{stroke:'$line',strokeWidth:2,opacity:.55}),
                line(id+'gridY'+i,x-210,y+i*70,x+210,y+i*70,{stroke:'$line',strokeWidth:2,opacity:.55})
            ]),
            tri(id+'fixed',[A,B,D],green,.28),
            polyline(id+'outline',[A,D,B],{fill:'none',stroke:green,strokeWidth:5}),
            polyline(id+'face',[],{fill:purple,opacity:.3,stroke:'none',bind:{points:[A,dot,B,A]}}),
            ...(live?[
                polyline('overlap',[],{fill:red,opacity:.9,stroke:'none',bind:{points:[A,'peak',B,A]}}),
                line('locus',C[0],y-height,C[0],C[1],{stroke:'$muted',strokeWidth:3,dash:'8 10',opacity:.68})
            ]:[]),
            polyline(id+'edges',[],{stroke:purple,strokeWidth:5,fill:'none',bind:{points:[A,dot,B]}}),
            edge(id+'base',B,A),
            tip(id+'A',...A,'$ink'),tip(id+'B',...B,'$ink'),tip(id+'D',...D,green),
            tip(id+'C',...C,purple,live?{y:'cy'}:undefined),
            letter(id+'Aname',x+half+36,y,'A'),letter(id+'Bname',x-half-36,y,'B'),
            vertexName(id+'Cname',C[0]+49,C[1],'C',{fill:purple,...(live?{bind:{y:'cy'}}:{})}),
            letter(id+'det',valueX+16,770,tex`\det J_f =`,{size:60,align:'end'}),
            numberText(id+'value',valueX+28,770,1,{size:56,weight:640,precision:2,fill:purple,...(live?{bind:{number:'det'}}:{})})
        ];
    };
    const nodes=[
        label('source',270,89,'Surface'),label('uv',790,89,'Unfolding'),label('move',movingX,89,'Moving vertex'),
        patch,tri('upper',[a,d,b],green,.64),tri('lower',[a,c,b],purple,.65),edge('ab',b,a),
        tip('a',...a,'$ink'),tip('b',...b,'$ink'),tip('c',...c,purple),tip('d',...d,green),
        vertexName('A',a[0]+40,a[1]-29,'A'),vertexName('B',b[0]-43,b[1]-24,'B'),vertexName('C',c[0]+29,c[1]+39,'C'),
        letter('selected',270,780,tex`f=\triangle ABC`,{size:58,fill:purple}),
        chart(790,false),chart(movingX,true)
    ];
    const steps=[
        [-1,0,'The red area belongs to both faces. Follow C back across the shared edge.',
          '두 face가 포개진 부분이 빨간색이다. C가 공통 edge를 건너는 과정을 따라가 보자.'],
        [1,2100,'C and the opposite vertex lie on different sides of AB.',
          'C가 AB의 반대편으로 돌아오면 두 face가 더 이상 겹치지 않는다.'],
        [0,1480,'When C lands on AB the triangle has zero area.',
          'C가 AB 위에 놓이는 순간 삼각형의 넓이가 0이 된다.'],
        [-1,1740,'As C crosses AB the orientation reverses. The red overlap grows.',
          'C가 AB를 넘으면 orientation이 뒤집히며 두 face가 겹치기 시작한다.']
    ].map(([det,duration,en,ko],i)=>({
        nodes,params:{det},duration:i?duration:500,caption:{en,ko},
        expect:[{target:'livevalue',equals:det},{target:'refvalue',equals:1}]
    }));
    return {title,languages:['en','ko'],appearance,scenes:[{title,bare:true,derive,steps}]};
};
