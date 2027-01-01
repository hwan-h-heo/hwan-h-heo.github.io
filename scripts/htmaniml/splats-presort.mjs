import { diagram, pair, colors, range } from './splats-kernels.mjs';

export default api => {
    const points = [[257.5,437.5],[437.5,437.5],[617.5,437.5]];
    const splats = [[360,397,191,115,22],[529,478,183,119,-31],[442,367,118,182,-17]];
    const covered = (k,[x,y])=>{
        const [cx,cy,a,b,angle] = splats[k];
        const t = angle*Math.PI/180, c = Math.cos(t), s = Math.sin(t);
        return ((c*(x-cx)+s*(y-cy))/a)**2 + ((c*(y-cy)-s*(x-cx))/b)**2 <= 1;
    };
    return diagram(api,pair('Three pixels read one sorted list','같은 sorted list 를 읽는 세 pixel'),[
        pair('Three threads in a tile read the same list. The outlines mark the cutoff used in this example.',
             '한 tile 의 세 thread 가 같은 목록을 읽는다. 여기서는 타원 경계를 기여 여부를 판단하는 기준으로 삼았다.'),
        pair('At depth 2 only A and B fall inside the first footprint. C skips it.',
             '깊이 2인 첫 Gaussian 에는 A와 B만 들어간다. C는 이 항목을 건너뛴다.'),
        pair('The next entry covers B and C. All three threads advance together.',
             '다음 항목은 B와 C를 덮는다. 세 thread 는 같은 순서로 다음 항목을 읽는다.'),
        pair('Only B uses all three splats. A and C each use one, despite sharing the same sorted list.',
             '같은 목록을 읽어도 B만 세 항목을 모두 사용한다. A와 C는 각각 하나만 사용한다.')
    ], (i,{grid,splat,eq,segment,dot,label,rect})=>({
        nodes:[
            grid('tile',100,100,720,16),
            splats.map(([x,y,a,b,t],k)=>splat('splat'+k,[x,y],a,b,t,colors[k],i && i<3 && i!==k+1 ? 0.18:1)),
            points.map(([x,y],k)=>[
                rect('sample'+k,x-22.5,y-22.5,45,45,{fill:'$bg',stroke:'$ink',strokeWidth:5}),
                segment('lead'+k,[x,y+25],[x,681],'$muted',3,{dash:'8 8'}),
                label('name'+k,x,730,'ABC'[k],52),
                label('col'+k,1180+142*k,193,'ABC'[k],52)
            ]),
            range(3).map(k=>[
                eq('depth'+k,976,325+k*175,'z='+[2,4,6][k],56,{fill:colors[k]}),
                segment('track'+k,[1108,325+k*175],[1535,325+k*175],'$line',3),
                points.map((p,j)=>{
                    const pass = covered(k,p);
                    return dot('pass'+k+j,[1180+j*142,325+k*175],i>k && pass ? colors[k] : '$bg',29,
                        {stroke:i>k ? colors[k] : '$line',strokeWidth:5});
                })
            ]),
            rect('head',873,258+175*Math.max(0,i-1),679,134,{fill:'none',stroke:'$muted',strokeWidth:3,opacity:i && i<3?1:0})
        ],
        expect:i && i<3 ? [{target:'head',equals:[1212.5,325+175*(i-1)]}] : undefined
    }));
};
