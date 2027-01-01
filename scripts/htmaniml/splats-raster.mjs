import { diagram, pair, colors, range } from './splats-kernels.mjs';

export default api => {
    const tiles = [ [0,1,2,3], [0,1], [2] ];
    const depth = [4,2,3];
    const centers = [[466,453],[412,237],[249,638]];
    const radii = [[181,114,35],[162,78,-9],[95,117,28]];
    const records = tiles.flatMap((indices,k)=>indices.map(tile=>({k,tile})));
    return diagram(api,pair('From footprints to tile lists','투영된 Gaussian 에서 tile 목록까지'),[
        pair('A 32 × 32 image has four 16 × 16 tiles. The three splats have depths 4, 2 and 3.',
             '32 × 32 영상을 16 × 16 tile 네 개로 나눈다. 세 Gaussian 의 깊이는 각각 4, 2, 3이다.'),
        pair('The footprints touch four, two and one tiles. Three splats produce seven tile entries.',
             '각 Gaussian 이 걸치는 tile 은 네 개, 두 개, 한 개이므로 목록에는 모두 일곱 항목이 생긴다.'),
        pair('Sort each tile’s entries by depth. In the top two tiles the blue splat now comes first.',
             '각 tile 의 항목을 깊이순으로 정렬한다. 위쪽 두 tile 에서는 파란 Gaussian 이 앞에 온다.')
    ],(i,{grid,segment,dot,label,eq,splat})=>({
        nodes:[
            grid('tile',95,95,710,32),grid('boundary',95,95,710,2,'$muted'),
            range(4).map(k=>eq('id'+k,141+355*(k%2),(k < 2 ? 146 : 751),'\\mathcal{T}_{'+(k+1)+'}',50)),
            centers.map((p,k)=>splat('g'+k,p,...radii[k],colors[k])),
            label('legend',1218,107,i ? 'Tile lists' : 'Depth',53),
            i===0 && depth.map((z,k)=>[
                dot('key'+k,[1090,275+k*180],colors[k],38),
                eq('key-depth'+k,1284,275+k*180,'z='+z,64)
            ]),
            range(4).map(tile=>i>0 && [
                eq('row'+tile,970,265+148*tile,'\\mathcal{T}_{'+(tile+1)+'}',57),
                segment('base'+tile,[1050,265+148*tile],[1500,265+148*tile],'$line',4)
            ]),
            records.map(({tile,k},j)=>{
                const inTile = records.filter(r=>r.tile===tile);
                if(i===2)inTile.sort((a,b)=>depth[a.k]-depth[b.k]);
                const slot = inTile.findIndex(r=>r.k===k);
                const [x,y] = i ? [1135+217*slot,265+148*tile] : centers[k];
                const via = i===2 && inTile.length>1 ? [1243,y+(k===0 ? 75 : -75)] : undefined;
                return [dot('entry'+j,[x,y],colors[k],i ? 34 : 9,{opacity:i?1:0,via}),
                    label('value'+j,x,y,depth[k],43,'$bg',{opacity:i?1:0,via})];
            }),
            i>0 && eq('total',1218,822,'4+2+1='+records.length,55)
        ],
        timeline:i===1 ? { tracks:[
            {target:records.map((_,j)=>'value'+j),channel:'opacity',from:810,to:1140},
            {target:'total',from:825}
        ] } : undefined,
        expect:i===2 ? [{target:'entry4',equals:[1135,265]},{target:'total',contains:'=7'}] : undefined
    }));
};
