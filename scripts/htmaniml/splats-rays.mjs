import { diagram, pair, colors, range } from './splats-kernels.mjs';

export default api => {
    const points = [[194,359],[403,279],[612,199]];
    const splats = [[1102,386,193,106,32],[1294,369,197,102,-47],[1192,542,160,103,73]];
    const x = [1190,440];
    return diagram(api,pair('What changes between queries?','각 단계에서 달라지는 좌표'),[
        pair('On the left, NeRF evaluates the field at the first point on a ray. On the right, the first projected Gaussian is evaluated at one pixel.',
             '왼쪽은 ray 위의 첫 점에서 NeRF 를 평가한다. 오른쪽은 픽셀 하나에서 첫 번째 2D Gaussian 의 값을 구한다.'),
        pair('The next NeRF query moves to a new 3D point. The second Gaussian uses exactly the same 2D pixel.',
             'NeRF 는 다음 3D 좌표로 이동한다. 두 번째 Gaussian 은 앞에서와 같은 2D pixel 에서 평가한다.'),
        pair('Three distinct 3D positions go through the MLP. On the right, only the Gaussian index changes.',
             'MLP 에는 서로 다른 3D 좌표 세 개가 입력된다. 오른쪽에서는 Gaussian 의 index 만 달라진다.')
    ], (i,{segment,grid,eq,splat,dot,label,rect})=>{
        const columns = [[237,3],[391,4],[545,3]];
        const neurons = columns.map(([cx,count])=>range(count).map(k=>[cx,603+(k-(count-1)/2)*61]));
        return { nodes:[
            label('nerf',390,93,'NeRF',59),label('gs',1190,93,'3D GS',59),
            segment('divide',[802,90],[802,827],'$line',2),
            segment('ray',[82,402],[716,159],'$ink',5,{arrow:true}),
            points.map((p,k)=>dot('sample'+k,p,'$muted',13)),
            segment('connection',points[i],neurons[0][1],colors[i],5,{dash:'10 10'}),
            dot('probe',points[i],colors[i],23),
            neurons.slice(1).map((col,j)=>col.map((to,k)=>neurons[j].map((from,l)=>
                segment('weight'+j+k+l,from,to,'$muted',3,{opacity:0.58})))),
            neurons.map((col,j)=>col.map((p,k)=>dot('node'+j+k,p,colors[i],18))),
            label('network',550,448,'MLP',42,'$muted'),
            eq('input',382,806,'r(t_{'+(i+1)+'})',64),
            grid('coordinates',930,180,520,11),
            splats.map(([cx,cy,a,b,t],k)=>splat('g'+k,[cx,cy],a,b,t,colors[k],i===k ? 1 : 0.2)),
            rect('pixel',x[0]-22,x[1]-22,44,44,{fill:'$bg',stroke:'$ink',strokeWidth:5}),
            dot('fixed',x,colors[i],12),
            eq('density',1190,806,'g_{'+(i+1)+'}^{2D}(x)',62)
        ], expect:[{target:'fixed',equals:[1190,440]},{target:'probe',equals:points[i]}] };
    });
};
