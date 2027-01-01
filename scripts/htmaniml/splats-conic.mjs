import { diagram, pair, range } from './splats-kernels.mjs';

export default api => diagram(api, pair('Why the inverse covariance is called a conic','Inverse covariance 와 conic'), [
    pair('Slice a circular cone at height 1. Viewed from above, the section is the unit circle.',
         '높이 1에서 원뿔을 자르면 위에서 본 단면은 단위원이다.'),
    pair('Stretch the cone along x by a factor of 2. The ellipse now has inverse variances 1/4 and 1.',
         '원뿔을 x축 방향으로 두 배 늘리면 타원이 된다. 각 축의 분산의 역수는 1/4과 1이다.'),
    pair('Raise the slice to √2. The quadratic form doubles, so the Gaussian response falls from 0.607 to 0.368.',
         '단면의 높이를 √2로 올리면 이차형식의 값은 두 배가 되고 Gaussian 의 값은 0.607에서 0.368로 줄어든다.')
], (i,{segment,oval,dot,eq,polyline}) => {
    const a = i ? 2 : 1, q = i===2 ? 2 : 1, h = Math.sqrt(q);
    const apex = [375,440], level = 440 - 157*h;
    const p = (angle,s) => [375+147*a*Math.cos(angle)*s,440-320*s+65*Math.sin(angle)*s];
    const r = 157*h/320;
    return {nodes:[
        [1,-1].map(s=>[
            polyline('cone'+s,[p(0,s),apex,p(Math.PI,s)],{fill:'$accent',opacity:0.08}),
            oval('rim'+s,[375,440-320*s],147*a,65,0,{stroke:'$muted',strokeWidth:3}),
            range(12).map(k=>segment('generator'+s+'-'+k,apex,p(k*Math.PI/6,s),'$muted',k%6 ? 2:4,{opacity:k%6 ? 0.35:1}))
        ]),
        polyline('section',[[95,level-67],[596,level-67],[655,level+67],[154,level+67],[95,level-67]],
            {fill:'$accent2',opacity:0.17}),
        oval('intersection',[375,level],147*a*r,65*r,0,{fill:'$accent2',opacity:0.42}),
        oval('outline',[375,level],147*a*r,65*r,0,{stroke:'$accent2',strokeWidth:6}),
        segment('view',[697,378],[789,378],'$muted',4,{arrow:true}),
        segment('horizontal',[840,378],[1530,378],'$muted',3,{arrow:true}),
        segment('vertical',[1177,615],[1177,108],'$muted',3,{arrow:true}),
        range(5).map(k=>oval('band'+k,[1177,378],(5-k)*29*a,(5-k)*29,0,{fill:'$accent',opacity:0.1+0.04*k})),
        oval('contour',[1177,378],111*a*h,111*h,0,{stroke:'$accent2',strokeWidth:7}),
        dot('x-intercept',[1177+111*a*h,378],'$accent2',13),
        dot('y-intercept',[1177,378-111*h],'$accent2',13),
        eq('x',1527,438,'x',48),eq('y',1240,114,'y',48),
        eq('curve',1177,673,(i ? '\\tfrac14 x^2' : 'x^2') + '+y^2='+q,62),
        eq('response',1177,791,'e^{-'+q+'/2}\\approx '+Math.exp(-q/2).toFixed(3),57,{fill:'$accent'})
    ],expect:[{target:'response',contains:i===2?'0.368':'0.607'}]};
});
