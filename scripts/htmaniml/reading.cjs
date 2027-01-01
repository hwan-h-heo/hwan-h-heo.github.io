// Keep the article's original figure labels and credits. A pose is a
// one-based HTManimL step. Omit caption for illustrations that stood alone.
const still = (pose, caption, credit) => ({ mode: 'still', pose, caption, credit });
const auto = (caption, credit) => ({ mode: 'auto', caption, credit });
const interactive = { mode: 'interactive' };
const survey = ['A Survey on 3D Gaussian Splatting', 'https://arxiv.org/abs/2401.03890'];

module.exports = {
    'gwn-sdf': still(4, 'Signed Distance Field'),
    'gwn-turns': still(1, 'Winding Number'),
    'gwn-argument': auto(),
    'gwn-solid-angle': still(2),
    gwn: interactive,
    'gwn-voxels': still(1, 'GWN + UDF from Polygonal Mesh'),
    'gwn-repair': still(3, 'Mesh Repair with GWN'),

    'splats-kernels': still(1, 'NeRF vs. 3D GS',
        ["Kate’s Medium article", 'https://towardsdatascience.com/a-comprehensive-overview-of-gaussian-splatting-e7d570081362']),
    'splats-projection': auto('Projection of a 3D Gaussian',
        ['Differentiable Surface Splatting for Point-based Geometry Processing', 'https://dl.acm.org/doi/10.1145/3355089.3356513']),
    'splats-pinhole': still(1, 'Pinhole camera model', ['Fusion of Imaging and Inertial Sensors for Navigation']),
    'splats-conic': still(2),
    'splats-raster': still(3, 'Forward pass of 3D GS', survey),
    'splats-culling': still(2),
    'splats-presort': still(4, 'Tile-based parallel rendering', survey),
    splats: interactive,
    'splats-rays': still(2, 'NeRF vs. 3D GS', survey),
    'splats-panorama': still(3),

    'flow-intro': still(3),
    'flow-continuous': still(3),
    'flow-condition': auto(),
    'flow-velocity': auto(),
    'flow-mean': still(3),
    'flow-sampling': still(2),
    'flow-training': still(3),
    flow: interactive,
    'flow-transport': auto(),
    'flow-refraction': still(3),
    'flow-potential': still(2, 'Scalar potential (left) and corresponding vector field (right)'),
    'flow-action': still(2),

    'gemm-pipeline': interactive,
    'tomo-radiance': auto(),
    'tomo-transmission': interactive,
    'surfel-projection': auto(),
    'quad-foldover': auto(),
    'pcg-descent': auto(),
    'pcg-condition': auto(),
    'pcg-polar': auto(),
    'pcg-pairing': interactive
};
