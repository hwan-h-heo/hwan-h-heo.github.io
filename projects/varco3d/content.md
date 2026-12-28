<h2 id="mesh-comparison">Geometry Processing</h2>

<p>I developed an in-house <a href="/blogs/posts/quad-remesh/">quad remesher</a> based on <strong>mixed-integer programming (MIP)</strong> and implemented its lattice quadratic solver in CUDA. On the meshes we tested, it ran <strong>at least 5× as fast</strong> as <a href="https://exoside.com/">Exoside’s Quad Remesher</a> with comparable visual quality. It subsequently replaced the commercial solution in VARCO 3D’s production pipeline.</p>

<p>The geometry processing pipeline also includes a <abbr title="quadric error metric">QEM</abbr>-based triangle decimator and a tile-based UV unwrapper. The high-poly mesh below has about 3M faces after an initial decimation pass.</p>

<figure class="mesh-comparison" aria-label="Original high-poly mesh and quad remesh">
    <div class="mesh-controls" role="group" aria-label="Rendering mode" hidden>
        <button type="button" aria-controls="mesh-wire" aria-pressed="true">Topology</button>
        <button type="button" aria-controls="mesh-shape" aria-pressed="false">Surface</button>
        <button type="button" aria-controls="mesh-normals" aria-pressed="false" aria-label="Baked normals">Baked</button>
        <button type="button" aria-controls="mesh-result" aria-pressed="false">Textured</button>
        <button type="button" class="mesh-zoom" aria-label="2× magnification" aria-pressed="false">2×</button>
    </div>
    <div class="mesh-frame">
        <div class="mesh-pass" id="mesh-wire">
            <img loading="lazy" src="./assets/troll-source-wire.webp" width="2160" height="2160" alt="Dense triangular wireframe across the original troll’s brow, eyes and cheeks">
            <img loading="lazy" src="./assets/troll-50k-wire.webp" width="1440" height="1440" alt="Quad edge loops following the eyes, nose and mouth">
        </div>
        <div class="mesh-pass" id="mesh-shape" hidden>
            <img loading="lazy" src="./assets/troll-source.webp" width="1440" height="1440" alt="Flat-shaded high-poly geometry">
            <img loading="lazy" src="./assets/troll-50k-clay.webp" width="1440" height="1440" alt="Flat-shaded quad geometry before baking">
        </div>
        <div class="mesh-pass" id="mesh-normals" hidden>
            <img loading="lazy" src="./assets/troll-source-shaded.webp" width="1440" height="1440" alt="High-poly surface under neutral lighting">
            <img loading="lazy" src="./assets/troll-50k-baked.webp" width="1440" height="1440" alt="Quad mesh with fine skin folds restored by the baked 2K normal map">
        </div>
        <div class="mesh-pass" id="mesh-result" hidden>
            <img loading="lazy" src="./assets/troll-source-textured.webp" width="1440" height="1440" alt="Textured high-poly troll">
            <img loading="lazy" src="./assets/troll-50k-textured.webp" width="1440" height="1440" alt="Quad remesh with 4K base color and 2K baked normals">
        </div>
        <div class="mesh-labels" aria-hidden="true">
            <div><span>Original</span></div>
            <div><span>Quad remesh</span></div>
        </div>
        <input type="range" min="0" max="100" value="50" aria-label="Reveal more of the original mesh" hidden>
        <div class="mesh-divider" aria-hidden="true">
            <svg width="22" height="12" viewBox="0 0 22 12" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2 2 6l4 4M16 2l4 4-4 4"/></svg>
        </div>
    </div>
    <figcaption>
        <span><span class="mesh-caption-name">Original </span>2,897,730 triangles</span>
        <span><span class="mesh-caption-name">Quad remesh </span>48,087 quads · 112 triangles</span>
    </figcaption>
</figure>

<table class="mesh-benchmarks" id="asset-delivery">
    <caption>Production benchmarks</caption>
    <thead><tr><th scope="col">Stage</th><th scope="col">Workload</th><th scope="col">Time</th></tr></thead>
    <tbody>
        <tr><th scope="row">Cleanup, remeshing and QEM decimation</th><td>3M → 10K faces</td><td>~5 s</td></tr>
        <tr><th scope="row">UV unwrapping</th><td>Up to 3M faces</td><td>&lt;30 s avg.</td></tr>
        <tr><th scope="row">Multi-view texture projection</th><td>8K UV map</td><td>~2 s</td></tr>
    </tbody>
</table>

<h2 id="inference">Inference Optimization</h2>

<p>Two optimizations reduced 15-step denoising latency in <a href="https://3d.varco.ai/resources/release-notes/2026-07-01-varco-3d-2-0">VARCO 3D 2.0</a> by <strong>25.66% without quantization</strong>.</p>

<p>Version 2.0 replaced the dense DiT and VecSet-based ShapeVAE with a sparse DiT and a Sparse DC VAE. With the sparse architecture, the number of active tokens depends on the shape. Across ten production assets, it ranged from 3,664 to 30,227.</p>

<p>I cached the output of null-context attention across denoising steps and fused memory-bound operations with custom CUDA kernels and cuBLASLt epilogues.</p>

<figure class="latency-chart">
    <figcaption>Reduction in 15-step denoising latency vs. eager execution</figcaption>
    <div><span>Null-context cache</span><b>4.37%</b><meter min="0" max="30" value="4.37" aria-label="Null-context cache" aria-valuetext="4.37% reduction"></meter></div>
    <div><span>Kernel fusion</span><b>18.73%</b><meter min="0" max="30" value="18.734" aria-label="Kernel fusion" aria-valuetext="18.73% reduction"></meter></div>
    <div><strong>Combined</strong><strong>25.66%</strong><meter min="0" max="30" value="25.66" aria-label="Combined" aria-valuetext="25.66% reduction"></meter></div>
    <p>Mean per-asset reduction across 10 assets · NVIDIA A100 · BF16 · CUDA-synchronized timings</p>
</figure>

<p>The fused kernels passed numerical accuracy checks before deployment. The production system retains the reference implementation as a fallback. <a href="/blogs/posts/optimizing-sparse-3d-generation-inference/">Read the profiling and benchmark results</a>.</p>
