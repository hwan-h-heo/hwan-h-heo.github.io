<figure data-overview class="case-result case-switch" aria-label="Game engine demos">
  <div data-view="Unreal Engine">
    <a class="case-demo" href="https://www.youtube.com/watch?v=FzoZVsvgVW0" aria-label="Play the pruned Gaussian Splatting scene in Unreal Engine">
      <img src="assets/unreal-demo.webp" width="1280" height="720" fetchpriority="high" alt="The reconstructed park running in the Unreal Engine editor">
      <span>Play Unreal demo</span>
    </a>
  </div>
  <div data-view="Unity">
    <a class="case-demo" href="https://www.youtube.com/watch?v=p5YXFOXWeW0" aria-label="Play the Unity demo with a neural avatar">
      <img src="assets/unity-demo.webp" width="1280" height="720" alt="A character walks through the reconstructed park in Unity">
      <span>Play Unity demo</span>
    </a>
  </div>
</figure>

<h2 id="gaussian-splatting-in-game-engines">Pruning Gaussians for Niagara</h2>

<p>A large splat behind a tree may contribute almost nothing to the image, while a much smaller splat can define the edge of a lamp post. Pruning by size risks losing exactly those fine details.</p>

<p>I ranked each Gaussian by <strong>how much it contributed to the final image</strong> across all training views. We removed the lowest-ranked splats, briefly refined the remaining ones and repeated the process until the scene fit Niagara’s particle budget.</p>

<figure class="case-result case-switch" aria-label="Unreal Engine scene optimization">
  <div data-view="Original">
    <a href="assets/UE_org.png"><img src="assets/original.webp" width="1440" height="815" alt="Original park reconstruction in the Unreal Engine editor" loading="lazy"></a>
  </div>
  <div data-view="Pruned and refined">
    <a href="assets/UE_pruned.png"><img src="assets/pruned.webp" width="1440" height="807" alt="Park reconstruction in Unreal Engine after contribution-based pruning and refinement" loading="lazy"></a>
  </div>
</figure>

<details class="case-derivation">
  <summary>Calculating a Gaussian’s contribution</summary>
  <p>For each pixel $p$ in training view $k$, we multiply a splat’s opacity by the fraction of light that passes through the splats in front of it. Summing over pixels and views gives the contribution of Gaussian $i$.</p>
  $$
  C_i = \sum_k \sum_{p \in \mathcal{P}_k}
  \alpha_{i,k}(p)\prod_{j \prec_{k,p} i}\bigl(1-\alpha_{j,k}(p)\bigr).
  $$
  <p>Here $j \prec_{k,p} i$ means that splat $j$ lies in front of $i$ along the ray through that pixel.</p>
</details>

<h2 id="neural-rendering-with-360-video">Training on the Original Fisheye Images</h2>

<p>We initially trained on panoramas stitched together from two fisheye images. The reconstruction treated stitching seams and warped edges as physical features of the park.</p>

<figure class="case-result">
  <a href="assets/1_360_park_sample.jpg"><img src="assets/park.webp" width="1440" height="720" loading="lazy" alt="Full 360-degree capture of the park, with a path and trees"></a>
  <figcaption>A single panoramic frame from the 360° recording.</figcaption>
</figure>

<p>To bypass stitching, I wrote a <strong>CUDA rasterizer</strong> that projects Gaussians into each lens’s native fisheye view. That let us train directly on the two original images.</p>

<figure class="case-result case-switch lens-comparison" aria-label="Camera projection and reconstruction quality">
  <div data-view="Fisheye">
    <img class="case-projection" loading="lazy" src="assets/fisheye.jpg" width="736" height="525" alt="Fisheye camera projection">
    <img loading="lazy" src="assets/3_comparison_01_final.jpg" width="2183" height="1249" alt="Fisheye reconstruction of the lamp post and path">
    <img loading="lazy" src="assets/3_comparison_02_final.jpg" width="1809" height="1059" alt="Second view reconstructed from fisheye images">
  </div>
  <div data-view="Stitched panorama">
    <img class="case-projection" loading="lazy" src="assets/spherical.jpg" width="736" height="525" alt="Spherical camera projection">
    <img loading="lazy" src="assets/3_comparison_01_first.jpg" width="2950" height="1723" alt="The same part of the park reconstructed from panoramas">
    <img loading="lazy" src="assets/3_comparison_02_first.jpg" width="2474" height="1492" alt="Second view reconstructed from panoramas">
  </div>
</figure>

<p>The <a href="https://www.youtube.com/watch?v=ISm-IL3HzmM">fly-through of the park</a> shows the reconstruction from the fisheye images.</p>

<h2 id="unity">A Third-Person Camera in Unity</h2>

<p>In Unity, the player controls the camera, so the renderer has to draw the park from a new viewpoint as the character moves. I implemented the Gaussian renderer in Unity and used vector quantization to reduce its memory footprint.</p>

<iframe width="720" height="405" src="https://www.youtube.com/embed/3OqbvUaoNFw" loading="lazy" title="Third-person gameplay in the reconstructed park in Unity" allow="encrypted-media; picture-in-picture; fullscreen" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

<p>The accompanying article, <a href="/blogs/posts/can-nerf-be-used-in-game/">Can NeRF Be Used in a Game?</a>, covers the capture process and the experiments that led to the Unity demo.</p>
