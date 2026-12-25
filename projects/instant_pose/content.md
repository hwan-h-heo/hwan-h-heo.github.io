<figure data-overview class="case-result pose-progress">
  <div class="pose-window">
    <img src="assets/vis_pose.png" width="1607" height="481" fetchpriority="high" alt="At initialization the cameras are scattered around the reference positions. After 5,000 iterations they nearly align. At 100,000 iterations the red error vectors have almost disappeared.">
  </div>
  <div class="pose-steps" role="group" aria-label="Training iterations" hidden>
    <button type="button" aria-pressed="true" value="0">Initial</button>
    <button type="button" aria-pressed="false" value="50">5k iterations</button>
    <button type="button" aria-pressed="false" value="100">100k iterations</button>
  </div>
  <figcaption>Each red line connects an estimated camera position to its ground truth. Most of the error disappears within the first 5,000 iterations.</figcaption>
</figure>

<h2 id="method">Why Camera Updates Oscillate</h2>

<p>A small rotation of the camera moves every sample on a ray. To refine the camera pose, the optimizer needs the derivative of the interpolated feature at each sample with respect to its position.</p>

<p>Trilinear interpolation keeps the feature continuous across cells. Its derivative along a grid axis depends on the differences between pairs of corner features. As a sample crosses a boundary, a new set of corners determines the slope, which can change sign abruptly.</p>

<img class="project-media" src="assets/pose_fig2.png" width="1534" height="433" loading="lazy" alt="The interpolated feature is continuous. The red derivative jumps between cells, while the blue cosine-weighted derivative varies smoothly.">

<h2 id="gradient-smoothing">Smoothing the Backward Pass</h2>

<p>Smoothing the interpolation weights with a cosine function also shifts the effective sample positions toward cell boundaries. That hurts reconstruction quality. A <strong>straight-through estimator</strong> let us keep the original trilinear values and apply the correction only during backpropagation.</p>

<p>We adjusted the learning rate at each grid level so the coarse levels could guide camera alignment before the finer levels began fitting high-frequency detail.</p>

<details class="case-derivation">
  <summary>Derivation of the coordinate gradient</summary>
  <img class="project-media" src="assets/hash_grid.png" width="1754" height="945" alt="Hash-table lookups at the corners of a multi-resolution grid" loading="lazy">
  <p>In three dimensions, a sample draws on the features at the eight corners of its cell. The hash indices are discrete, so differentiating with respect to position leaves only the derivatives of the interpolation weights. At level $l$, the Jacobian is</p>
$$
\begin{aligned}
\nabla_{\mathbf{x}}\mathbf{h}_{l}(\mathbf{x})
&amp;=
\left[
\frac{\partial \mathbf{h}_{l}(\mathbf{x})}{\partial x_1},
\dots,
\frac{\partial \mathbf{h}_{l}(\mathbf{x})}{\partial x_d}
\right] \\
&amp;=
\sum_{i=1}^{2^{d}}
\mathcal{H}_{l}\big(h_{l}(\mathbf{c}_{i,l}(\mathbf{x}))\big)
\left[
\frac{\partial w_{i,l}(\mathbf{x})}{\partial x_1},
\dots,
\frac{\partial w_{i,l}(\mathbf{x})}{\partial x_d}
\right].
\end{aligned}
$$

<p>Pair the corners of the unit hypercube along axis $k$. Let $\bar{i}_k$ denote the index of the corner opposite $i$ along this axis.
The $2^d$ corners form $2^{d-1}$ pairs. Within each pair, the derivatives of the interpolation weights have opposite signs.</p>

$$
\frac{\partial w_{\bar{i}_k,l}(\mathbf{x})}{\partial x_k}
=
-\frac{\partial w_{i,l}(\mathbf{x})}{\partial x_k}.
$$

<p>Pairing the terms gives the following expression for the $k$-th Jacobian component.</p>

$$
\begin{aligned}
\frac{\partial \mathbf{h}_{l}(\mathbf{x})}{\partial x_k}
&amp;=
\sum_{i=1}^{2^{d}}
\mathcal{H}_{l}\big(h_{l}(\mathbf{c}_{i,l}(\mathbf{x}))\big)
\frac{\partial w_{i,l}(\mathbf{x})}{\partial x_k} \\
&amp;=
\sum_{i=1}^{2^{d-1}}
\left[
\mathcal{H}_{l}\big(h_{l}(\mathbf{c}_{i,l}(\mathbf{x}))\big)
-
\mathcal{H}_{l}\big(h_{l}(\mathbf{c}_{\bar{i}_k,l}(\mathbf{x}))\big)
\right]
\prod_{j \neq k}
\left(1-\left|\mathbf{x}_{l}-\mathbf{c}_{i,l}(\mathbf{x})\right|_j\right).
\end{aligned}
$$

<p>The interpolation terms sum to one.</p>

$$
\sum_{i=1}^{2^{d-1}}
\prod_{j \neq k}
\left(1-\left|\mathbf{x}_{l}-\mathbf{c}_{i,l}(\mathbf{x})\right|_j\right)
=1.
$$

<p>Therefore, $\partial\mathbf{h}_{l}(\mathbf{x})/\partial x_k$ is a convex combination of paired hash-entry differences.
With the other coordinates fixed, this derivative stays constant along the $k$-th axis within a cell.
It can jump at the next boundary, causing the pose gradient to oscillate.</p>

<p>We smooth the gradient using the following cosine weighting.</p>

$$
\delta(w_{i,l})
=
\frac{1-\cos(\pi w_{i,l})}{2},
\qquad
\nabla_x\delta(w_{i,l})
=
\frac{\pi}{2}\sin(\pi w_{i,l})\nabla_x w_{i,l}.
$$

<h3>Straight-through estimator</h3>

<p>Applying the cosine weights in the forward pass changes the feature values that Instant-NGP uses for reconstruction.
To preserve the original values, we add a correction and subtract a detached copy of it.</p>

$$
\hat{w}_{i,l}
=
w_{i,l}
+\lambda\delta(w_{i,l})
-\lambda\tilde{\delta}(w_{i,l}),
$$

<p>where $\tilde{\delta}(w_{i,l})$ denotes a value detached from the computational graph.
The two smooth terms cancel numerically in the forward pass, and the non-detached term contributes its derivative during backpropagation.</p>
</details>

<h2 id="experiments">Speed and Registration Accuracy</h2>

<p>Training on the Hotdog scene from NeRF-Synthetic took <strong>40 minutes</strong> with Instant Pose, 12 hours with GARF and 14 hours with BARF. The plot compares image quality against the time per iteration.</p>

<img class="project-media project-compact-result" src="assets/training_time.png" width="855" height="382" loading="lazy" alt="Our method achieves higher PSNR with about one twentieth of the iteration time of GARF and BARF.">

<p>We also tested how much of the gain came from the gradient correction. With the same coarse-to-fine schedule, adding gradient smoothing and the straight-through estimator reduced rotation error on Hotdog from <strong>0.977° to 0.234°</strong>.</p>

<details class="case-derivation">
  <summary>Registration results and ablations</summary>
  <a href="assets/table.png" aria-label="Open the full-resolution results tables"><img class="project-media" src="assets/table.png" width="1599" height="1440" alt="LLFF registration and rendering results, component ablations and COLMAP initialization experiments" loading="lazy"></a>
</details>

<p>On LLFF, refining the camera poses that COLMAP supplied raised mean PSNR from 25.55 to 26.73 dB. <a href="https://proceedings.mlr.press/v202/heo23a/heo23a.pdf#page=8">Tables 3–5 of the ICML paper</a> report the full results.</p>
