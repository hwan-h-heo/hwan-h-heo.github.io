<figure data-overview class="case-result">
  <a href="assets/qual.png"><picture><source srcset="assets/landmarks.webp" type="image/webp"><img src="assets/qual.png" width="1440" height="980" fetchpriority="high" alt="Novel views of the Taj Mahal, Trevi Fountain and Brandenburg Gate across five methods and the reference photographs"></picture></a>
  <figcaption>The last two columns compare SF-NeRF with the reference photographs. <a href="assets/qual.png">Full comparison</a></figcaption>
</figure>

<h2 id="experiments">Lighting Changes and Occlusions</h2>

<p>A photograph taken in shadow still tells us something about the shape of a facade. When someone walks in front of it, the image gives us no direct information about the wall behind them. A reconstruction method needs to treat those two kinds of variation differently.</p>

<p>I helped design the evaluation and ran the baseline experiments with <strong>Latent NeRF</strong> and <strong>NeRF-W</strong>. We used the Phototourism dataset to test how well each approach separated changes in appearance from temporary occlusions with few training views.</p>

<figure class="case-result">
  <a href="assets/qual2.png"><img src="assets/qual2.png" loading="lazy" width="1706" height="1462" alt="Transient masks and recovered static views of three landmarks, with the SF-NeRF prediction on the right"></a>
  <figcaption>Yellow marks the regions each method identifies as transient. The row beneath each mask shows the corresponding reconstruction.</figcaption>
</figure>

<h2 id="method">Separating Visitors from the Scene</h2>

<p>Latent NeRF gives each photograph an appearance embedding to account for changes in lighting. NeRF-W also models transient objects, but it has little evidence to learn from when photographs barely overlap.</p>

<p>SF-NeRF draws on the image features of a pretrained <strong>DINO</strong> encoder. A small network called FilterNet uses these features to estimate the color, opacity and uncertainty of transient objects at each pixel. That leaves the radiance field to model the landmark itself.</p>

<img class="project-media" src="assets/main.png" loading="lazy" width="1656" height="654" alt="FilterNet predicts image-specific occlusions and blends them with the static scene rendered by a NeRF">

<details class="case-derivation">
  <summary>Blending the static and transient predictions</summary>
  <p>For a ray $\mathbf r$, volume rendering integrates the color of the static scene. The appearance embedding $\mathbf l_i$ accounts for illumination in photograph $i$.</p>
  $$
  \begin{aligned}
  \mathbf{c}_{i,k} &amp;= \mathrm{MLP}_{\theta_2}(\gamma_{\mathbf{d}}(\mathbf{d}),\mathbf{z}_k,\mathbf l_i),\\
  C_i(\mathbf r) &amp;= \sum_{k=1}^K T(t_k)\,\alpha(t_k)\,\mathbf{c}_{i,k}.
  \end{aligned}
  $$
  <p>At the corresponding pixel, FilterNet predicts transient color $C_i^{(\tau)}$ and opacity $\alpha_i^{(\tau)}$. The observed color combines the two layers.</p>
  $$
  \hat C_i = \alpha_i^{(\tau)} C_i^{(\tau)} + (1-\alpha_i^{(\tau)}) C_i.
  $$
  <p>The loss uses the predicted uncertainty $\beta_i$ to weight the color residual against the observed pixel $\bar C_i$.</p>
  $$
  \mathcal L_t^{(i)} = \frac{\lVert \hat C_i-\bar C_i \rVert_2^2}{2\beta_i^2}
  +\tfrac12\log\beta_i^2 +\lambda_\alpha\alpha_i^{(\tau)}.
  $$
  <p>Penalizing transient opacity discourages FilterNet from assigning permanent structures to the transient layer.</p>
</details>
