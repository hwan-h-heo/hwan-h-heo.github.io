<figure data-overview class="case-result case-switch" aria-label="Compare 2D Gaussian Splatting reconstructions">
  <div data-view="VGGSfM">
    <video controls muted loop playsinline preload="none" width="800" height="450" poster="/blogs/posts/240721_sfm/assets/pen_sparse_vggsfm_2dgs-poster.jpg" aria-label="2DGS with VGGSfM camera poses">
      <source src="/blogs/posts/240721_sfm/assets/pen_sparse_vggsfm_2dgs.mp4" type="video/mp4">
    </video>
  </div>
  <div data-view="MASt3R">
    <video controls muted loop playsinline preload="none" width="800" height="450" poster="/blogs/posts/240721_sfm/assets/pen_sparse_mast3r_2dgs-poster.jpg" aria-label="2DGS with MASt3R camera poses">
      <source src="/blogs/posts/240721_sfm/assets/pen_sparse_mast3r_2dgs.mp4" type="video/mp4">
    </video>
  </div>
  <figcaption>The clips show the same scene along different camera paths.</figcaption>
</figure>

<h2 id="vggsfm-vs-mast3r">Comparing the Initial Reconstructions</h2>

<p>The difference in density is easy to see around the edges of the book. MASt3R fills in much of its cover and the surface underneath the snowman. VGGSfM leaves just a scattering of points in those areas.</p>

<figure class="case-result case-switch cloud-comparison" aria-label="Compare the initial point clouds">
  <div data-view="MASt3R">
    <img src="assets/remote-1d89c78ffe52.png" width="3360" height="2028" alt="MASt3R reconstructs the snowman and much of the surrounding room" loading="lazy">
  </div>
  <div data-view="VGGSfM">
    <img src="/blogs/posts/240721_sfm/assets/pen_sparse_vggsfm.PNG" width="3360" height="2028" alt="VGGSfM recovers sparse points around the snowman and book" loading="lazy">
  </div>
  <figcaption>Point clouds from the same sparse set of input images.</figcaption>
</figure>

<p>For these experiments, I wrote a converter that exports <a href="https://arxiv.org/abs/2406.09756">MASt3R</a> results in COLMAP format and a Viser viewer to inspect them alongside <a href="https://vggsfm.github.io/">VGGSfM</a> results. Both methods could then use the same training code. The tests covered sets of <strong>5, 10 and 27 views</strong>, including sparse captures where my COLMAP setup failed to initialize.</p>

<h2 id="results">How Camera Alignment Affects Rendering</h2>

<p>A small error in camera orientation can shift a letter on the book cover by several pixels. When the renderer tries to match that letter across views, the edges blur.</p>

<p>On captures with a COLMAP reference, the angular distance between the estimated and reference camera rotations was <strong>below 0.01</strong> for VGGSfM and <strong>above 0.1</strong> for MASt3R. VGGSfM uses bundle adjustment to refine camera poses and scene points together.</p>

<h2 id="pose-refinement">Keeping the Points and Refining the Poses</h2>

<p>In a follow-up experiment, I kept MASt3R’s dense initialization and let Splatfacto refine the cameras as it trained. The reconstruction sharpened as the camera estimates improved. For these scenes, testing a few novel views proved more informative than judging the point cloud alone.</p>

<video class="project-media" controls muted loop playsinline preload="none" width="1920" height="1080" poster="assets/refinement.webp" aria-label="Splatfacto reconstruction with further MASt3R camera-pose optimization">
  <source src="/blogs/posts/240721_sfm/assets/further_pose_opt.mp4" type="video/mp4">
</video>

<p>The <a href="https://github.com/hwanhuh/Radiance-Fields-from-VGGSfM-Mast3r">GitHub repository</a> includes the converter and the Viser viewer.</p>
