<figure data-overview class="case-result">
  <video controls muted loop playsinline preload="none" width="1120" height="630" poster="assets/rendering-suite.webp" aria-label="Switching between color, depth and surface diagnostics in a garden reconstruction">
    <source src="assets/diagnostics.mp4" type="video/mp4">
  </video>
  <figcaption>Six render modes at a fixed viewpoint in the garden. <a href="assets/rendering-suite.mp4">Full-resolution recording</a></figcaption>
</figure>

<h2 id="key-features">Live Diagnostics</h2>

<p>The viewer connects directly to the training loop. While the optimizer updates the splats, you can move around the scene or preview a camera path.</p>

<video class="project-media" controls muted loop playsinline preload="none" width="1920" height="1080" poster="assets/training-workflow.webp" aria-label="Training the garden scene in Viser">
  <source src="assets/training-workflow.mp4" type="video/mp4">
</video>

<p>Depth shows where the surface sits. Normals and curvature reveal how it bends. Edge and distortion views help isolate areas that warrant a closer look at individual splats.</p>

<h2 id="editing">Editing and Mesh Export</h2>

<p>For an object like this excavator, the first step is to crop away the surrounding scene. The disk view makes it easier to inspect individual splats along the bucket. Position, rotation and scale controls let you align the object before saving the edited splats or exporting a mesh.</p>

<figure class="case-result case-switch" aria-label="Excavator editing tools">
  <div data-view="Crop">
    <video controls muted loop playsinline preload="none" width="1920" height="1080" poster="assets/general-controls.webp" aria-label="Crop region, disk visualization and camera path preview">
      <source src="assets/general-controls.mp4" type="video/mp4">
    </video>
  </div>
  <div data-view="Transform">
    <video controls muted loop playsinline preload="none" width="1920" height="1080" poster="assets/rigid-transform.webp" aria-label="Changing the scene position, rotation and scale">
      <source src="assets/rigid-transform.mp4" type="video/mp4">
    </video>
  </div>
  <div data-view="Edit and export">
    <video controls muted loop playsinline preload="none" width="1920" height="1080" poster="assets/editing-and-export.webp" aria-label="Editing the splats and exporting a mesh">
      <source src="assets/editing-and-export.mp4" type="video/mp4">
    </video>
  </div>
</figure>

<h2 id="open-source">Open Source</h2>

<p>The <a href="https://github.com/hwanhuh/2D-GS-Viser-Viewer">2D GS Viewer repository</a> includes the Viser interface and rendering code, with more than a hundred commits covering training, diagnostics and editing.</p>
