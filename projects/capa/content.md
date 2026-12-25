## The Janus Problem

All six renders show the meshes **from behind**. When the same reference guides every view, the tiger can end up with a face between its hind legs. The boy has a similar problem, with a second face where his hair should be.

<figure class="case-ablation">
  <div>
    <span>Without decoupling</span>
    <img src="assets/tiger-base.webp" alt="A second tiger face appears between the hind legs" width="540" height="540" loading="lazy">
    <img src="assets/boy-base.webp" alt="Facial features appear on the back of the head" width="540" height="540" loading="lazy">
    <img src="assets/orc-base.webp" alt="A face and chest appear on the back of the orc" width="540" height="540" loading="lazy">
  </div>
  <div>
    <span>Spatially Decoupled Attention</span>
    <img src="assets/tiger-capa.webp" alt="CaPa paints the tiger’s rear armor" width="540" height="540" loading="lazy">
    <img src="assets/boy-capa.webp" alt="CaPa paints hair on the back of the head" width="540" height="540" loading="lazy">
    <img src="assets/orc-capa.webp" alt="CaPa paints the orc’s back and shoulders" width="540" height="540" loading="lazy">
  </div>
  <figcaption>Rear views from the <a href="https://arxiv.org/pdf/2501.09433#page=14">CaPa ablation study, Fig. 12</a>.</figcaption>
</figure>

I designed **Spatially Decoupled Attention** so each reference view could guide its own region of the image. Inside the U-Net, we replicate the feature channels and assign each group to one view. This keeps the views distinct while letting a pretrained 2D model paint them together **without additional training**.

## Carve, Then Paint

Starting from the input image, CaPa generates multiple views of the subject. A 3D latent diffusion model uses those views to predict an occupancy field, from which we extract the mesh. We trained the ShapeVAE and diffusion model on **150,000 curated Objaverse assets** over about eight days on 32 NVIDIA A100 GPUs.

<a href="assets/remote-adac548a479a.png"><picture><source srcset="assets/pipeline.webp" type="image/webp"><img class="case-pipeline" src="assets/remote-adac548a479a.png" width="1720" height="754" loading="lazy" alt="CaPa generates a mesh from multiple views, paints four sides and fills the remaining gaps. Open the full-resolution diagram."></picture></a>

Once the geometry is fixed, we render the mesh from four orthogonal directions, paint the views together and project their colors back onto the surface.

## Painting Hidden Surfaces

The four views leave gaps under overhangs and inside folds. To find a camera angle for each gap, I grouped the unpainted faces by position and surface normal. We then packed the projections from those angles into one UV map.

The diffusion model fills the map in a single pass that takes **about five seconds**. In the [inpainting evaluation](https://arxiv.org/pdf/2501.09433#page=8), CaPa scored 55.23 FID and 13.46 KID, down from 128.71 and 37.38 for UV-ControlNet.

<figure class="case-gallery">
  <video muted loop playsinline controls preload="none" poster="assets/gallery.webp" width="1920" height="950" aria-label="Turntables of 21 textured meshes generated with CaPa">
    <source src="assets/gallery.mp4" type="video/mp4">
  </video>
</figure>

The combination of speed and texture quality in CaPa helped us make the case for developing [VARCO 3D](/projects/varco3d/) in-house.
