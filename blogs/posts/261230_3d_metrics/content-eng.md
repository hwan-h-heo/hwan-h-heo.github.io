<link rel="stylesheet" href="/blogs/posts/261230_3d_metrics/assets/metrics.css">
<script defer src="/blogs/posts/261230_3d_metrics/assets/metrics.js"></script>

The evaluation metric I’ve used most often while [training 3D generative models](/blogs/posts/building-large-3d-generative-model-2-vae-and-dit-deep-dive/) is probably my own eyes.

I keep a folder of illustrations around for testing. Every time I get a new checkpoint, I run it on the same images and spend a while spinning the results around in a mesh viewer. At this point I can usually tell you where a model is going to screw up just by looking at the input.

Take the orc below. The first thing I do is zoom in on his face. The deep furrows between his eyebrows are easy to spot. I’m more interested in how many of those tiny wrinkles just under his eyes survived.

<figure class="post-media gm-figure gm-sampling" data-initial-mesh="orc">
  <div class="gm-bar" hidden>
    <select aria-label="Choose a generated mesh"></select>
    <span data-draw></span>
    <button type="button">Resample ↻</button>
  </div>
  <div class="gm-panel">
    <div class="gm-stage" data-image-lightbox="off">
      <img src="/blogs/posts/261230_3d_metrics/assets/sampling.webp" width="1024" height="1024" alt="An orc mesh and 10,000 points sampled from its surface" data-reading-surface="original" decoding="async" fetchpriority="high">
      <canvas width="1024" height="1024" hidden aria-hidden="true"></canvas>
      <div class="gm-legend"><span data-faces>66,255,094 faces</span><span>10,000 points</span></div>
      <span class="gm-divider" hidden></span>
      <input type="range" min="0" max="100" value="50" hidden aria-label="Visible percentage of mesh">
    </div>
    <output class="gm-scores" aria-live="polite" aria-atomic="true">
      <span>Uni3D <b data-uni>0.3740</b></span>
      <span>ULIP-2 <b data-ulip>0.4374</b></span>
    </output>
  </div>
  <span role="status" data-error></span>
  <figcaption>Drag the divider to compare the mesh with 10,000 sampled points. Resample cycles through 12 draws from the same mesh. Both scores compare the displayed point cloud with the input image.</figcaption>
</figure>

I was quite happy doing this. If something I’d spent weeks trying to fix finally worked, great. If something that used to work broke, I’d go back and dig through the code.

Then I had to **report** the results.

> So how much better is the new model?

There are only so many times you can point at a slide and say, “Look just under his eyes. He looked a lot younger last time.” And even if nobody at work ever asked, I’d still have a table to fill out the moment I sat down to write a tech report or submit a paper to a conference or journal.

So I went through a bunch of recent 3D generation papers to see what everyone else was using.

Oh. These are almost all shit.

## 1. What did the model get right?

Evaluation is tricky in pretty much every generative modeling problem. There’s one thing about 3D that makes it particularly awkward, though.

I can check the illustration to see whether the orc got both tusks and how pointed his ears should be. How deep should those wrinkles under his eyes be, though? And if I turn him around, how should the braids hanging in front of his ears continue around the back of his head?

If I’d rendered the image from an existing 3D asset, I could at least compute a Chamfer distance or an F-score against the original mesh. With some of the illustrations in my test folder, there’s a good chance even the artist never gave the back a second thought.

> How do you evaluate an image-to-3D result quantitatively when you have no ground-truth mesh?

Looking through papers like [Direct3D-S2](https://arxiv.org/html/2505.17412v1) and [TRELLIS.2](https://arxiv.org/html/2512.14692v1), you’ll come across 3D encoders such as [Uni3D](https://arxiv.org/abs/2310.06773), [ULIP-2](https://arxiv.org/abs/2305.08275) and [OpenShape](https://github.com/Colin97/OpenShape). Sample a point cloud from the generated surface, embed it, and compute its cosine similarity to the input image embedding.

You can also render the mesh back into 2D and compare [CLIP](https://github.com/openai/CLIP) or [DINOv2](https://arxiv.org/abs/2304.07193) features, or measure a perceptual distance like [LPIPS](https://arxiv.org/abs/1801.03924). That sounds fairly direct, at least for the part of the object you can see in the image.

I started with the point clouds.

## 2. Ten thousand!

The [Uni3D inference script](https://github.com/baaivision/Uni3D/blob/main/scripts/inference.sh) and the [ULIP-2 PointBERT 10K config](https://github.com/salesforce/ULIP/blob/main/models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml) both take 10,000 points.

**Ten thousand!**

**Ten thousand!!**

The models I’ve been training lately generate meshes on 1536³ and 2048³ grids, sometimes higher. Before decimation, the triangle counts are in the tens of millions. That orc alone has 66,255,094 triangles.

The right half of the first figure shows what you get when you use farthest point sampling to spread ten thousand points over that surface. Drag the divider all the way to the left. You’re seeing the points from the back of his head in there, too.

Forget the wrinkles. If I hadn’t seen the left half first, I’m not sure I could even find his eyes.

Hit Resample once on the orc. Uni3D jumps from 0.3740 to 0.3917. How much better did the model get at generating wrinkles just now?

All I did was resample the points.

What happens if I actually change the mesh?

I wanted to soften the fine detail while keeping the silhouettes intact. I took nine generated meshes and used quadric error metrics (QEM) to bring each one down to about 100,000 triangles. The grooves around the base of this vise make the difference particularly easy to see.

<figure class="post-media gm-figure gm-vise">
  <div class="gm-grid gm-four">
    <div><span>Input image</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="Vise base and jaws · Input image" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>Original</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="Vise base and jaws · Original" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>QEM · 100K</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="Vise base and jaws · QEM · 100K" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>SDF · 256³</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-sdf.webp" width="1024" height="1024" alt="Vise base and jaws · SDF · 256³" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-sdf.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
  </div>
  <figcaption>The crops show the same strip around the base. Look at the spacing of the grooves and the edges at either end.</figcaption>
</figure>

The vise went from 48,289,294 triangles to 98,800 and still looks pretty good. Averaged over eight views of each of the nine meshes, the silhouette IoU with the original was 99.42%.

**Is the original necessarily the better mesh?** In places I actually prefer the 100K version. QEM cleaned up some of the little bumps. Zoom in on the base, though, and the edges of the grooves have softened quite a bit. I wanted to know how much of that difference would show up in the scores.

I also resampled each original as a [signed distance field](/blogs/posts/sdf-and-eikonal-equation/) on a 256³ grid and ran Marching Cubes. Mean silhouette IoU came out to 94.31%. On this dragon you can skip the zoom.

<figure class="post-media gm-figure gm-wings">
  <div class="gm-grid gm-pair">
    <div><span>Original</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-original.webp" width="1024" height="1024" alt="Dragon with intact wing membranes" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>SDF · 256³</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-sdf.webp" width="1024" height="1024" alt="Dragon after resampling, with much of the membrane missing" data-reading-surface="original" decoding="async" loading="lazy"></div>
  </div>
  <figcaption>The same dragon after resampling on a 256³ grid.</figcaption>
</figure>

One draw clearly wasn’t going to cut it. I sampled 10,000 points 60 times per mesh, keeping the color of every point the same. Here’s the mean cosine similarity to the corresponding input image, averaged over the draws and then over the nine examples.

| Metric ↑ | Original | QEM 100K | SDF 256³ |
| --- | ---: | ---: | ---: |
| Uni3D | 0.38060 | 0.38414 | **0.38872** |
| ULIP-2 | 0.43737 | **0.43795** | 0.42485 |
| OpenShape | 0.22420 | **0.22560** | 0.22426 |

Huh. **All three went up after decimation.**

On individual examples, the 100K mesh scored higher on eight, seven and six of the nine assets, respectively. Uni3D went from 0.3934 to 0.3965 on the vise. The standard deviation from resampling the original was 0.0091. Throwing out over 48 million triangles moved the mean by 0.003.

Even the dragon with daylight coming through its wings went from 0.4530 to 0.4552 on Uni3D. At least ULIP-2 took a fairly convincing dive from 0.4495 to 0.4000.

At this point I wondered if I’d messed up the implementation. For each mesh, I averaged the scores for each of the nine images over 60 draws and picked the image with the highest mean. Even with the 100K meshes, all three got all nine right.

It knows exactly which vise this is. So do I. **How about the grooves?**

## 3. Why don’t you just sample more points?

Fine. Ten thousand, a hundred thousand, **a million**.

Both checkpoints expect 10,000 points. I left the models alone and changed only the input. Starting with the first three draws per mesh from the last experiment, I kept all the points at each step and filled in the rest with farthest point sampling. Each cell gives the mean over nine examples for the **original / 100K** meshes, where 100K refers to the triangle count.

| Points | Uni3D | ULIP-2 |
| ---: | ---: | ---: |
| 10,000 | 0.3810 / **0.3860** | **0.4392** / 0.4364 |
| 100,000 | 0.3795 / **0.3865** | 0.4387 / **0.4421** |
| 1,000,000 | 0.2326 / **0.2348** | 0.3542 / **0.3626** |

The scores barely budge at a hundred thousand points. At a million, both drop sharply. On the original orc alone, Uni3D goes from 0.3842 to 0.1838.

So does the original finally beat the 100K mesh at a million points? On **four out of nine** examples for each encoder.

Maybe the scores are just on a different scale now. So I asked Uni3D to match each original mesh to one of the nine input images again, this time one draw at a time. At 10,000 and 100,000 points it got all 27 draws right each time. At a million it got 24. Twice it mistook the orc for the stone troll. Once it looked at the dragon and picked the shoebill.

I gave it a hundred times as many points!

<figure class="post-media gm-figure gm-density">
  <div class="gm-grid">
    <div><span>10,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-10k-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="All 10,000 points on the orc">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-10k-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="9,997 distinct points in Uni3D neighborhoods">
      <small>9,997</small>
    </div>
    <div><span>100,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-100k-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="All 100,000 points on the orc">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-100k-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="32,671 distinct points in Uni3D neighborhoods">
      <small>32,671</small>
    </div>
    <div><span>1,000,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-1m-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="All 1,000,000 points on the orc">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-1m-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="32,768 distinct points in Uni3D neighborhoods">
      <small>32,768</small>
    </div>
  </div>
  <figcaption>The first draw of the orc from the opening figure. Top, all input points. Bottom, the distinct points grouped by Uni3D, projected from the same view. A point in several groups counts once.</figcaption>
</figure>

Compare the two images on the right. Uni3D picks 512 centers and groups the nearest 64 points around each one to form a token. That leaves room for at most 512 × 64 = 32,768 distinct points in those groups. ULIP-2 takes 32 neighbors per center, so its limit is half that.

On this orc, 32,671 distinct points made it into the groups at 100,000 inputs. At a million, 32,768. **I put in another 900,000 points and got 97 more out.**

What bothers me even more than those 97 points is what happens as you look across the bottom row. Look at all that empty space opening up between the clusters. I measured the distance from each center to its 64th neighbor on this orc. At a million points, the average was about a sixth of what it was at ten thousand.

I’d sampled a hundred times as many points so the encoder could get a better look at the wrinkles under the orc’s eyes. In the process I’d managed to shrink the receptive field of each input token down to a tiny patch. I think that’s a big part of why the scores got so much less reliable at a million points.

## 4. How about just the part we can see?

I used [MoGe-2](https://github.com/microsoft/MoGe) to estimate normals from the input image, rendered normals from the mesh as close to the input view as I could, and compared the two with CLIP and LPIPS.

The CLIP model I used, ViT-B/32, takes a **224 × 224** image. At 32 × 32 pixels per patch, that gives me seven patches across and seven down.

<figure class="post-media gm-figure gm-resize">
  <div class="gm-bar"><label><input name="gm-grid" type="checkbox" checked>Show patch boundaries</label></div>
  <div class="gm-grid gm-pair">
    <div><span>1,024 × 1,024</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-1024.webp" width="1024" height="1024" alt="Original normal render of the vise" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>224 × 224</span><div class="gm-clip"><img src="/blogs/posts/261230_3d_metrics/assets/vise-224.webp" width="224" height="224" alt="224 px normal render used by CLIP" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
  </div>
  <figcaption>Right, the actual input to CLIP ViT-B/32 enlarged for display. Each grid cell spans 32 × 32 input pixels.</figcaption>
</figure>

I’d gone to all the trouble of getting the details back at 2048³ and here I was squinting at them at 224. Sure, the features can encode information within each patch, too. Still, looking at that image, I had to wonder what on earth I was doing. CLIP scored the 100K version higher on five out of nine examples under both flat and smooth shading.

LPIPS got the full 1024 × 1024 images. This time the original had the smaller distance on **seven out of nine**. Now we’re getting somewhere.

<figure class="post-media gm-figure gm-orc">
  <div class="gm-bar"><span>LPIPS ↓</span><label hidden><input type="checkbox">Smooth shading</label></div>
  <div class="gm-grid gm-four">
    <div><span>Input RGB</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-input.webp" width="512" height="512" alt="Input illustration of the orc with fine wrinkles under his eyes and between his eyebrows" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>MoGe-2</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-moge.webp" width="1024" height="1024" alt="Estimated normals from the orc image" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div data-mesh="0" data-scores="0.4393 0.4370"><span>Original</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-0-0.webp" width="1024" height="1024" alt="Original orc normals" data-reading-surface="original" decoding="async" loading="lazy"><output data-best>0.4393</output></div>
    <div data-mesh="3" data-scores="0.4425 0.3956"><span>QEM · 100K</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-3-0.webp" width="1024" height="1024" alt="Decimated orc normals" data-reading-surface="original" decoding="async" loading="lazy"><output>0.4425</output></div>
  </div>
  <figcaption>Toggle the shading on both meshes. LPIPS compares each render to the same normal map estimated by MoGe-2.</figcaption>
</figure>

Back to those wrinkles under the orc’s eyes. Watch them and the furrows between his eyebrows as you turn on Smooth shading. His face relaxes and LPIPS on the 100K mesh drops from 0.4425 to 0.3956. The original goes from 0.4393 to 0.4370.

I counted again. Still **seven to two**.

The 100K meshes have the seven.

Of course, I have no idea how good the estimated normals are to begin with. Smoothing out all those wrinkles might well bring the mesh closer to the estimate. Why bother estimating normals in the first place, then?

## 5. DINOv2 actually looks promising

I fed DINOv2 ViT-L/14 the input RGB image and a plain gray render of the mesh. [UMI3D, Appendix A.4](https://arxiv.org/html/2607.24298v1) also measures DINOv2 similarity between an input and a matched view. Since I wanted to know how closely the base of the vise matched, I skipped the single CLS token for the whole image. Instead, I compared patch tokens at corresponding locations by cosine similarity, averaging only over patches at least half covered by the object in the input image.

At 518 × 518, that gives me a 37 × 37 grid. I picked out a 9 × 4 rectangle over the grooves on the front of the base. With smooth shading and the light on the left, the original scores 0.6275 and the 100K version scores 0.5755.

<figure class="post-media gm-figure gm-patch">
  <div class="gm-region" data-image-lightbox="off">
    <div class="gm-board" role="group" aria-label="Vise comparison area. Use arrow keys to move.">
      <img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="Selected 9 × 4 patches on the vise illustration" data-reading-surface="original" decoding="async" loading="lazy">
      <span></span>
    </div>
    <div class="gm-zoom">
      <div>Original <output>0.6275</output></div>
      <div class="gm-crop"><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="Selected area of the original" data-reading-surface="original" decoding="async" loading="lazy"></div>
      <div>QEM · 100K <output>0.5755</output></div>
      <div class="gm-crop"><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="Selected area of the 100K mesh" data-reading-surface="original" decoding="async" loading="lazy"></div>
    </div>
  </div>
  <div class="gm-readout" hidden>
    <span aria-live="polite">Original higher <output>22 / 36</output></span>
    <button type="button">Reset to base</button>
  </div>
  <figcaption>Click the input or use the arrow keys to move the white box. Only foreground patches in the 9 × 4 box count.</figcaption>
</figure>

The original only wins 22 of those 36 patches, though. Move one patch over on the very same groove and the 100K mesh can win. Each token has been through every layer of self-attention by now. I’d hesitate to read a patch score as a verdict on the particular groove underneath it.

Still, I was getting my hopes up. Average over the whole foreground and the original wins on all nine assets. Move the light from left to right to head-on, try both flat and smooth shading, and the original goes **54 for 54**.

The comparison I care about during training is usually a lot closer than that. I have two pretty good meshes and I’d like to know which one is a little better. So I went back to the originals and made two more versions of each, at roughly three million and one million triangles.

| Pair under matching render settings | First mesh scored higher |
| --- | ---: |
| Original vs. 100K | **54 / 54** |
| 3M vs. 1M | 47 / 54 |
| Original vs. 3M | 25 / 54 |

Take the vise with smooth shading. Light it from the left and the original gets 0.7254 to the 3M mesh’s 0.7240. Move the light to the camera and it’s 0.7194 to 0.7214. **I changed which model was better by moving a light.** I haven’t even brought a second model into the experiment yet.

Moving the light alone reversed the order of the original and the 3M mesh on five assets. Switching the shading under a fixed light did it on six. I also ran five iterations of Laplacian smoothing on the 3M geometry. On the dragon, the smoothed version won under all six settings.

## 6. Fine. Turn the lights off.

I kept the RGB input and compared it to an unlit normal render. I also bumped the DINOv2 input up to 1036 × 1036, giving me 74 patches per side.

| First mesh scored higher | Face normals | Vertex normals |
| --- | ---: | ---: |
| Original vs. 100K | **9 / 9** | **9 / 9** |
| 3M vs. 1M | **9 / 9** | **9 / 9** |
| Original vs. 3M | 3 / 9 | **6 / 9** |

I’ll happily take that consistency on 3M vs. 1M. Between the original and the 3M mesh, I sometimes have a hard time picking a winner myself.

For one last experiment, I tried to get the original to beat the 3M mesh **without touching the geometry**.

<figure class="post-media gm-figure gm-dragon">
  <div class="gm-grid gm-four">
    <div><span>Input image</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-input.webp" width="1024" height="1024" alt="Dragon head and wings · Input image" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-input.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>Cosine ↑</small></div>
    <div><span>Original</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-0-1.webp" width="1024" height="1024" alt="Dragon head and wings · Original" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-0-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.69228</small></div>
    <div><span>QEM · 3M</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-1-1.webp" width="1024" height="1024" alt="Dragon head and wings · QEM · 3M" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-1-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.70176</small></div>
    <div><span>Original + blur</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-6-1.webp" width="1024" height="1024" alt="Dragon head and wings · Original + blur" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-6-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.70276</small></div>
  </div>
  <figcaption>Far right, the original normal render after a Gaussian blur.</figcaption>
</figure>

The original dragon gets 0.69228. The 3M version gets 0.70176. I applied a tiny Gaussian blur, σ = 1 pixel, to the original 1024 × 1024 normal map and normalized the vectors back to unit length.

**0.70276.**

It beats the 3M mesh now. Blurring the original vertex normal render this way improved the score on eight of the nine examples.

Back to that report. What if those had been the scores for the model I trained yesterday and the one I trained today? I’d probably have put the larger number in bold and moved on.

## So what goes in the report?

After all that fiddling, the closest I got to something useful on these examples was to fix the camera and average DINOv2 patch similarities over the foreground, comparing the input RGB image with an unlit normal render.

Would I trust that score to tell me which of two models reliably generates better fine detail? Not at all.

I still put the bigger number in **bold**. I do have a report to write.

I used to do it without a second thought. Now I agonize over it for a while and bold the same number.

So here I am, spinning the orc around again for the report.

**ALL 3D Gen Metrics are SHIT.**
