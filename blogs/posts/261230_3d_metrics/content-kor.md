<link rel="stylesheet" href="/blogs/posts/261230_3d_metrics/assets/metrics.css">
<script defer src="/blogs/posts/261230_3d_metrics/assets/metrics.js"></script>

[3D 생성 모델을 학습](/blogs/posts/building-large-3d-generative-model-2-vae-and-dit-deep-dive-kor/)하면서 가장 많이 쓴 evaluation metric은 아무래도 내 눈인 것 같다.

테스트용으로 모아 놓은 illustration들이 있다. 새로 학습한 모델이 나올 때마다 이 이미지들로 3D를 쭉 생성해 놓고 하나씩 돌려 본다. 하도 같은 것만 보다 보니 이제는 어떤 이미지를 넣으면 어디가 어떻게 망가질지까지 대충 외우고 있다.

가령 아래 Orc를 띄워 놓으면 일단 얼굴부터 확대한다. 미간에 깊게 파인 주름도 주름인데, 개인적으로는 눈 바로 밑에 자글자글한 잔주름이 얼마나 살아 있는지가 더 궁금하다.

<figure class="post-media gm-figure gm-sampling" data-initial-mesh="orc">
  <div class="gm-bar" hidden>
    <select aria-label="생성 예시 선택"></select>
    <span data-draw></span>
    <button type="button">다시 뽑기 ↻</button>
  </div>
  <div class="gm-panel">
    <div class="gm-stage" data-image-lightbox="off">
      <img src="/blogs/posts/261230_3d_metrics/assets/sampling.webp" width="1024" height="1024" alt="Orc의 원본 메시와 같은 표면에서 뽑은 점 1만 개" data-reading-surface="original" decoding="async" fetchpriority="high">
      <canvas width="1024" height="1024" hidden aria-hidden="true"></canvas>
      <div class="gm-legend"><span data-faces>66,255,094면</span><span>점 10,000개</span></div>
      <span class="gm-divider" hidden></span>
      <input type="range" min="0" max="100" value="50" hidden aria-label="원본 메시가 보이는 비율">
    </div>
    <output class="gm-scores" aria-live="polite" aria-atomic="true">
      <span>Uni3D <b data-uni>0.3740</b></span>
      <span>ULIP-2 <b data-ulip>0.4374</b></span>
    </output>
  </div>
  <span role="status" data-error></span>
  <figcaption>경계선을 움직여 mesh와 점 1만 개를 비교해 보자. ‘다시 뽑기’를 누르면 같은 mesh에서 뽑아 둔 표본 12개를 차례로 볼 수 있다. 두 점수 모두 화면에 보이는 점과 입력 이미지를 비교한 값이다.</figcaption>
</figure>

이렇게 평가하는 데 개인적으로는 별 불만이 없었다. 이전 모델에서 죽어라 안 되던 게 이번엔 잘 되면 기분 좋고, 잘 되던 게 안 되면 다시 가서 코드를 뜯어보면 된다.

문제는 **보고**다.

> 그래서 지난번에 비해 모델 성능이 얼마나 좋아졌나요?

“저기 눈 밑에 보시면요. 얘가 지난번엔 훨씬 젊어 보였거든요” 하는 얘기에도 한계가 있다. 굳이 위에 보고할 일이 없더라도 연구한 내용을 정리해서 tech report를 쓰거나, conference나 journal에 논문을 내려면 결국 정량 평가 결과로 표 하나는 채워야 한다.

그래서 요즘 3D generation 논문들은 대체 뭘로 성능을 재고 있나 좀 찾아봤다.

아… 이거 거의 다 shit인데?

## 1. 뭘 잘 생성했다는 걸까?

원래 어느 generation 분야나 정량 평가가 어렵긴 하겠지만, 3D는 유독 난감한 구석이 있다.

위의 Orc를 예로 들면, 송곳니가 두 개 다 나왔는지, 귀가 얼마나 뾰족한지는 입력 이미지와 비교해 보면 된다. 근데 눈 밑의 저 주름은 얼마나 깊게 파여 있어야 할까? 양쪽 귀 앞으로 땋아 내린 머리카락은 뒤통수에서부터 어떻게 이어져 있어야 그럴듯해 보일까?

기존 3D asset을 rendering해서 만든 이미지라면 원본과의 Chamfer Distance나 F-score라도 재 볼 수 있다. 정작 내가 테스트에 쓰는 illustration은 그걸 그린 사람도 뒷면을 생각해 본 적이 없을 수 있다.

> GT mesh가 없는 이미지 한 장을 보고 생성한 3D를 어떻게 정량 평가할 수 있을까?

[Direct3D-S2](https://arxiv.org/html/2505.17412v1)나 [TRELLIS.2](https://arxiv.org/html/2512.14692v1) 같은 논문들을 보면 [Uni3D](https://arxiv.org/abs/2310.06773), [ULIP-2](https://arxiv.org/abs/2305.08275), [OpenShape](https://github.com/Colin97/OpenShape) 등의 3D encoder가 등장한다. 생성한 mesh 표면에서 point cloud를 뽑아 embedding한 뒤 입력 이미지의 embedding과 cosine similarity를 재는 식이다.

또 한 가지 방법은 3D를 다시 2D로 rendering해서 [CLIP](https://github.com/openai/CLIP)이나 [DINOv2](https://arxiv.org/abs/2304.07193) feature를 비교하거나, [LPIPS](https://arxiv.org/abs/1801.03924) 같은 perceptual distance를 재는 거다. 적어도 입력 이미지에 보이는 부분에 한해서는 꽤 직접적인 비교를 할 수 있을 것 같다.

일단 첫 번째 방법부터 써봤다.

## 2. 만 개!

[Uni3D의 inference script](https://github.com/baaivision/Uni3D/blob/main/scripts/inference.sh)와 [ULIP-2 PointBERT 10K 설정](https://github.com/salesforce/ULIP/blob/main/models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml)을 보면 입력으로 받는 점의 개수가 10,000개다.

**만 개!**

**만 개!!**

요즘 학습하는 모델은 1536³, 2048³ 이상의 grid에서 mesh를 뽑는다. Decimation을 거치기 전에는 triangle 수가 적어도 천만 단위다. 위의 Orc만 해도 66,255,094개다.

이 표면에서 farthest point sampling으로 점 만 개를 뽑아 놓은 게 맨 위 그림의 오른쪽이다. 경계선을 왼쪽 끝까지 한 번 밀어 보자. 뒤통수에서 뽑힌 점까지 한꺼번에 보인다.

눈 밑 주름은커녕, 이거 왼쪽을 먼저 안 봤으면 눈이 어딘지나 알겠나 싶다. ㅋㅋㅋ

Orc에서 ‘다시 뽑기’를 한 번 누르면 Uni3D 점수가 0.3740에서 0.3917로 오른다. 방금 저 Orc의 주름이 얼마나 더 잘 생성됐을까?

점만 다시 뽑았다.

그럼 mesh를 바꿔 보면 어떨까?

실루엣은 최대한 그대로 두고 작은 디테일을 좀 뭉개 보고 싶었다. 그래서 생성한 mesh 아홉 개를 QEM(Quadric Error Metrics)으로 각각 10만 triangle 정도까지 줄였다. 차이가 어디서 나는지는 아래 Vise의 받침대를 보면 알기 쉽다.

<figure class="post-media gm-figure gm-vise">
  <div class="gm-grid gm-four">
    <div><span>입력 이미지</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="Vise의 받침대와 집게 · 입력 이미지" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>원본</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="Vise의 받침대와 집게 · 원본" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>QEM · 100K</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="Vise의 받침대와 집게 · QEM · 100K" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
    <div><span>SDF · 256³</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-sdf.webp" width="1024" height="1024" alt="Vise의 받침대와 집게 · SDF · 256³" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-base" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/vise-sdf.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
  </div>
  <figcaption>아래는 받침대의 같은 부분을 확대한 그림이다. 세로 홈 사이의 간격과 위아래 모서리를 보면 차이가 잘 보인다.</figcaption>
</figure>

Vise는 48,289,294개에서 98,800개까지 줄였는데도 꽤 멀쩡하다. 아홉 개를 각각 여덟 방향에서 원본과 비교해 봤더니 silhouette IoU가 평균 99.42%였다.

그런데 **원본이 무조건 더 좋은 mesh인가?** 나도 자잘한 요철이 정리된 100K 쪽이 더 마음에 드는 부분이 있다. 그래도 받침대를 확대해 보면 홈의 모서리가 꽤 무뎌졌다. 이 정도 차이가 점수에 얼마나 반영될지 궁금했다.

같은 원본을 256³ grid에 [SDF로 다시 샘플링](/blogs/posts/sdf-and-eikonal-equation-kor/)한 뒤 Marching Cubes로도 뽑아 봤다. 이쪽은 평균 IoU가 94.31%다. 아래 Dragon쯤 되면 굳이 확대할 필요도 없다.

<figure class="post-media gm-figure gm-wings">
  <div class="gm-grid gm-pair">
    <div><span>원본</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-original.webp" width="1024" height="1024" alt="얇은 날개 막이 남아 있는 Dragon" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>SDF · 256³</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-sdf.webp" width="1024" height="1024" alt="날개 막 상당 부분이 사라진 Dragon" data-reading-surface="original" decoding="async" loading="lazy"></div>
  </div>
  <figcaption>같은 Dragon을 256³ grid에 다시 구웠다.</figcaption>
</figure>

표본 하나로는 도저히 안 되겠다 싶어서 각 mesh에서 점 만 개를 60번씩 뽑았다. 점의 색은 전부 같게 뒀다. 아래는 각 표본과 입력 이미지의 cosine similarity를 구하고 아홉 개 예시에 대해 평균 낸 결과다.

| Metric ↑ | 원본 | QEM 100K | SDF 256³ |
| --- | ---: | ---: | ---: |
| Uni3D | 0.38060 | 0.38414 | **0.38872** |
| ULIP-2 | 0.43737 | **0.43795** | 0.42485 |
| OpenShape | 0.22420 | **0.22560** | 0.22426 |

어라. **셋 다 QEM을 돌린 쪽이 높다.**

예시별로 봐도 아홉 개 중 각각 여덟 개, 일곱 개, 여섯 개에서 QEM 쪽 평균이 높았다. Vise의 Uni3D 점수는 0.3934에서 0.3965로 올랐다. 원본에서 점만 다시 뽑을 때의 표준편차가 0.0091인데, 4,800만 개 넘는 triangle을 날리고 나서 생긴 평균 차이가 0.003이다.

심지어 날개에 저렇게 구멍이 숭숭 뚫린 Dragon도 Uni3D는 0.4530에서 0.4552로 올랐다. 그나마 ULIP-2는 0.4495에서 0.4000으로 꽤 떨어졌다.

혹시 내가 뭘 잘못 구현했나 싶어 이번엔 각 mesh와 입력 이미지 아홉 장의 유사도를 각각 60번씩 평균 내고, 그중 가장 높은 걸 골라 봤다. 100K짜리로 해도 세 모델 다 아홉 장을 전부 맞혔다.

얘도 이게 저 Vise인 건 기가 막히게 잘 안다. 나도 안다. **근데 저 홈은?**

## 3. 그럼 점을 더 뽑으면 되잖아?

기왕 늘리는 거 열 배씩 늘려 봤다. 만 개, 십만 개, **백만 개**.

물론 둘 다 만 개를 넣으라고 만든 모델이다. 일단 모델은 그대로 두고 입력만 늘렸다. 위 실험의 첫 세 표본에서 시작해, 이미 뽑은 점은 놔두고 나머지를 farthest point sampling으로 채웠다. 아래는 아홉 개 예시의 평균이고, 각 칸은 **원본 / 100K** 순서다.

| 점 개수 | Uni3D | ULIP-2 |
| ---: | ---: | ---: |
| 10,000 | 0.3810 / **0.3860** | **0.4392** / 0.4364 |
| 100,000 | 0.3795 / **0.3865** | 0.4387 / **0.4421** |
| 1,000,000 | 0.2326 / **0.2348** | 0.3542 / **0.3626** |

십만 개까지는 별 차이가 없다가 백만 개에서 둘 다 점수가 뚝 떨어진다. Orc 하나만 보면 Uni3D가 0.3842에서 0.1838이 됐다.

그래서 백만 개쯤 되면 원본이 100K를 이기나? Uni3D도 ULIP-2도 아홉 개 중 **네 개**에서만 원본 점수가 더 높았다.

점수야 떨어질 수 있다 치고, 아까처럼 원본 mesh를 주고 입력 이미지 아홉 장 중에 제 짝을 찾아보라고 했다. 이번엔 표본별로 하나씩. Uni3D는 만 개, 십만 개에서 각각 27번 다 맞혔다. 백만 개에선 24번. Orc를 두 번이나 Stone Troll로 헷갈렸고, 한 번은 Dragon을 보고 Shoebill을 골랐다.

…점을 백 배나 줬는데?

<figure class="post-media gm-figure gm-density">
  <div class="gm-grid">
    <div><span>10,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-10k-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Orc 전체 표본 10,000개">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-10k-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Uni3D의 이웃 묶음에 포함된 점 9,997개">
      <small>9,997</small>
    </div>
    <div><span>100,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-100k-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Orc 전체 표본 100,000개">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-100k-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Uni3D의 이웃 묶음에 포함된 점 32,671개">
      <small>32,671</small>
    </div>
    <div><span>1,000,000</span>
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-1m-points.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Orc 전체 표본 1,000,000개">
      <img src="/blogs/posts/261230_3d_metrics/assets/orc-1m-groups.webp" width="672" height="672" loading="lazy" decoding="async" data-reading-surface="original" alt="Uni3D의 이웃 묶음에 포함된 점 32,768개">
      <small>32,768</small>
    </div>
  </div>
  <figcaption>첫 그림의 Orc에서 시작해 점을 늘려 봤다. 위는 입력한 점 전체, 아래는 Uni3D가 각 중심 주변에서 모은 점이다. 중복은 한 번만 셌다.</figcaption>
</figure>

오른쪽 위아래를 비교해 보자. Uni3D는 중심을 512개 고르고, 각 중심에서 가까운 점 64개씩을 묶어서 token을 만든다. 아무리 많이 넣어도 이 묶음에 들어가는 점은 최대 512 × 64 = 32,768개다. ULIP-2는 32개씩 묶으니 그 절반이고.

위의 Orc에서 점을 십만 개 넣었을 때 32,671개, 백만 개를 넣었을 때 32,768개가 묶음에 들어갔다. **90만 개를 더 줬더니 97개 늘었다.**

근데 저 97개보다 더 신경 쓰이는 게 있다. 아래 줄을 왼쪽부터 쭉 보자. 점을 더 뽑을수록 점 뭉치 하나하나가 작아지고 그 사이가 휑해진다. 실제로 위의 Orc에서 각 중심부터 64번째 이웃까지의 평균 거리를 재 보니, 백만 개일 때는 만 개일 때의 6분의 1 정도밖에 안 된다.

눈 밑 주름까지 좀 보라고 점을 백 배나 뽑아 줬더니 내 손으로 token 하나의 receptive field를 극단적으로 줄여 놓은 거다. ㅋㅋㅋ 백만 개에서 오히려 점수의 신뢰도가 훨씬 떨어진 건 이 영향이 크다고 본다.

## 4. 일단 화면에 보이는 것만이라도

이번엔 입력 이미지에서 [MoGe-2](https://github.com/microsoft/MoGe)로 normal을 추정하고, 생성된 mesh도 같은 시점에 최대한 맞춰서 normal map으로 뽑았다. 둘 사이의 CLIP similarity와 LPIPS를 재 봤다.

근데 내가 쓴 CLIP ViT-B/32의 입력 해상도가 **224 × 224**다. 32 × 32 pixel씩 잘라서 쓰니 가로세로 일곱 칸씩이다.

<figure class="post-media gm-figure gm-resize">
  <div class="gm-bar"><label><input name="gm-grid" type="checkbox" checked>Patch 경계 표시</label></div>
  <div class="gm-grid gm-pair">
    <div><span>1,024 × 1,024</span><img src="/blogs/posts/261230_3d_metrics/assets/vise-1024.webp" width="1024" height="1024" alt="Vise의 원본 normal render" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>224 × 224</span><div class="gm-clip"><img src="/blogs/posts/261230_3d_metrics/assets/vise-224.webp" width="224" height="224" alt="CLIP에 입력한 224픽셀 normal render" data-reading-surface="original" decoding="async" loading="lazy"></div></div>
  </div>
  <figcaption>오른쪽은 CLIP ViT-B/32에 들어가는 이미지를 다시 확대한 것이다. 격자 한 칸이 32 × 32 pixel이다.</figcaption>
</figure>

2048³까지 올려 가며 겨우 살려 놓은 디테일을 224로 줄여서 보고 있다. ㅋㅋㅋ 물론 한 patch 안에 있는 정보도 feature에 들어간다. 그래도 이 그림을 보고 있자니 내가 대체 뭘 하고 있나 싶었다. CLIP은 flat, smooth shading 양쪽 모두 아홉 개 중 다섯 개에서 100K 쪽 점수가 더 높았다.

LPIPS는 1024 × 1024 그대로 넣었다. 이번엔 아홉 개 중 **일곱 개**에서 원본의 거리가 더 작았다. 오, 이 정도면?

<figure class="post-media gm-figure gm-orc">
  <div class="gm-bar"><span>LPIPS ↓</span><label hidden><input type="checkbox">Smooth shading</label></div>
  <div class="gm-grid gm-four">
    <div><span>입력 RGB</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-input.webp" width="512" height="512" alt="눈 밑과 미간에 잔주름이 보이는 Orc 입력 이미지" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div><span>MoGe-2</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-moge.webp" width="1024" height="1024" alt="입력 Orc에서 추정한 normal" data-reading-surface="original" decoding="async" loading="lazy"></div>
    <div data-mesh="0" data-scores="0.4393 0.4370"><span>원본</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-0-0.webp" width="1024" height="1024" alt="원본 Orc의 normal" data-reading-surface="original" decoding="async" loading="lazy"><output data-best>0.4393</output></div>
    <div data-mesh="3" data-scores="0.4425 0.3956"><span>QEM · 100K</span><img src="/blogs/posts/261230_3d_metrics/assets/orc-3-0.webp" width="1024" height="1024" alt="단순화한 Orc의 normal" data-reading-surface="original" decoding="async" loading="lazy"><output>0.4425</output></div>
  </div>
  <figcaption>두 mesh의 shading을 같이 바꿔 보자. LPIPS의 비교 기준은 MoGe-2가 추정한 normal로 고정했다.</figcaption>
</figure>

맨 위에서 그렇게 열심히 들여다봤던 Orc의 눈 밑과 미간을 보자. Smooth shading을 켜면 주름이 한결 펴지면서 100K 쪽 LPIPS가 0.4425에서 0.3956으로 뚝 떨어진다. 원본은 0.4393에서 0.4370이 됐다.

아홉 개를 다시 세어 봤더니 이번에도 **7 대 2**다.

100K가 7이다.

당연히 입력 이미지에서 추정한 normal부터가 얼마나 정확한지 모른다. 저 주름을 다 펴 버린 mesh가 추정치에 더 가까울 수도 있다. 이럴 거면 애써 normal까지 추정할 이유가 있나 싶었다.

## 5. DINOv2는 좀 되는데?

입력 RGB와 회색으로 rendering한 mesh를 그대로 DINOv2 ViT-L/14에 넣었다. [UMI3D의 Appendix A.4](https://arxiv.org/html/2607.24298v1)에서도 시점을 맞춘 렌더와 입력 이미지의 DINOv2 similarity를 잰다. Vise 받침대가 얼마나 닮았는지 궁금하니 이미지 전체를 대표하는 CLS token 하나로 비교하기도 좀 그렇다. 같은 위치의 patch token끼리 cosine similarity를 구하고 입력 이미지에서 물체가 절반 이상을 차지하는 칸만 평균 냈다.

518 × 518로 넣으면 37 × 37칸이다. Vise 받침대 앞쪽의 홈이 있는 부분만 9 × 4칸으로 잡아 봤다. 왼쪽에서 조명을 비추고 smooth shading을 켰을 때 원본이 0.6275, 100K가 0.5755다.

<figure class="post-media gm-figure gm-patch">
  <div class="gm-region" data-image-lightbox="off">
    <div class="gm-board" role="group" aria-label="Vise의 비교 영역. 방향키로 이동">
      <img src="/blogs/posts/261230_3d_metrics/assets/vise-input.webp" width="1024" height="1024" alt="Vise 입력에 표시한 9 × 4 patch 영역" data-reading-surface="original" decoding="async" loading="lazy">
      <span></span>
    </div>
    <div class="gm-zoom">
      <div>원본 <output>0.6275</output></div>
      <div class="gm-crop"><img src="/blogs/posts/261230_3d_metrics/assets/vise-original.webp" width="1024" height="1024" alt="원본 선택 영역" data-reading-surface="original" decoding="async" loading="lazy"></div>
      <div>QEM · 100K <output>0.5755</output></div>
      <div class="gm-crop"><img src="/blogs/posts/261230_3d_metrics/assets/vise-qem.webp" width="1024" height="1024" alt="QEM 선택 영역" data-reading-surface="original" decoding="async" loading="lazy"></div>
    </div>
  </div>
  <div class="gm-readout" hidden>
    <span aria-live="polite">원본이 높은 칸 <output>22 / 36</output></span>
    <button type="button">받침대로 돌아가기</button>
  </div>
  <figcaption>입력 이미지를 누르거나 방향키로 흰 상자를 옮겨 보자. 9 × 4칸 중 전경에 해당하는 칸끼리만 비교한다.</figcaption>
</figure>

다만 저 36칸 중에서 실제로 원본 점수가 높은 건 22칸이다. 같은 홈을 가로지르는 바로 옆 칸에선 100K가 이기기도 한다. 마지막 layer까지 self-attention을 다 거친 token이니, 한 칸의 점수를 그 자리에 있는 홈 하나의 점수로 읽기는 어렵겠다.

그래도 이쯤 되니 꽤 기대가 됐다. 전경 전체로 넓혀 봐도 아홉 개 전부 원본이 이겼다. 조명을 왼쪽, 오른쪽, 정면으로 옮기고 flat, smooth shading을 번갈아 써 봐도 **54전 54승**이다.

근데 내가 모델을 학습하면서 비교하고 싶은 건 천만 단위의 mesh와 10만짜리 mesh가 아니다. 둘 다 상당히 잘 나온 것 중에서 어느 쪽이 좀 더 나은지가 궁금하다. 그래서 원본에서 각각 300만, 100만 triangle 정도로 줄인 것도 가져왔다.

| 같은 조건에서 비교한 두 mesh | 앞쪽의 점수가 높은 횟수 |
| --- | ---: |
| 원본 vs. 100K | **54 / 54** |
| 3M vs. 1M | 47 / 54 |
| 원본 vs. 3M | 25 / 54 |

Vise에서 smooth shading을 켜고 왼쪽에서 빛을 비추면 원본 0.7254, 3M 0.7240이다. 조명을 카메라 앞으로 옮기면 원본 0.7194, 3M 0.7214다. 이걸 두 모델의 성능 비교표라고 생각해 보자. **조명을 옮겼더니 더 좋은 모델이 바뀌었다.** 아직 두 번째 모델은 가져오지도 않았는데 말이다.

이렇게 조명만으로 원본과 3M의 순서가 바뀐 예시가 다섯 개였다. 같은 조명에서 shading만 바꿔도 여섯 개가 뒤집혔다. 또 3M mesh 자체에 Laplacian smoothing을 다섯 번 걸어 봤더니, Dragon은 여섯 조건 전부 smoothing한 쪽이 더 높았다.

## 6. 그럼 조명을 끄자

입력은 RGB로 두고, 이번엔 조명이 전혀 들어가지 않는 normal render와 비교했다. DINOv2 입력도 1036 × 1036으로 키웠다. 이제 가로세로 74칸이다.

| 앞쪽의 점수가 높은 예시 | Face normal | Vertex normal |
| --- | ---: | ---: |
| 원본 vs. 100K | **9 / 9** | **9 / 9** |
| 3M vs. 1M | **9 / 9** | **9 / 9** |
| 원본 vs. 3M | 3 / 9 | **6 / 9** |

3M과 1M을 이 정도로 일관되게 구분하는 게 어디냐 싶다. 원본과 3M은 나도 어느 쪽이 더 나은지 헷갈릴 때가 있다.

그래서 마지막으로 **mesh에는 손도 안 대고** 점수를 올려 보기로 했다.

<figure class="post-media gm-figure gm-dragon">
  <div class="gm-grid gm-four">
    <div><span>입력 이미지</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-input.webp" width="1024" height="1024" alt="Dragon의 날개와 머리 · 입력 이미지" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-input.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>Cosine ↑</small></div>
    <div><span>원본</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-0-1.webp" width="1024" height="1024" alt="Dragon의 날개와 머리 · 원본" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-0-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.69228</small></div>
    <div><span>QEM · 3M</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-1-1.webp" width="1024" height="1024" alt="Dragon의 날개와 머리 · QEM · 3M" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-1-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.70176</small></div>
    <div><span>원본 + blur</span><img src="/blogs/posts/261230_3d_metrics/assets/dragon-6-1.webp" width="1024" height="1024" alt="Dragon의 날개와 머리 · 원본 + blur" data-reading-surface="original" decoding="async" loading="lazy"><div class="gm-crop gm-head" aria-hidden="true"><img src="/blogs/posts/261230_3d_metrics/assets/dragon-6-1.webp" width="1024" height="1024" alt="" data-reading-surface="original" decoding="async" loading="lazy"></div><small>0.70276</small></div>
  </div>
  <figcaption>맨 오른쪽은 원본 normal render에 Gaussian blur를 적용한 결과다.</figcaption>
</figure>

Dragon 원본이 0.69228, 3M이 0.70176이다. 원본의 1024 × 1024 normal map에 Gaussian blur를 아주 살짝, σ = 1 pixel만큼 먹이고 normal의 길이를 다시 1로 맞췄다.

**0.70276.**

이제 3M을 이긴다. 이렇게 원본의 vertex normal render만 살짝 뿌옇게 해서 점수가 올라간 게 아홉 개 중 여덟 개였다.

아까 보고 얘기로 돌아가서, 만약 이게 내가 어제 학습한 모델과 오늘 학습한 모델의 성능 차이였다면 어땠을까? 나는 아마 두 숫자 중에 큰 쪽에 별생각 없이 볼드체를 쳤을 것 같다.

## 그래서 보고는 어떻게 할 건데?

이렇게 갖은 노가다를 해 보니, 이 예시들에선 카메라를 고정하고 입력 RGB와 조명 없는 normal render 사이의 DINOv2 patch similarity를 전경에서만 재는 게 그나마 괜찮았다.

저 점수로 두 모델 중 어느 쪽이 더 고품질의 디테일을 생성하는지 정확히 판단할 수 있느냐고 물어보면, 전혀 못 믿겠다.

그래도 보고는 해야 하니까 일단 큰 쪽에 **볼드체**를 치긴 한다.
전에는 별생각 없이 쳤는데, 이젠 한참 고민하다가 똑같은 데 친다.

결국 보고 자료에 넣을 Orc를 또 돌려 보고 있다.

**ALL 3D Gen Metrics are SHIT.**
