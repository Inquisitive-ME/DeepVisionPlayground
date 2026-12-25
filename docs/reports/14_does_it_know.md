# 14. Does a network know when it is wrong?

**Short answer: only on images like the ones it trained on.** There, its confidence fits. In noise it had never seen, our
dense network was 99% sure of its names and right 37% of the time. And the confidence does not reliably warn of things
the network does not know: two of our networks call random pixels a triangle, with practically 100% confidence.

![Top: how sure four networks are and how often they are right, without noise and with 10, 25 and 50 levels. The two lines lie on each other for the network trained on everything. For the dense network the confidence stays near 100% while the names fall to guessing. Bottom: a table of unknown things and the share that passes a threshold on the confidence. Nearly all outlines and random pixels pass for the dense and the average network, and nearly all hexagons and cups pass by the height of the map's peak](images/14_how_sure.png)

## The question

A network that names shapes gives each name a share, with a softmax, and the shares add up to 100%. The largest share
is its *confidence*. It is tempting to read it as a probability: 90% sure, so right nine times out of ten. A network
where that is true is called *calibrated*. Is ours? And does it drop when the network sees something it does not know?

## What was run

No new trainings. We tested four finished networks, three trainings each. The dense, average and map networks of
[report 1](01_coordinates_vs_heatmap.md) trained on clean, filled shapes only. The fourth is an averaging network trained on
much more: noise, blur, textures, outlines and larger shapes.

- **Normal shapes:** 1,000 images in each of four size groups, 20 to 128 px, clean and with noise of 10, 25 and 50 levels
  out of 255.
- **Other things, *out of distribution*:** 1,000 images each of hexagons, cups, outlines, random pixels, and empty
  images in one plain color.

As a threshold we took, for each network, the confidence that 95% of its clean normal shapes reach. Then we counted what
else reaches it. For the map we did the same with the height of its peak.

## Results

### Sure against right

Average confidence, and names that are right, mean of three trainings:

| Noise | Dense | Average | Map | Trained on everything |
|---|---:|---:|---:|---:|
| None | 98.6% / 99.6% | 99.9% / 100.0% | 100.0% / 100.0% | 99.9% / 99.9% |
| 10 levels | 96.5% / 57.1% | 99.7% / 99.9% | 99.9% / 99.9% | 99.9% / 99.9% |
| 25 levels | 98.6% / 37.4% | 97.6% / 94.2% | 99.4% / 97.8% | 99.9% / 99.9% |
| 50 levels | 99.8% / 33.3% | 94.1% / 75.3% | 98.3% / 90.8% | 99.6% / 99.5% |

On clean shapes the two numbers fit for every network. For the one that trained with noise, they fit in noise too. The
others met noise for the first time, and they become wrong faster than they become unsure. The dense network even gets
surer as the noise grows, while its names fall to guessing.

Keeping only the sure answers does not help enough. Of those with at least 90% confidence, 37% are right for the
dense network with 25 levels of noise, and 82% for the average with 50.

### Known against unknown

Share that reaches the threshold, mean of three trainings:

| | Hexagons | Cups | Outlines | Random pixels | Empty |
|---|---:|---:|---:|---:|---:|
| Dense | 41% | 70% | 99% | 100% | 87% |
| Average | 19% | 26% | 99% | 100% | 15% |
| Map | 30% | 49% | 59% | 10% | 16% |
| Trained on everything | 29% | 26% | 68% (it knows them) | 0% | 5% |
| Map, by the height of its peak | 94% | 96% | 58% | 6% | 16% |

- **Hexagons are doubted, but not enough.** Shown a hexagon and a normal shape, the networks are surer of the normal
  one 85% to 95% of the time (the *AUROC*). Still, 19% to 41% of the hexagons pass.
- **Outlines and random pixels pass as triangles.** The dense and the average network are surer of an outline than of
  most normal shapes. [Report 3](03_naming_the_shape.md#what-does-it-go-by) looks at what they go by.
- **The peak answers another question.** It says whether something is there, not whether the network knows it. Hexagons and
  cups pass, most random pixels and empty images do not.
- **More variety in training helped with what was in it.** That goes for noise and for random pixels, which it had as
  backgrounds. It did not help with hexagons.

### A threshold has a price

In noise it also throws out normal shapes. The average network keeps 72% of them with 25 levels, and 50% with 50. For the
dense network it fails the other way: with 50 levels 99% pass, and a third of all names are right.

## What this shows

- **Confidence fits what a network knows, not what it does not know.** It is learned from the training images, and worth
  something on images like them.
- **There is no "none of these".** The shares add up to 100% over three names, so everything becomes a rectangle, a circle
  or a triangle.
- **Ask the right number.** Is something there? The peak. Which of the three is it? The confidence. Is it one of the three
  at all? Neither answers that well.
- **Try a threshold on images you do not expect,** not only on good ones.

## How sure we are

- **Three trainings each.** They agree that the dense network is far too sure in noise, and that outlines pass for the dense
  and the average network. Elsewhere they differ: with 10 levels, the three dense networks name 39%, 55% and 78%
  correctly, and by its peak the map lets 37%, 10% and 0% of the empty images pass.
- **With hexagons, we had expected worse.** Before the test we wrote down that more than half would pass.
- **The fourth network differs in more than its images.** It trained for 3,000 epochs instead of 1,500, and looks at each
  image twice, the second time from further away.
- **We tested the plain confidence only.** It can be corrected afterwards, for example with temperature scaling
  ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)). We have not tried that.

## Reproduce it

```bash
# Dense, average and map: see report 1. The network trained on everything, also with seed 2 and 3:
cat > everything.yaml <<END
{task: single, encoder: simple_gn, coord_head: average, coord_loss: l1, second_look: true, gpu_data: true,
 epochs: 3000, lr: 0.001, lr_decay: cosine, augment: [noise, blur], seed: 1,
 train: {shape_size_range: [20, 240], largest: 0.95, background: random, shape_outline: random,
         outline_chance: 0.25, multicolor_chance: 0.25, color_threshold: 10}}
END
python -m scripts.run_training --config everything.yaml

python -m scripts.confidence runs/<each run> --out docs/reports/data/14_confidence.json
python -m scripts.make_report_figures
```

The numbers are in [`data/14_confidence.json`](data/14_confidence.json).
