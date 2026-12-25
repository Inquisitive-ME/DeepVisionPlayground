# 1. How should a network say where something is?

**Short answer: keep the picture a picture, and make sure position counts.** On clean images, the best network we
found turns the image into a small grid, colors in the cells that lie on the shape, and answers with their average
position, a *soft-argmax*. It is typically 0.04 to 0.12 px off, with 98,436 parameters. A network that gives up the
grid and works the position out with dense layers needs 86 times as many, and is less precise. On faint shapes in
heavy noise the average is no longer the best: a map (a *heatmap*) finds them more precisely and names more of them.

![Median center error by shape size for four networks. Dense layers trained our first way: 2 to 4 px. A map: about 0.2 px. Dense layers with position counting more: 0.14 to 0.34 px. The average: 0.04 to 0.12 px](images/01_three_ways.png)

> **Rewritten on December 23, 2026.** The first version of this report said that a map beats coordinates, by a
> lot. Most of that gap came from how we had trained the coordinate network.
> [What we got wrong](#what-we-got-wrong) tells the story.

## The question

There is one shape in the image. Where is its center? All our networks start the same way: a few convolutional layers
downsample the image step by step, until a small grid is left, the *feature map*, in which each cell describes one
patch of the picture. They differ in how they get from that grid to a position.

**1. Dense layers.** Flatten the grid's 32,768 numbers into one long vector, and let every unit of the next layer look
at all of them. A last layer adds the results up to x and y. Adding can give a position: if cell 3 has weight 3 and
cell 6 has weight 6, then the sum tells you which one is lit. But nobody tells the network those weights. It has to
find 8.4 million of them from examples, and in the vector it can no longer see which cells were neighbors.

**2. A map.** Scale the grid back up into a small picture that is bright where the center is, and read off the
brightest point. A second output corrects for the map being coarser than the image.

**3. The average.** Keep the grid. One small layer (a 1x1 convolution: 128 weights plus 1, the same for every cell)
gives each cell a score: does this look like part of the shape? A softmax turns the 256 scores into shares that add up
to 1. Then comes a dense layer whose weights are written in by hand and locked: the position of each cell, 8, 24, 40
and so on. Multiply and add, and out comes the average position of everything on the shape, which is its center. We
know where the cells are, so there is nothing to learn about that. Building such knowledge into a network is called an
*inductive bias*.

The third way is not our invention. It is known as a *soft-argmax*, and has been used to find people's joints in photos
([Sun et al., 2018](https://arxiv.org/abs/1711.08229), [Nibali et al., 2018](https://arxiv.org/abs/1801.07372)).

Every network also names the shape: rectangle, circle or triangle. The averaging network reads the name from the
features of the cells, averaged with the same shares. That is known as *attention pooling*.

## What was run

One shape per 256 px image, 20 to 128 px in size, randomly placed and colored. Rectangles and triangles are also
turned at random, ellipses are not, which has a side effect ([report 3](03_naming_the_shape.md)). Each network trained
for 1,500 epochs of 1,000 newly generated images, with Adam and a learning rate that shrinks from 1e-3 to zero (cosine
decay). Three seeds each. All were scored on the same 10,000 images per size group, generated after the last of them
was trained.

## Results

Median center error in px, mean and spread over three seeds:

| | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|
| Dense layers, first way of training | 8,488,581 | 3.98 ± 0.49 | 2.63 ± 0.24 | 2.24 ± 0.22 | 2.40 ± 0.27 |
| Dense layers, position counts more | 8,488,581 | 0.34 ± 0.02 | 0.18 ± 0.01 | 0.14 ± 0.00 | 0.15 ± 0.01 |
| Map | 184,086 | 0.26 ± 0.01 | 0.20 ± 0.01 | 0.20 ± 0.01 | 0.25 ± 0.01 |
| **Average** | **98,436** | **0.12 ± 0.01** | **0.05 ± 0.00** | **0.04 ± 0.00** | **0.05 ± 0.00** |

Shapes named correctly, lowest and highest of the three seeds:

| | 20-40 px | Larger shapes |
|---|---:|---:|
| Dense layers, first way of training | 99.9% | 100.0% |
| Dense layers, position counts more | 97.7% to 98.9% | 99.9% to 100.0% |
| Map | 99.9% to 100.0% | 100.0% |
| **Average** | 100.0% | 100.0% |

Two things made the difference, one after the other:

- **What the network is graded on: 12 to 16 times more precise.** The two dense networks in the table are identical. The
  first was trained with squared error on positions from 0 to 1, where a 2.5 px miss costs 0.0001. Next to the
  naming part of the grade, position counted for almost nothing, and the network treated it that way. In
  the second, the plain distance counts instead of its square, in units of 4 px, so a small miss costs far more. The price is in the names: the smallest shapes
  drop from 99.9% to about 98%, and in noise the loss is far bigger (below). [Report 12](12_wrong_error.md) takes this apart.
- **Keeping the grid: another 3 times, with 86 times fewer parameters.**

Neither is enough alone. The averaging network trained with the old grading is 8 to 9 px off (one run).

## When the images change

None of these networks saw noise, textures or outlines in training. The same ones, tested on 1,000 changed images per
size group (median error in px, 20-40 / 40-64 / 64-96 / 96-128 px shapes, mean over three seeds):

| | Dense layers | Map | Average |
|---|---:|---:|---:|
| Unchanged | 0.34 / 0.18 / 0.14 / 0.15 | 0.26 / 0.20 / 0.20 / 0.25 | **0.12 / 0.05 / 0.04 / 0.05** |
| Blurred | 0.35 / 0.21 / 0.17 / 0.19 | 0.26 / 0.21 / 0.20 / 0.26 | **0.14 / 0.08 / 0.06 / 0.07** |
| Faint colors | 0.99 / 0.29 / 0.23 / 0.23 | 0.33 / 0.23 / 0.21 / 0.28 | **0.24 / 0.09 / 0.07 / 0.08** |
| Light noise | 4.7 / 1.9 / 0.92 / 0.69 | 0.29 / 0.22 / 0.22 / 0.28 | **0.20 / 0.10 / 0.08 / 0.10** |
| Medium noise | 33 / 14 / 5.8 / 3.2 | **0.43 / 0.28 / 0.27 / 0.35** | 6.2 / 2.4 / 1.1 / 0.91 |
| Heavy noise | 61 / 37 / 17 / 8.9 | **0.88 / 0.47 / 0.39 / 0.49** | 33 / 12 / 4.3 / 2.6 |
| Textured background | 77 / 63 / 46 / 35 | **2.9 / 1.2 / 0.81 / 0.83** | 68 / 39 / 20 / 12 |
| Outlines only | 1.3 / 3.4 / 5.5 / 6.4 | 0.46 / 0.98 / 2.7 / 36 | **0.59 / 0.66 / 0.82 / 1.0** |
| Shapes blended from four colors | 1.4 / 2.4 / 4.3 / 7.8 | 1.2 / 2.3 / 4.1 / 8.1 | **1.0 / 1.7 / 2.7 / 4.9** |

Shapes named correctly on the same images, in % (33% is guessing):

| | Dense layers | Map | Average |
|---|---:|---:|---:|
| Unchanged | 98 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 |
| Blurred | 91 / 99 / 100 / 99 | 99 / 100 / 100 / 100 | 100 / 100 / 100 / 100 |
| Faint colors | 89 / 96 / 98 / 95 | 99 / 100 / 100 / 100 | 97 / 99 / 99 / 97 |
| Light noise | 42 / 53 / 65 / 67 | 99 / 100 / 100 / 100 | 100 / 100 / 100 / 99 |
| Medium noise | 33 / 34 / 40 / 39 | 92 / 99 / 100 / 100 | 93 / 98 / 98 / 87 |
| Heavy noise | 33 / 32 / 34 / 33 | 75 / 91 / 98 / 98 | 70 / 81 / 82 / 66 |
| Textured background | 32 / 35 / 31 / 34 | 53 / 71 / 80 / 80 | 39 / 53 / 57 / 48 |
| Outlines only | 35 / 35 / 34 / 35 | 48 / 35 / 41 / 43 | 34 / 35 / 34 / 35 |
| Shapes blended from four colors | 87 / 82 / 73 / 63 | 98 / 99 / 99 / 93 | 95 / 95 / 95 / 85 |

- **The average is the most precise on clean, blurred and faint images,** and the only one that still finds the center of
  large outlines. Its answer comes from all around the shape, so an empty middle does not matter. The map has to find a middle
  that looks just like the background.
- **On noise and textures it has never seen, trust the map.** This is a *distribution shift*. In an average every cell
  has a vote, and in a noisy image hundreds of background cells each get a tiny one. Together they pull the answer
  away. The map only looks at its highest point.
- **Finding is not naming.** The average finds outlines to within about 1 px, but only guesses what they are. So do the
  dense layers, and the map does only a little better.
- **Making position count more costs names in noise.** With light noise, the dense network in the table names 34 to 91%,
  depending on size and seed. Trained our first way, it names 82 to 99%.
- **These are typical misses.** Now and then the average goes far wrong, with light noise on small shapes and with faint
  colors on shapes of any size. So its *mean* error there is larger than the map's (on the smallest shapes 1.2 against
  0.3 px with light noise, and 3.0 against 0.9 px with faint colors).
- **All of them find shapes they never saw.** On hexagons they are as precise as on their own shapes. On cups they
  land close to the center of mass, handle included: 0.2 to 0.5 px away, and up to 2 px for the map on large cups. Report 10 will have more on this.

**The average has a limit the map does not have.** One average is one answer. With two shapes in the image it usually
lands between them, where there is nothing. A map can have two peaks. Report 4 will look at several shapes, including
networks with several averages.

It also works because "center" means the center of mass here, for all three shapes. It would not find the
handle of a cup.

## Trained only on the left half

What does a network learn about positions? We trained both kinds again, but with every shape's center in the left half of the image, and then tested
them on both halves (mean error and shapes named correctly, three trainings each, 4,000 new images per row):

| Center of the shape in the | Dense layers | Average |
|---|---:|---:|
| left half, as in training | 0.21 px, 99.8% | 0.09 px, over 99.9% |
| right half | **32.8 px, 66.8%** | **0.09 px, over 99.9%** |
| right 30% of the image | 65.0 px, 52.1% | 0.11 px, 99.9% |

A dense layer has its own weights for every position, so it learns every position separately. The weights for the right side of the image never saw
a shape, and the further right a shape lies, the worse it gets. The 1x1 convolution has the same 129 weights for every cell, so what it learns on the left also works
on the right. [Try it yourself](../../videos/left_half/).

That is only about positions. On shapes larger than any in the training, the dense layers did better than the average: 0.85 against 4.7 px
(trained on 20 to 64 px, tested on 96 to 128 px, three trainings each).

## Does this need a network at all?

**Not on these images.** Here is a hand-written finder with no training at all: blur the image a little, split the
pixels into two groups by how far they are from the background color (Otsu's method), keep the largest connected
component, fill its holes, and take the average position. Its median error in px on the same kinds of images, next to
the best of our networks (the larger shapes come last, as above; 0 means less than 0.005):

| | Hand-written | Best network |
|---|---:|---:|
| Unchanged | 0 / 0 / 0 / 0 | 0.12 / 0.05 / 0.04 / 0.05 (average) |
| Blurred | 0 / 0 / 0 / 0 | 0.14 / 0.08 / 0.06 / 0.07 (average) |
| Faint colors | 0 / 0 / 0 / 0 | 0.24 / 0.09 / 0.07 / 0.08 (average) |
| Light noise | 0.05 / 0.03 / 0.03 / 0.03 | 0.20 / 0.10 / 0.08 / 0.10 (average) |
| Medium noise | 0.09 / 0.06 / 0.05 / 0.04 | 0.43 / 0.28 / 0.27 / 0.35 (map) |
| Heavy noise | 0.15 / 0.11 / 0.09 / 0.08 | 0.88 / 0.47 / 0.39 / 0.49 (map) |
| Textured background | 0.22 / 0.15 / 0.12 / 0.11 | 2.9 / 1.2 / 0.81 / 0.83 (map) |
| Outlines only | 0 / 0 / 0 / 0 | 0.59 / 0.66 / 0.82 / 1.0 (average) |
| Shapes blended from four colors | 0.69 / 0.86 / 0.92 / 1.0 | 1.0 / 1.7 / 2.7 / 4.9 (average) |

It locates shapes better on every kind of image we tried, because we know the rules these images were made by, and wrote them in: the
border is background, and everything that hangs together is one shape. We also knew which changes were coming,
while the networks had only seen plain images.

Such rules hold only as long as what they assume. A simpler finder that takes everything off the background's exact
color for the shape is perfect on plain images, and 57 to 90 px off as soon as there is light noise. The blur that saves the other
one from noise also rounds off corners: it names only 73% of the smallest shapes correctly on plain images, where the
networks name 98 to 100%.

So these images are not a case for networks. They are a place to study how networks learn, because we know
the right answer, and can change one thing at a time. Networks earn their keep where nobody can write the rules down.

## What this shows

- **Do not make a network learn what you already know.** The position of a grid cell is known. Writing it in replaced 8.4
  million learned numbers by 512 fixed ones, and made the answer more precise.
- **Before you blame the design, look at the grade.** The dense network looked like a bad idea for most of this project. It
  was a reasonable idea with a grading that ignored half of its job.
- **The most precise network is not always the best one.** It depends on what the images will be like.

## What we got wrong

This report has been wrong twice, and each correction taught us more than the first answer did.

1. **First version: coordinates are 14 to 18 px off, a map 1 to 7.** The coordinate network had no normalization
   layers, although the map network did. Most of the units in its hidden layer had also shut down during training, and it
   had not trained long enough.
2. **Second version: coordinates are 2 to 4 px off, a map 0.2 to 0.3.** We had repaired all that, and called both networks
   "trained as well as we know how". The question whether the coordinate network could be made any better showed that we
   had not looked at its grading.
3. **This version:** with that fixed, dense layers are about as good as the map, and the averaging network is better than both.

The lesson we took from it: **when one approach loses badly, find out why before you believe it.**

## How sure we are

- **The ranking on clean images** is solid: three seeds each and little spread. The average is ahead of the others at every
  size. The dense network and the map trade places with size, and are close.
- **The changed images** show large differences, but some depend on the seed. With medium noise, one averaging network
  was typically 1.5 px off on the smallest shapes and another 12.
- **None of them were trained for those changes, and that matters.** Trained on noise and textures instead (every image noisy,
  half of them textured), the average is typically 0.1 to 0.3 px off on both, and closer than a map (0.3 to 0.4 px) or
  dense layers (0.2 to 0.7 px) trained the same way. The order is the same in all three trainings, scored in
  [`data/01_trained_on_noise.json`](data/01_trained_on_noise.json). It does not help much with changes that were not in the
  training: on outlines, all three still only guess the name.
- **The average stops being the best when shapes are faint as well as noisy.** For [report 0](00_rules_or_network.md) we
  trained both on heavy noise and faint colors, three trainings each. The average was typically further off than the map
  in 19 of the 20 combinations of size and color we tested, and named fewer shapes correctly in 19 of 20. One example:
  of shapes of 64 to 96 px with a color difference of 15 to 30, it named 63 to 65%, and the map 96%. The scores are in
  [`data/00_faint.json`](data/00_faint.json).
- The map network is deeper than the other two. We compared the best version of each approach we have, not
  one single change.
- These are plain shapes on plain backgrounds.
- **The hand-written finder** was tested on 1,000 images per size group and change (2,500 for unchanged images), drawn with the same
  settings and seed as for the networks.

## Reproduce it

```bash
COMMON="--gpu-data --epochs 1500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1"
SINGLE="--task single --encoder simple_gn"
python -m scripts.run_training $SINGLE --head-norm $COMMON                              # dense, first way
python -m scripts.run_training $SINGLE --head-norm --coord-loss l1 $COMMON              # dense, position counts more
python -m scripts.run_training $SINGLE --coord-head average --coord-loss l1 $COMMON     # average
python -m scripts.run_training --task heatmap --width 16 --depth 6 $COMMON              # map

# Repeat with --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20270114 \
    --out docs/reports/data/01_three_ways.json
python -m scripts.eval_by_size runs/<each run> --num-images 1000 --test-seed 20270114 \
    --test-images '{"add_noise": true, "noise_std": 25}' --out noise25.json    # and so on for each change
python -m scripts.classical_finder --test-seed 20270114 --test-images '{"add_noise": true, "noise_std": 25}' \
    --out hand_written_noise25.json    # and so on
python -m scripts.make_report_figures
```

The left-half test is in [`data/01_left_half.json`](data/01_left_half.json), and the files to train both networks are in
[`videos/left_half`](../../videos/left_half/). The scores on changed images are in [`data/01_changed_images.json`](data/01_changed_images.json), those of the hand-written
finders in [`data/01_hand_written.json`](data/01_hand_written.json). The numbers behind the two
earlier versions are in [`data/01_coordinates_vs_heatmap.json`](data/01_coordinates_vs_heatmap.json).
