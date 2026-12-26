# 10. What does it take to generalize, and is the answer always more data?

**Short answer: a network generalizes along the lines of what it learned, and that can be something else than you
think.** Ours was trained on filled rectangles, circles and triangles. It finds the center of hexagons, cups and stars it
never saw, to within about 1 px. But shown the thin outline of a shape it knows, it finds only 57% of the centers and
predicts the correct shape category for 39%, little better than guessing. It did not learn "shape". It learned "the middle
of a patch in a different color".

**More of the same data does not change that. More diverse data does, and it is not the only way:**

- **Augmentation** came within 3 points of diverse training images on average, whenever the change can be made from the
  image alone.
- **Preprocessing** that uses what we know about the images repaired almost every failure without any training, until the
  images broke one of its assumptions.

![Nine kinds of test images with the predictions of a network trained only on plain filled shapes. It is correct on plain images and finds new shapes, but predicts triangles for outlined rectangles, and misses huge shapes](images/10_changed_images.png)

## The question

"It generalizes" can mean two things:

1. **New images from the same distribution.** [Report 9](09_fixed_vs_unlimited_data.md) is about that. With 100,000
   different training images, our networks did as well on new ones as with unlimited data.
2. **Images from another distribution.** New shapes, colors, angles and sizes, noise, blur, textures. Here even unlimited
   training images need not help, because none of them shows the change.

This report is about the second. Where does a network break, why there, and what helps?

## What was run

The map network of [report 5](05_training_settings.md) with 184,086 parameters. It predicts the center and the shape
category of one shape in a 256 px image. Unless we say otherwise, a training is 500 epochs of 1,000 new synthetic images,
with a learning rate that shrinks from 1e-3 to zero.

**Plain images** are what most of our reports use: one filled shape of 20 to 128 px in one color, on a flat background in
any other color. Rectangles and triangles are turned to any angle. We trained the network on 25 kinds of images, some less
diverse than plain and some more, three times each, and tested every one on 24 kinds. A center counts as **found** when the
prediction is within 5 px. Ranges are the lowest and highest of three trainings.

## Where networks break

![Two tables of what each network was trained on against what it was tested on, for the center and for the shape category. Most rows are dark away from what they were trained on. The rows trained on all variation are light almost everywhere](images/10_trained_on_tested_on.png)

*Average of three trainings. "Low contrast" is a color difference of 5 to 10 levels out of 255, "strong noise" a standard
deviation of 80, "blur" a radius of 4 px, "texture" a background of random pixels.*

- **The category breaks before the center.** With blur, the plain network still finds every center, and predicts 77% to 84% of the
  categories correctly. In strong noise it is 86% to 93% of the centers and 58% to 77% of the categories.
- **But the center is not safe either.** Trained on 40 to 64 px only, the network finds 9% to 17% of the shapes of 96 to
  128 px. Trained on warm shapes on cool backgrounds only, it finds 47% to 80% once all colors appear.
- **It is independent of color for free,** because plain training images come in all colors.

### Center: it looks for a patch, not for an outline

A cup it never saw is no problem, and the outline of a rectangle is. So what does the network look for? We drew outlines of
every thickness on shapes of every size, for three networks trained on plain images for 1,500 epochs.

![Three graphs. Fewer centers are found as the hole gets wider, nearly the same for shapes of all sizes. A faint tint inside the outline brings them back. The category depends on how much of the shape is filled, and hollow shapes are predicted to be triangles](images/10_hollow_shapes.png)

- **The width of the hole decides** (left). It matters little whether a hole of 48 to 64 px sits in a small shape with a line
  of 3 px or in a large one with a line of 25 px: on average, 83% and 91% are found.
- **A faint tint in the hole repairs it** (middle). If the network needs a patch that differs from its surroundings, a little
  color inside should be enough, with the outline left as it is. It is. With less than a tenth of the line's color, 9% to
  15% of these large outlines are found, with 20% to 30% of it 93% to 98%.
- **The more hollow, the more triangles** (right). Less than 30% filled, 82% to 97% of the rectangles are predicted to be
  triangles, so the perfect score on outlined triangles means nothing. [Report 3](03_naming_the_shape.md#why-is-a-hollow-circle-a-triangle)
  traces this, for rings, to the tips of the triangles in training.

"The middle of a patch that differs from its surroundings" is a perfect solution for filled shapes. Nothing in the training
images could tell the network that we meant something else. It also explains why new shapes work, and the ring, whose
middle is background, works least:

| Never seen in training | Hexagon | Star | Cup | Crescent | Ring |
|---|---:|---:|---:|---:|---:|
| Center found | 100% | 99.9 to 100% | 100% | 94 to 99% | 83 to 94% |
| Median error | 0.4 to 0.5 px | 0.8 to 1.4 px | 0.7 to 0.9 px | 1.7 to 2.1 px | 1.3 to 2.9 px |

(The true center is the center of mass. The error is averaged over four size groups.) Trained on rectangles only, the
network still finds all circles and triangles, and hexagons and stars to within 0.2 to 0.3 px. The *category* cannot
generalize like this: a hexagon is predicted to be a circle, because there is no fourth answer
([report 14](14_does_it_know.md)).

### Shape category: one part of the shape is enough

Networks are not rotation invariant by default. Ours handle turned shapes because their training images are full of them.
Trained on upright shapes only, they do not:

![Correct shape categories by angle. Trained on upright shapes, rectangles are almost never correct between 20 and 70 degrees, and return near 90, where they stand straight again. Triangles fail around 60 degrees and upside down. With random rotation, nearly all are correct at every angle](images/10_turned_shapes.png)

Between 20 and 70 degrees, not even 1% of the rectangles are correct. They are predicted to be circles or triangles. A
triangle standing on its tip is a rectangle to all three networks, 98% to 99% of the time. The center survives: 0.7 to
1.3 px off for a turned rectangle, instead of 0.35 to 0.40.

**Why?** A turned rectangle no longer has a flat edge at the top. A triangle on its tip does. If the networks only went by the
upper end, both mistakes would follow. In upright training images that is enough: a tip means triangle, a flat edge
rectangle, a round end circle. The lower end is not enough, because rectangles and triangles both stand on a flat edge.

To test this, we joined the upper half of one shape to the lower half of another:

![Left: six hybrid shapes with their predicted category, which is that of the upper half every time. Right: networks trained on upright shapes follow the upper half in 95 to 96 percent of hybrids. Those trained with random rotation or at all angles differ from training to training](images/10_halves.png)

**All three networks go by the upper half,** in 95% to 96% of the hybrids. This is shortcut learning
([Geirhos et al., 2020](https://arxiv.org/abs/2004.07780)): the network uses whatever separates the training images, and stops
there. [Report 3](03_naming_the_shape.md) has more examples, color among them.

**Random rotation repairs the angles.** With half of the training images turned at random, 94% to 98% of all plain shapes are
correct, against 64% to 66% without it. What these networks go by instead is less clear. On hybrids, one follows the
upper half in 86% of the cases, another the lower half in 48%, and those trained at all angles from the start disagree just
as much. Every one of them is still 99% to 100% correct on whole upright shapes, so a test on whole shapes does not show
the difference.

## Three ways to repair it

![For ten weaknesses, the share of centers found and categories correct: as it is, after training on diverse images, after training with augmentation, and with preprocessing and no training](images/10_three_ways_out.png)

### 1. More diverse training images

This worked for everything we tried, if you can get such images. It covers what you add, and not always more. Trained on
thin outlines *only*, the network also handles thick ones. But it finds just 51% to 65% of the filled shapes, and 1% to 14% on
textures.

### 2. Augmentation

Augmentation changes the training images at random. We change half of them each time. A rotation or a zoom also moves the
center, so the label has to move along.

**It replaces diverse images when the change can be made from the image alone.** Correct categories, on images with the
change:

| Change | Without it in training | With augmentation | With diverse images |
|---|---:|---:|---:|
| All colors, trained on warm shapes on cool backgrounds | 56 to 59% | 97 to 99.7% (random mix of the channels) | 99.4 to 99.7% |
| All sizes, trained on 40 to 64 px | 53 to 61% | 98.8 to 99.3% (random zoom) | 99.4 to 99.7% |
| All angles, trained upright | 64 to 66% | 94 to 98% (random rotation) | 99.4 to 99.7% |
| Thin outlines, trained on filled shapes | 38 to 39% | 97.5 to 98.5% (edges only) | 98 to 99% |
| Textured backgrounds, trained on flat ones | 45 to 64% | 75 to 92% (noise, blur, low contrast) | 94 to 97% |

Outlines need an augmentation made for them: it keeps only the edges of the image and draws them in new colors. The usual
noise, blur and low contrast do little there (44% to 51%). And noise over the whole image is not the same as a textured
background, but it helps.

**It also adds up.** We trained on the most similar images we could think of: only upright shapes of 40 to 64 px, only warm on cool. That
network finds 33% to 38% of plain shapes. Trained on the same images with all of these augmentations, it finds 98% to 99%, with
94% to 95% of the categories correct, and does nearly as well on outlines and textures it never saw.

**It helps exactly as far as it reaches.** Five kinds of color augmentation, trained on warm shapes on cool backgrounds and
tested on all colors:

![Five networks trained on warm shapes on cool backgrounds, with examples of their training images. Without augmentation, or with mild color jitter, they fail on colors unlike their own. With inverted colors they manage the opposite colors but not those in between. Only random color mixing works everywhere](images/10_color_reach.png)

What counts is the *difference* between shape and background, here "more red, less blue". The graphs sort the test images by
how similar their color difference is to that one.

- **Color jitter** at common strengths (brightness, contrast and saturation up to 40%, hue up to 36 degrees) stays close to
  the original colors. It finds 46% to 77% of the shapes, no better than the 47% to 80% without it.
- **Inverting the colors** adds the exact opposite and leaves a gap in between, where 73% to 82% are found.
- **Shuffling the channels** closes most of the gap. The weakest spot are shapes that are only lighter or darker than their
  background (89% to 99% found), because no shuffle turns red on blue into that.
- **Mixing the channels at random** can produce any pair of colors, and works everywhere.

[Report 3](03_naming_the_shape.md#when-the-color-gives-it-away) shows what a random hue does when the color gives the category
away.

### 3. Preprocessing: use what you know

We know things about these images that the network was never told. Each takes a few lines of code before the network, and no
training:

| What we know | What the code does |
|---|---|
| The edge of the image is background | Takes whatever differs from it as the object |
| Neighboring pixels of one surface have the same color | Blurs the image first where they disagree |
| What a closed line surrounds belongs to the object | Fills it in |
| The color does not matter | Redraws the object and the background in two colors known from training |
| Size and place do not matter | Moves the object to the middle, scaled to 64 px, and converts the center back |

![Eight images, and what the network gets instead: one shape of medium size on a flat background. Outlines are filled, noise is gone, tiny and huge shapes have the same size. In the last one, a cup has become part of the shape](images/10_cleaned_pictures.png)

The networks trained on plain images now find at least 99% of the outlined, faint, multi-colored, tiny (10 to 20 px) and huge
(180 to 240 px) shapes, with 97.5% to 100% of the categories correct. In noise and textures it is 97% to 98% and 94% to 97%.
Even on plain images it helps: scaled up to 64 px, the smallest shapes go from 97% correct categories to 100%. And for the
tiny ones it beats training on them, where 500 epochs with shapes from 10 px on get only 46% to 75% correct. If the code also
turns every object upright, the network trained on the most similar images goes from 39% to 44% correct categories to 100%. Only blur
stays as it was, at 77% to 86%: what blur has rounded off, no knowledge about colors brings back.

At this point there is little left for the network to do. [Report 0](00_rules_or_network.md) is about rules that do without
one.

**Its limit is its assumptions.** We generate these images, so we know their rules exactly. Now put one or two cups next to the
shape. "Whatever differs from the background is the object" is no longer true, and only 68.5% of the shapes are found, whichever
network comes next. We could write a rule for cups, and then one for everything else that is not a shape. Or we train with
cups in the images that no label mentions: that network finds 95% and gets 97% of the categories correct. It pays elsewhere, though: it
finds only 10% to 17% of thin outlines, and half of the shapes in strong noise.

**Knowledge can also be built into the network.** The averaging network of [report 1](01_coordinates_vs_heatmap.md) does not have to
learn what a center is, because its answer is an average of positions. It is 0.1 to 0.4 px off on the five new shapes and finds
97% to 98% of thin outlines. But noise and textures pull at that average, and there it finds 11% to 28% and 4% to 10%.

## What diversity costs

More diverse images leave fewer of each kind. This is what it does to plain images, for the smallest shapes (20 to 40 px):

| Trained on | Epochs | Median error | Category correct |
|---|---:|---:|---:|
| Plain | 500 | 0.49 to 0.60 px | 97.4 to 98.8% |
| Filled and outlined | 500 | 0.52 to 0.60 px | 96.9 to 98.9% |
| Flat and textured backgrounds | 500 | 0.63 to 0.74 px | 82 to 93% |
| Plain, with noise, blur and low contrast | 500 | 0.64 to 0.69 px | 46 to 84% |
| All of these | 500 | 0.71 to 0.78 px | 48 to 74% |
| **All of these** | **1,500** | **0.50 to 0.54 px** | **97.1 to 98.3%** |
| Plain | 1,500 | 0.24 to 0.28 px | 99.9 to 100% |

Outlines cost nothing. Noise and textures cost the smallest shapes a lot, and three times more training wins it back. That last
network is the most capable one here: it finds 99% to 100% of outlined, noisy, textured, blurred (up to 4 px) and faint
shapes, with 97% to 99.6% of the categories correct. It still fails on what was not in its training: huge shapes (7% to 11% found) and cups around the
shape (50% to 54%).

## So, is the answer more data?

Only if the data is more diverse. Three times as many plain images raised the centers found on thin outlines from 57% to 65%,
and left the categories at 34% to 39%. Which way to choose depends on what you know:

| You know | Then |
|---|---|
| What changes, and how to undo it | Preprocessing. No training, but every assumption has to hold for every image |
| What changes, but not how to undo it | Augmentation. Look at what it can and cannot produce |
| Only that it varies | Diverse training images, including things that are *not* objects |

And first find out what your network goes by. Hybrids, outlines and a tint need no training, take minutes, and explained
failures that the scores only counted.

## How sure we are

- **The large effects:** very sure. Three trainings each, 4,000 test images per kind (1,000 for tiny and huge shapes). The images
  for all numbers here, except the checks named below, were generated after every choice was made. The numbers with
  preprocessing rest on 800 images per kind, and on 200 for tiny and huge shapes.
- **What the networks look for:** the hole, the tint and the hybrids each change one thing, and all three trainings agree on each. That
  upright networks go by the *upper half* is tested. That rotation removes the shortcut is not: we only know that the angles are
  repaired.
- **Some trainings differ a lot,** where the ranges are wide. Of the three networks trained on warm on cool, one finds 72%
  of the shapes in opposite colors, another 6%. Trained with noise, blur and low contrast, the
  three get 46%, 68% and 84% of the smallest shapes correct.
- **Learning rate:** 1e-3 for every kind of image. We checked seven kinds with 3e-4, 3e-3 and 1e-2 too, one training each, on other
  test images ([scores](data/10_learning_rates.json)). For six of them 1e-3 was the best or level. With all variation, 3e-3 was one
  point ahead, less than trainings differ anyway. And the weaknesses stay: at every rate, the plain network finds 56% to 61% of
  thin outlines, and the one with color jitter 55% to 79% of the shapes when all colors appear.
- **The preprocessing had an advantage.** We wrote it knowing which changes were coming. On photographs, most of its assumptions would fail.
- **The images are drawn by a new, faster renderer.** In an early check, three plain networks scored within about 5 points on
  the same kinds of images drawn by the old one.
- All of this is one architecture, 256 px images and simple shapes.

## Reproduce it

[`configs/image_variations.yaml`](../../configs/image_variations.yaml) lists every kind of training and test image, and
[`scripts/prepare.py`](../../scripts/prepare.py) holds the preprocessing.

```bash
STUDY="python -m scripts.image_variations configs/image_variations.yaml"
$STUDY --write-configs study --seeds 1 2 3
for f in study/*.yaml; do python -m scripts.run_training --config "$f"; done

# Then, with the finished runs (the script takes the kind and the seed from names like img_plain_s1):
D=docs/reports/data; SEED="--test-seed 20261224"
$STUDY $SEED --score runs/img_* --num-images 1000 --out $D/10_scores.json
$STUDY $SEED --score runs/img_* --num-images 200 --out $D/10_prepared.json \
    --prepare nothing clean "clean and pose" "clean, pose and turn"
for s in outlines tinted colors angles hybrids; do
  $STUDY $SEED --score runs/img_* --sweep $s --num-images 12000 --out $D/10_$s.npz
done
$STUDY $SEED --score runs/img_plain_s1 --examples 3 --out $D/10_examples.json
python -m scripts.unseen_shapes runs/img_* --test-seed 20261224 --out $D/10_unseen_by_training.json
python -m scripts.make_report_figures
```

The averaging network is trained as in report 1.
