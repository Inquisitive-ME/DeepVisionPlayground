# 10. What does it take to generalize, and is the answer always more data?

> **Draft.** Numbers in double brackets are placeholders until all 75 trainings are scored on unused test images.

**Short answer: a network generalizes along the lines of what it learned, and that can be something else than you
think.** Ours was trained on filled rectangles, circles and triangles. It finds the center of hexagons, cups and stars it
never saw, to within [[1 px]]. But give it the outline of a rectangle, and it finds [[61%]] of them and predicts the correct shape
category for [[40%]]. It did not learn "shape". It learned "the middle of a patch in a different color".

**More data of the same kind does not change that. More diverse data does, and there are two other ways:**

- **Augmentation** was as good as diverse training images whenever the change can be made from the image alone.
- **Preprocessing,** built on what we know about the images, repaired nearly every failure with no training at all, until
  the images broke one of its assumptions.

![Nine kinds of test images with the predictions of a network trained only on plain filled shapes. It is correct on plain images and finds new shapes, but predicts triangles for outlined rectangles and circles, and misses huge shapes](images/10_changed_images.png)

## The question

"It generalizes" can mean two things:

1. **New images from the same distribution.** [Report 9](09_fixed_vs_unlimited_data.md) is about that. With 100,000
   different training images, our networks did as well on new ones as with unlimited data.
2. **Images from another distribution.** New shapes, colors, angles and sizes, noise, blur, textures. Here even unlimited
   training images do not have to help, because none of them shows the change.

This report is about the second. Where does a network break, why there, and what helps?

## What was run

The map network of [report 5](05_training_settings.md) with 184,086 parameters. It predicts the center and the shape
category of one shape in a 256 px image. Each training is 500 epochs of 1,000 new synthetic images, with a learning rate that
shrinks to zero.

**Plain images** are what most of our reports use: one filled shape of 20 to 128 px, at any angle, in any color on a
background of any other color. We trained the network on 25 kinds of images, some less diverse than plain and some more,
three times each, and tested every one on [[24]] kinds. A center counts as **found** when it is within 5 px.

## Where networks break

![Two tables of what each network was trained on against what it was tested on, for the center and for the shape category. Most rows are dark away from what they were trained on. The rows trained on all variation are light almost everywhere](images/10_trained_on_tested_on.png)

- **The category breaks before the center.** With strong noise, blur or a textured background, the plain network still finds
  [[...]] of the shapes, and gets the category of [[...]] correct.
- **But the center is not safe either.** Trained on 40 to 64 px only, the network finds [[14%]] of the shapes of 96 to 128 px.
  Trained on warm shapes on cool backgrounds only, it finds [[70%]] when all colors appear.
- **It is independent of color for free,** because plain training images come in all colors.

### Center: it looks for a patch, not for an outline

A cup it never saw is no problem, and the outline of a rectangle is. So what does the network look for? We drew outlines of
every thickness, on shapes of every size.

![Three graphs. Finding gets worse as the hole gets wider, the same for shapes of all sizes. A faint tint inside the outline brings it back. The shape category depends on how much of the shape is filled, and hollow shapes are predicted to be triangles](images/10_hollow_shapes.png)

- **Only the width of the hole counts** (left). The size of the shape and the thickness of the line make no difference: the
  curves for four sizes lie on each other.
- **A faint tint in the hole repairs it** (middle). The hypothesis was that the network needs a patch that differs from its
  surroundings, however little. So we left the outline alone and tinted the inside. With [[a third]] of the line's color, the
  share it finds goes from [[4%]] to [[98%]].
- **The more hollow, the more triangles** (right). Below 30% filled, [[85% to 97%]] of the rectangles are predicted to be
  triangles. The [[100%]] for outlined triangles says nothing about triangles, then.

"The middle of a patch that differs from its surroundings" is a perfect solution for filled shapes. Nothing in the training
images could tell the network that we meant something else. It also explains the new shapes:

| Trained on filled rectangles, circles and triangles | Hexagon | Cup | Star | Crescent | Ring |
|---|---:|---:|---:|---:|---:|
| Average miss of the median, map network | [[ ]] | [[ ]] | [[ ]] | [[ ]] | [[ ]] |

### Shape category: one half of the shape is enough

Networks are not rotation invariant by default. Ours handle turned shapes because their training images are full of them.
Trained on upright shapes only, the category falls apart:

![Correct shape categories by angle. Trained on upright shapes, rectangles are hardly ever correct between 15 and 70 degrees, and return near 90, where they stand straight again. Triangles fail around 60 degrees and upside down. With random rotation, all are correct at every angle](images/10_turned_shapes.png)

Between 20 and 70 degrees, [[0%]] of the rectangles are correct, and [[...]] are predicted to be triangles. A triangle standing on
its tip is predicted to be a rectangle. The center survives: [[1 to 2 px]] off instead of under 1.

**Why?** A turned rectangle has a tip at the top. A triangle on its tip has a flat edge at the top. If the network only looked at
the upper end, both mistakes would follow. In the training images that is enough: a tip means triangle, a flat edge
rectangle, a round end circle. The lower end is not, because upright rectangles and triangles both stand on a flat edge.

To test this we joined the upper half of one shape to the lower half of another:

![Left: six hybrid shapes with their predicted category, which is that of the upper half every time. Right: networks trained on upright shapes follow the upper half in 95% of hybrids. Those trained with random rotation or at all angles differ from training to training](images/10_halves.png)

The networks trained on upright shapes follow the upper half in [[94% to 96%]] of the hybrids. This is shortcut learning
([Geirhos et al., 2020](https://arxiv.org/abs/2004.07780)): the network uses whatever separates the training images, and stops
there. [Report 3](03_naming_the_shape.md) has more of these shortcuts, among them color.

**Random rotation repairs the angles, not the shortcut.** With half of the training images turned at random, all three
shapes are correct at [[99% to 100%]] at every angle. But on hybrids these networks still follow one half, and which one
differs between trainings. Any end of a turned shape is enough to tell the three apart, so there is still no reason to look at
the whole.

## Three ways to repair it

![For ten weaknesses, the share of centers found and categories correct: as it is, after training on diverse images, after training with augmentation, and with preprocessing and no training](images/10_three_ways_out.png)

### 1. More diverse training images

This works for everything we tried, if you can get such images. It covers what you add, and not much else: trained on thin
outlines *only*, the network also handles thick ones, but finds [[79%]] of the filled shapes and [[14%]] on textures.

### 2. Augmentation

Augmentation changes the training images at random. We change half of them each time. A rotation or a zoom also moves the
center, so the label has to move along.

**It replaces diverse images when the change can be made from the image alone.** New colors, angles and sizes need no
knowledge of what the image shows, and there augmentation comes within [[1 point]] of the real thing. Noise is not the same as a
textured background, but close: it lifts the category on textures from [[64%]] to [[91%]], against [[98%]] with real textures.

Outlines need an augmentation made for them: keep only the edges of the image, and draw them in new colors. It reaches
[[95%]], against [[98%]] with real outlines. Noise, blur and low contrast together reach [[50%]].

**It helps exactly as far as it reaches.** Here the network was trained on warm shapes on cool backgrounds, and tested on
all colors:

![Five networks trained on warm shapes on cool backgrounds, with examples of their training images. Without augmentation, or with mild color jitter, they fail on colors unlike their own. With inverted colors they manage the opposite colors but not those in between. Only random color mixing works everywhere](images/10_color_reach.png)

What counts is the *difference* between the color of the shape and the background, here "more red, less blue". The graphs sort
the test images by how similar their difference is to that one.

- **Color jitter** as it is commonly used (brightness, contrast and saturation up to 40%, hue up to 36 degrees) stays close to
  the original colors. It did not help: [[...]].
- **Inverting the colors** adds the exact opposite, and leaves a gap for everything in between.
- **Shuffling the channels** covers nearly everything. What is left are shapes that are only lighter or darker than their background,
  where it finds [[86%]]: a shuffle never makes one of those from red on blue.
- **Mixing the channels at random** can make any pair of colors, and works everywhere: [[100%]] found, [[99%]] correct.

[Report 3](03_naming_the_shape.md) shows what a random hue does when the color gives away the category.

### 3. Preprocessing: use what you know

We know things about these images that the network was never told. Each takes a few lines of code before the network, and no
training:

| What we know | What the code does |
|---|---|
| The edge of the image is background | Takes whatever differs from it as the object |
| Neighboring pixels of one surface have the same color | Blurs the image first where they disagree |
| What a closed line surrounds belongs to the object | Fills it in |
| The color does not matter | Redraws the object in one color on one background, both known from training |
| Size and place do not matter | Moves the object to the middle at 64 px, and converts the center back |

![Eight images, and what the network gets instead: one orange shape of medium size on blue. Outlines are filled, noise is gone, tiny and huge shapes have the same size. In the last one, a cup has become part of the shape](images/10_cleaned_pictures.png)

With this, the *plain* network finds [[100%]] of outlined, faint, multi-colored, tiny (10 to 20 px) and huge (180 to 240 px) shapes
and predicts [[100%]] of their categories correctly, and [[96%]] in noise and textures. So do the networks trained on one color
scheme or one size. It even helps on plain images: enlarged to 64 px, the smallest shapes go from [[96%]] to [[100%]].

**Knowledge can also be built into the network.** The averaging network of [report 1](01_coordinates_vs_heatmap.md) does not have to
learn what a center is, because its answer is an average of positions. It misses new shapes by [[...]], and finds [[97%]] of thin
outlines. But noise and textures pull at the average, and there it finds [[25%]] and [[8%]].

**Its limit is its assumptions.** We generate these images, so we know their rules exactly. Now put one or two cups next to the
shape. "Whatever differs from the background is the object" is no longer true, and [[30%]] of the shapes are lost, whichever
network comes next. We could write a rule for cups, and then one for everything else that is not a shape. Training with
cups in the images, without a label, takes no rule: [[...]].

## What diversity costs

More diverse images leave fewer of each kind. On plain images, shapes of 20 to 40 px:

| Trained on | Epochs | Center, median | Category correct |
|---|---:|---:|---:|
| Plain | 500 | [[ ]] | [[ ]] |
| Filled and outlined | 500 | [[ ]] | [[ ]] |
| Flat and textured backgrounds | 500 | [[ ]] | [[ ]] |
| Plain, with noise, blur and low contrast added | 500 | [[ ]] | [[ ]] |
| All of these | 500 | [[ ]] | [[ ]] |
| All of these | 1,500 | [[ ]] | [[ ]] |
| Plain | 1,500 | [[ ]] | [[ ]] |

[[text]]

## So, is the answer more data?

| What you know | What to do |
|---|---|
| What changes, and how to undo it | Preprocessing. No training, but every assumption has to hold for every image |
| What changes, but not how to undo it | Augmentation. Check what it can and cannot produce |
| Only that it varies | Diverse training images, with examples of what is *not* an object |

And before any of that: find out what your network goes by. Hybrids, outlines and a tint took minutes, needed no training,
and explained the failures that the scores only counted.

## How sure we are

[[text]]

## Reproduce it

```bash
python -m scripts.image_variations configs/image_variations.yaml --write-configs study --seeds 1 2 3
for f in study/*.yaml; do python -m scripts.run_training --config "$f"; done
```

[[rest]]
