# 10. What does it mean to generalize, and is the answer always more data?

> **Draft.** The numbers below are a first look: mostly one training run each, on test images we used while
> exploring. The full set, with three runs each, is still training.

**Short answer: a network generalizes along the lines of what it actually learned, which may not be what you
think it learned.** Ours was trained on filled rectangles, circles and triangles. It finds the middle of
hexagons, cups and stars it has never seen, to within about 1 px. But draw the outline of a rectangle, a shape
it knows perfectly, and it often cannot find or name it. It never learned "shape". It learned "the middle of a
patch of a different color".

**More data is one way out of three, and not always the best.** Showing it the missing variety works.
Changing the pictures at random during training (augmentation) works nearly as well whenever the change can be
made from the picture alone. And knowing something about the problem can work best of all: a few lines of
code that clean up the picture first fixed almost every failure here *without any training*. Until the
pictures broke a rule that the code relied on.

![Nine kinds of test images with the answers of a network trained only on plain filled shapes. It is right on plain images and finds new shapes, but calls outlined rectangles and circles triangles, and loses huge shapes](images/10_changed_images.png)

## The question

"It generalizes" can mean very different things:

1. **New images of the same kind.** The network learned a rule rather than a list of answers.
   [Report 9](09_fixed_vs_unlimited_data.md) is about that, and enough training images take care of it.
2. **Images of a new kind.** New shapes, new colors, noise, blur, sizes it never saw. Unlimited training
   images do not help here, if they are all of the old kind.

This report is about the second. Where does a network break, why there, and what can be done about it?

## What was run

The network is the map model of 184,086 parameters from [report 5](05_training_settings.md), finding and naming
one shape in a 256 px image: 500 epochs of 1,000 new images each. "Plain" means what all our reports use: one filled
shape of 20 to 128 px, at any angle, in any color on any other flat color.

We trained it on 23 kinds of images, some with less variety than plain and some with more, and tested every
one on 23 kinds. An answer counts as **found** if it is within 5 px of the center, and as **named** if the shape's
name is right.

## Where networks break

![Two tables of what each network was trained on against what it was tested on, for finding and for naming. Most rows are dark away from what they were trained on. The rows trained with all variation are light almost everywhere](images/10_trained_on_tested_on.png)

- **Naming breaks long before finding.** Strong noise, blur, textured backgrounds: the plain network still
  finds most shapes, and gives many of them the wrong name.
- **It copes with colors for free.** Plain training images come in all colors, so there is nothing new
  about any color. Train only on warm shapes on cool backgrounds, and it fails on most others.
- **Limits in the training images become limits of the network.** Trained on 40 to 64 px only, it loses the big
  ones. Trained on upright shapes only, it does not know turned ones, as the next graph shows.

### Networks do not know that a turned square is still a square

All our networks handle turned shapes, so it is easy to believe that this comes for free. It does not. They
handle them because the training images were full of them.

![Names by angle. Trained on upright shapes, rectangles are never named correctly between 15 and 70 degrees, and only return near 90, where they stand straight again. Triangles fail around 60 degrees and upside down. With half the training pictures turned at random, all are right at every angle](images/10_turned_shapes.png)

Trained on upright shapes, the network does not name a single rectangle right between 15 and 70 degrees. At 90
degrees it stands straight again, and the names come back. It still *finds* turned shapes, 1 to 2 px off instead of
under 1. Turning half of the training pictures at random fixes it at every angle.

### What did it really learn?

Being able to find a cup but not the outline of a square says a lot about what is going on inside. We tested
that on outlines of every thickness.

![Three graphs. Finding gets worse as the hole gets wider, the same for shapes of all sizes. A faint tint inside the outline brings it back. Naming depends on how much of the shape is filled, and hollow shapes are called triangles](images/10_hollow_shapes.png)

- **Whether it finds a hollow shape depends only on how wide the hole is.** Not on the size of the shape, nor on
  the thickness of the line: the four curves on the left lie on top of each other.
- **A faint tint inside the line fixes it.** We expected a strong outline to be enough of a clue. It is not. But
  color in the inside with a third of the line's color, and large outlines go from almost never found to almost always.
- **Hollow shapes are "triangles".** Nearly every outlined rectangle and circle is called a triangle. That is why
  its score on outlined triangles is a perfect 100%, which means nothing.

  We guessed that it judges shapes by how much of their box they fill: a rectangle all of it, a circle 79%, a
  triangle half. Then a rectangle filled to 79% should be called a circle. It is not: 82% are still called
  rectangles and only 5% circles. So that guess was wrong, and we do not know what it goes by.

So the network looks for a patch that differs from its surroundings, and points at the middle of it. For filled
shapes that is a perfect description of the task, and nothing in the training images could tell it that we meant
something else.

## Three ways out

![For eight weaknesses, how many shapes are found and named as it is, after training on varied images, after training with augmentation, and with knowledge and no training. The last three are nearly always close together at the right](images/10_three_ways_out.png)

### 1. Train on what is missing

This always works, if you can get such images. It also stays narrow: a network trained on thin outlines *only*
finds thick ones, but loses a fifth of the filled shapes and nearly all shapes on textured backgrounds.

### 2. Augmentation: make the variety yourself

Change the training pictures at random, half of them each time. **It replaces the real variety when the change
can be worked out from the picture alone.** New colors, a turn or a zoom need no knowledge of what is in
the picture, so the result is as good as the real thing. (A turn or zoom also moves the center, so the
right answer has to move along.)

Outlines need a special one: keep only the edges in the picture, and draw them in new colors. That works as well
as real outlines. The usual ones (noise, blur, contrast) do nothing for outlines.

**It only helps as far as it reaches.** This is clearest for the network trained on warm shapes on cool backgrounds:

![Five networks trained on warm shapes on cool backgrounds, with example training images. Without augmentation, or with mild color jitter, they fail on colors unlike their own. With inverted colors they manage the opposite colors but not those in between. Only random color mixing works everywhere](images/10_color_reach.png)

The mild color changes that are standard practice did not help at all here. Inverting the colors teaches it the
exact opposite of what it knew, and leaves a hole in between. Shuffling red, green and blue covers nearly
everything, except shapes that are just a lighter or darker version of the background: no shuffle ever
makes one of those. Mixing the channels at random reaches every combination, and fixes it completely.

### 3. Knowledge: fix the picture, not the network

We know things about these pictures that the network was never told. Each can be written down in a few lines of code
that run *before* the network, and need no training:

| What we know | What we do with it |
|---|---|
| The edge of the picture is background | Whatever differs from it is the object |
| Neighboring pixels of one surface have the same color | Where they disagree, smooth the picture first |
| What is inside a closed line belongs to the object | Fill it in |
| Its colors do not matter | Redraw it in two familiar ones |
| A bigger or smaller object is still the same object | Bring it to a familiar size, and undo that in the answer |

![Eight pictures, and what the network is shown instead: one orange shape of medium size on blue. Outlines are filled, noise is gone, tiny and huge shapes have the same size. In the last one a cup has been taken for part of the shape](images/10_cleaned_pictures.png)

With this, the *plain* network finds and names 100% of outlined, faint, multi-colored, tiny (10 to 20 px) and huge
(180 to 240 px) shapes, and 96% to 98% of those in noise and texture. So do the networks trained on only one color
scheme, or only one size. It even helps on ordinary pictures: enlarging the smallest shapes lifts their names from 96% to
100%, which [report 3](03_naming_the_shape.md) could not do by changing the network.

Taken to its end, knowledge does not need a network at all: [report 1](01_coordinates_vs_heatmap.md) has a
hand-written finder that beats every network at locating these shapes.

**It can also be built into the network.** The averaging network from report 1 does not have to learn what a middle
is: its answer *is* an average of positions. On shapes it never saw it is more exact than the map, and it finds
97% of thin outlines against 61% to 70%. But on noise and textures, every bit of background pulls at the average, and it
finds 8% to 25% until the picture is cleaned.

**And here is the catch.** We drew these pictures, so we know their rules exactly. Now put a cup or two next to the
shape, and train a network to ignore them. "Whatever differs from the background is the object" is no longer true:
after cleaning, 30% of the shapes are lost, whichever network comes next. To repair the rule we would have to
write down what a cup is, and then what everything else is that is not a shape. That is what examples are for.

## What variety costs

*(waiting for the full runs)*

## So, is the answer just more data?

Not "more", but "different": a million more plain images would never have taught it outlines. Beyond that, it
depends on what you know:

- **You can write the rule down:** then do. It costs nothing to train, and works on the first try. But
  it is a promise about every picture you will ever get.
- **You know what may change, but not how to undo it:** augmentation. Think through what it can and cannot
  produce, since it helps exactly that far.
- **You cannot describe it:** then you need examples of it. This is where most real photographs are.

## How sure we are

*(waiting for the full runs)*

## Reproduce it

```bash
python -m scripts.image_variations configs/image_variations.yaml --write-configs study --seeds 1 2 3
for f in study/*.yaml; do python -m scripts.run_training --config "$f"; done
```
