# 3. How does a model name a shape, and why are small circles and rectangles so hard?

**Short answer: naming is usually learned long after finding, and small circles and rectangles come last,
because at 20 px only a few corner pixels tell them apart.** Nine out of ten mistakes on small shapes are
a circle and a rectangle swapped. No change to the network that we tried fixed that. More training did:
from about 98% to 99.9% correct on the smallest shapes. But a right name does not mean that the network has our idea of a
shape: turn a long ellipse by 45 degrees, and nearly all our networks call it a rectangle.

![Left: a square and a circle of 20, 26 and 34 px drawn pixel by pixel; they differ only in the corners, 21 pixels each at 20 px. Right: rectangles covering under 500 pixels are misnamed 16% of the time and circles 11%, falling to almost nothing for larger shapes. Triangles are hardly ever misnamed](images/03_small_shapes_look_alike.png)

## The question

Reports [1](01_coordinates_vs_heatmap.md) and [2](02_how_far_a_model_sees.md) were about *where* a shape
is. A model also has to say *what* it is: a rectangle, a circle or a triangle. In our tests that was
nearly always the last thing standing between a model and a solved task, and always for the smallest
shapes. Why there, and what helps?

"Circles" here includes stretched ones (ellipses), and rectangles include squares. Rectangles and triangles are
turned to a random angle, ellipses always stand upright. All are 20 to 128 px in size, in any color on any plain background.

## Where comes before what

![Error and names during training for three runs. The error falls below 2 px within about 70 to 115 epochs, while names stay near guessing for the first 100 and pass 99% only after about 200](images/03_where_before_what.png)

The model finds shapes to within 2 px after 70 to 115 epochs. For much of that time it is still guessing
names, and it needs about 200 epochs to get 99% of them right. Most models we have trained show this
order, and so do models with too few training images: with 1,000 different ones, the network of
[report 9](09_fixed_vs_unlimited_data.md) finds new shapes to within 3 to 6 px, but names only about half of them.

**It is not a law, though.** The dense network of [report 1](01_coordinates_vs_heatmap.md), trained our first way,
names 99.9% of the smallest shapes correctly, but its typical miss stays above 2 px at every size, in three trainings
out of three. There, position counted for almost nothing in training. So the order also depends on what a network is
graded on.

Where position does count, the order makes sense. Anything that stands out from the background helps to find
a shape. To name it, the network also has to tell which shape it is. [What it goes by](#what-does-it-go-by) we know only
in part. It is not simply the outline: shown only outlines, which it never saw in training, the averaging network of
report 1 is typically within about 1 px of the center, but only guesses the names (33% to 35% right).

**Learning the second job can disturb the first.** In the larger single network, the position error went
*up* by 25% to 85% while it was learning names, before it recovered.
[Report 7](07_joining_small_models.md) shows a network that avoids this by splitting the two jobs.

## What gets mixed up

We tested three runs of the same network (184,086 parameters) after 500 epochs, on 10,000 shapes of 20 to
40 px each. They made 536 mistakes:

| Mistake | Share |
|---|---:|
| Rectangle called a circle | 49% |
| Circle called a rectangle | 42% |
| Triangle called a rectangle | 7% |
| Anything else | 2% |

**Size decides.** Of the rectangles that cover fewer than 500 pixels, 16% were misnamed. Above 900 pixels it
was under 0.5%. A 20 px square is 400 pixels, and a circle that fits inside it covers 316 of them. The
other 84, in the corners, are all the evidence there is. The map the model draws is four times coarser than
the image, so each of those corners comes down to one or two cells.

**Faint colors are not the problem.** We expected shapes that barely stand out to be harder. They were not:
rectangles were misnamed 2.5% to 3.0% of the time at every level of contrast.

## What we tried

Smallest shapes (20 to 40 px) named correctly, three seeds each. Everything uses the same network size and
a learning rate that shrinks to zero.

| | Epochs | Smallest shapes named correctly | Median error, all sizes |
|---|---:|---:|---:|
| As it is | 500 | 97.5% to 98.9% | 0.38 to 0.54 px |
| Skip connections, which carry fine detail past the deep layers | 500 | 95.9% to 99.1% | 0.36 to 0.49 px |
| Naming counts five times more in training | 500 | 97.3% to 98.9% | 0.96 to 1.28 px |
| Both of these | 500 | 98.0% to 98.9% | 0.70 to 0.95 px |
| A map twice as fine | 500 | 40% to 63% | 1.16 to 1.45 px |
| **Three times more training** | 1,500 | **99.9% to 100%** | **0.19 to 0.26 px** |
| More training and skip connections | 1,500 | 99.8% to 100% | 0.20 to 0.26 px |

- **More training was the only thing that worked,** and it made skip connections unnecessary.
- **Making the name count more did not improve the names,** and it more than doubled the position error.
  ([Report 5](05_training_settings.md) saw better names in 10 of 12 comparisons, but with one training each and a
  steady learning rate.)
- **A finer map learned names far more slowly.** After 500 epochs it had barely begun. We have not
  trained it for longer, so we cannot say where it would end up.

## What does it go by?

One number is enough to name every clean shape: how much of its tightest box does it fill? A triangle fills half, a circle
79%, a rectangle all of it. Did the networks learn that?

We changed shapes step by step and watched the name flip, with the dense, average and map networks of
[report 1](01_coordinates_vs_heatmap.md) and an averaging network trained on much more, outlines and textures included.

![Six graphs of how often a changed shape is called a rectangle, by four networks and by the rule. Rounder corners: the networks give up the rectangle earlier than the rule. Losing its corners: most networks still say rectangle when only a plus is left, the rule says circle. Losing the same length in between: the networks give up later than the rule. A square with a hole: the rule and three networks give up, the one trained on everything does not. A circle with a hole: the dense and the average network say rectangle for small holes, then no longer. From triangle to rectangle: the networks flip early, the rule only at the end](images/03_what_names_a_shape.png)

**They did not.** Between the clean shapes, the first three networks agree with the rule in only 65% of the cases (areas of
a 40 and an 80 px square). Halfway from triangle to rectangle, for example, the rule says circle, and they never do. What
surprised us most, at 80 px:

- **A circle with a hole is a rectangle.** A hole a fifth as wide as the circle is enough for the average network (100%
  of the shapes) and the dense one (90%). With a larger hole, both say triangle. The map changes its mind later and less
  often.
- **A plus is a rectangle.** It is what remains of a square that lost half its outline at the corners. The dense network
  calls 63% of them a rectangle, the map 97%, the average 100%.
- **Whether corners matter depends on the size.** Take away 30% of a square's outline. At 80 px, 80% are still rectangles
  without their corners, and 92% without the middle of their edges. At 40 px it is 15% and 65%.

**A turned ellipse is a rectangle too, and that is our fault.** Our generator turns rectangles and triangles, but
never ellipses. Three times as long as wide and upright, all of them are circles to all four networks. Turned by 45
degrees, 92% to 100% are rectangles. Networks of [report 9](09_fixed_vs_unlimited_data.md) whose training images were
also turned at random call all of them circles. So a network uses any hint in the images, also one we did not know
about. This is known as *shortcut learning* ([Geirhos et al., 2020](https://arxiv.org/abs/2004.07780)).

**Do they look for right angles? We guessed so, and that was wrong.** We made the edge of a circle rougher step by step, at
the same area. With a staircase edge, in steps of 8 px on a circle as large as an 80 px square, the dense, average and map
networks call 65% a rectangle on average. But pointed teeth do the same without a single right angle: 61%, with teeth
that stray as far from the circle as square ones of 8 px. Round bumps of 8 px do much less, 75% are still circles.

**What counts is the size of the teeth in pixels.** Square teeth of 4 to 5 px are enough for the dense and the average
network to stop saying circle half of the time, and about 7 px for the map. That holds for circles as large as a 60 px
square and as an 80 px square. That speaks for a local sign: small, and of a fixed size, however large the shape is.

**It does not work the other way.** A square with round bumps all around has no corner left, but it does not become a
circle. Our twelve networks gave 129,600 answers to bumpy squares, and none was "circle". A smooth edge is not
enough either: the turned ellipse has one, and is called a rectangle. Our reading, not tested, is that "circle" takes an
edge that looks like those of the circles in training all the way around. A few places that look different are enough for
another name.

## When the color gives it away

How strong can such a hint get? We added one on purpose. In most training images, rectangles are reddish, circles greenish and triangles
bluish. The other images have random colors. The averaging network, 1.5 million new images each time, three trainings each, shapes named correctly:

| Training images with random colors | Test: random colors | Every shape in another one's color | The matching colors |
|---:|---:|---:|---:|
| 1% | **43%** | 1% | 100% |
| 5% | 77% (84, 75, 72%) | 35% | 99.9% |
| 10% | 94% | 73% | 99.9% |
| 20% | **99.7%** | 98% | 100% |
| 50% | 100% | 99.9% | 100% |

- **1% of images with random colors is not enough, 20% is.** With 1%, a red circle is a rectangle, every time. The centers stay within 0.2 px, only the name is wrong.
- **You cannot see it on images like those of the training.** There, all of them look perfect.
- **A random hue takes the hint away.** Trained on 100,000 images in which every single color gives the shape away, but with the hue of every image shifted at random,
  the network names 99.9 to 100% correctly. A small shift, a tenth of the color wheel, did not help.

## Why is a hollow circle a triangle?

All our networks call it one. We changed one thing at a time in the training images, three trainings each, and asked about a ring of 96 px with a line of 3 to 12 px:

| Training images | The ring is a |
|---|---|
| as always | triangle, 100% |
| triangles only from 80 to 128 px | triangle, 100% |
| the same, with rounded tips | **rectangle, 100%** |
| 1 in 5 rectangles and triangles hollow, circles never | triangle, 86 to 100% |
| 1 in 5 of all shapes hollow | **circle, 100%** |

**It is the tips of the triangles.** A cell of the last grid sees 31 px, so on a thin line it sees both edges at once. In our images, two edges that are close together and not parallel only
exist at the tip of a triangle. The second and third row differ in nothing but the tips. Small and thin rectangles do not help: the network learns them and the ring stays a triangle,
because the edges of a rectangle are parallel. And the more a straight line is bent, the more often it becomes a triangle.

"Hollow" does not carry over either: in the fourth row, hollow rectangles and triangles are named correctly, hollow circles never.

## What this shows

- **Hard does not mean impossible.** The small shapes looked like a limit of the network. They were just the
  last thing it learned. Even a network of 46,350 parameters gets 99.8% of them right in the end.
- **Look at the mistakes, not only the score.** "98% correct" says little. "It mixes up small squares and
  circles" tells you what to look at, and what to leave alone.
- **Check the simple cure first.** Three design changes took more effort than the longer run that beat them.

## How sure we are

- **What gets mixed up:** very sure. A circle and a rectangle swapped was the most common mistake in 31 of the
  33 runs we tested, and the other two had made only a handful. The effect of size is far larger than the
  spread.
- **That the design changes do not help:** fairly sure for these sizes. After 500 epochs the runs differ by
  up to 3 points between seeds, so a gain of half a point would go unseen.
- **Why finding comes first:** the order is certain for the networks in this report, the reason is our interpretation.
- **What it goes by:** three trainings of each network and 300 shapes per step. They agree well on rounded corners and on
  the way from triangle to rectangle, less on holes and lost corners, as the bands in the graph show. On the turned
  ellipses, the networks of report 9 leave little doubt: with turned images in training 100% are circles, without them
  fewer than 1%, in three trainings each. Those images were also zoomed and recolored.
- **The trainings do not always agree.** One of the three dense networks minds which way a long ellipse leans. Turned by 30
  to 60 degrees, it calls those that fall from left to right a circle (899 of 900), and those that rise a rectangle (895
  of 900). To the other two, nearly all of both are rectangles.
- **Rough edges:** three trainings of each network, 300 shapes per step, and big differences between the designs. With steps
  of 8 px, 98% of the circles are rectangles to the average network, 90% to the dense one, and 8% to the map.
- After 1,500 epochs only 16 mistakes in 30,000 were left, too few to say much about.

- **The color and the hollow circle:** three trainings each, scores in [`data/03_color_shortcut.json`](data/03_color_shortcut.json) and
  [`data/03_hollow_circle.json`](data/03_hollow_circle.json). For lines of 16 px and more, the version with rounded tips gives mixed answers. What we expected before
  each of these experiments is in the [predictions](../predictions.md), numbers 18, 52, 63 and 65 to 67.

## Reproduce it

The color shortcut has its own [tutorial](../../videos/wrong_reason/).

```bash
python -m scripts.run_training --task heatmap --width 16 --depth 6 --gpu-data \
    --epochs 500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1
# the variants: --skip, --lambda-class 5, --heatmap-stride 2, --epochs 1500; then --seed 2 and 3

python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261231 \
    --out docs/reports/data/03_naming.json
python -m scripts.naming_errors runs/<each run> --test-seed 20261231 \
    --out docs/reports/data/03_naming_errors.json

# What does it go by? With the networks of report 1 and the one trained on everything (see report 14):
python -m scripts.what_names_a_shape runs/<each run> --out docs/reports/data/03_what_names_a_shape.json
# Turned ellipses, also with the joined networks of report 9, trained with and without --augment zoom,rotate,color_mix:
python -m scripts.what_names_a_shape runs/<each run> --sides 40 60 \
    --tests turned_ellipse_1 turned_ellipse_1.5 turned_ellipse_2 turned_ellipse_3 \
    --out docs/reports/data/03_turned_ellipses.json
# The same networks, without the plain joined ones, on rough edges, and the dense ones on ellipses that lean one way:
python -m scripts.what_names_a_shape runs/<each run> --sides 40 60 80 \
    --tests circle_steps circle_cogs circle_teeth circle_bumps square_bumps square_bumps_corners \
    --out docs/reports/data/03_rough_edges.json
python -m scripts.what_names_a_shape runs/<each dense run> --sides 60 --tests leaning_ellipse_3 \
    --out docs/reports/data/03_leaning_ellipses.json
python -m scripts.make_report_figures
```
