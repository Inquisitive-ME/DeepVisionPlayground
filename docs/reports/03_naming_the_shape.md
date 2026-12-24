# 3. How does a model name a shape, and why are small circles and rectangles so hard?

**Short answer: naming is usually learned long after finding, and small circles and rectangles come last,
because at 20 px only a few corner pixels tell them apart.** Nine out of ten mistakes on small shapes are
a circle and a rectangle swapped. No change to the network that we tried fixed that. More training did:
from about 98% to 99.9% correct on the smallest shapes.

![Left: a square and a circle of 20, 26 and 34 px drawn pixel by pixel; they differ only in the corners, 21 pixels each at 20 px. Right: rectangles covering under 500 pixels are misnamed 16% of the time and circles 11%, falling to almost nothing for larger shapes. Triangles are hardly ever misnamed](images/03_small_shapes_look_alike.png)

## The question

Reports [1](01_coordinates_vs_heatmap.md) and [2](02_how_far_a_model_sees.md) were about *where* a shape
is. A model also has to say *what* it is: a rectangle, a circle or a triangle. In our tests that was
nearly always the last thing standing between a model and a solved task, and always for the smallest
shapes. Why there, and what helps?

"Circles" here includes stretched ones (ellipses), and rectangles include squares. All are turned to a
random angle, 20 to 128 px in size, in any color on any plain background.

## Where comes before what

![Error and names during training for three runs. The error falls below 2 px within about 70 to 115 epochs, while names stay near guessing for the first 100 and pass 99% only after about 200](images/03_where_before_what.png)

The model finds shapes to within 2 px after 70 to 115 epochs. For much of that time it is still guessing
names, and it needs about 200 epochs to get 99% of them right. Most models we have trained show this
order, and so do models with too few training images: the network of [report 9](09_fixed_vs_unlimited_data.md)
needed about 3,000 images to find shapes, and about 10,000 to name them.

**It is not a law, though.** The dense network of [report 1](01_coordinates_vs_heatmap.md), trained our first way,
names 99.9% of the smallest shapes correctly, but its typical miss stays above 2 px at every size, in three trainings
out of three. There, position counted for almost nothing in training. So the order also depends on what a network is graded on.

Where position does count, the order makes sense. Anything that stands out from the background helps to find
a shape. To name it, the network also has to tell which shape it is. What it goes by is still open. It is not simply
the outline: shown only outlines, which it never saw in training, the averaging network of report 1 is typically within
about 1 px of the center, but only guesses the names (33% to 35% right).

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
| Side connections that carry fine detail past the deep layers | 500 | 95.9% to 99.1% | 0.36 to 0.49 px |
| Naming counts five times more in training | 500 | 97.3% to 98.9% | 0.96 to 1.28 px |
| Both of these | 500 | 98.0% to 98.9% | 0.70 to 0.95 px |
| A map twice as fine | 500 | 40% to 63% | 1.16 to 1.45 px |
| **Three times more training** | 1,500 | **99.9% to 100%** | **0.19 to 0.26 px** |
| More training and side connections | 1,500 | 99.8% to 100% | 0.20 to 0.26 px |

- **More training was the only thing that worked,** and it made side connections unnecessary.
- **Making the name count more did not improve the names,** and it more than doubled the position error.
  ([Report 5](05_training_settings.md) saw better names in 10 of 12 comparisons, but with one training each and a
  steady learning rate.)
- **A finer map learned names far more slowly.** After 500 epochs it had barely begun. We have not
  trained it for longer, so we cannot say where it would end up.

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
- After 1,500 epochs only 16 mistakes in 30,000 were left, too few to say much about.

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --width 16 --depth 6 --gpu-data \
    --epochs 500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1
# the variants: --skip, --lambda-class 5, --heatmap-stride 2, --epochs 1500; then --seed 2 and 3

python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261231 \
    --out docs/reports/data/03_naming.json
python -m scripts.naming_errors runs/<each run> --test-seed 20261231 \
    --out docs/reports/data/03_naming_errors.json
python -m scripts.make_report_figures
```
