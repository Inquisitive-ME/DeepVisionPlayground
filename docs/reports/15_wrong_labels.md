# 15. How much do wrong labels hurt?

**Short answer: it depends on whether the mistakes have something in common, not on how large they are.** We moved every single
center by 10 px on average, in random directions, and the network still found the true centers to within half a pixel. We moved every
center by only 8 px, but always to the right, and the network was 8 px off, too. And with a fixed set of images, it learns even random
mistakes by heart, unless you stop in time. A much higher learning rate prevents most of that, too.

![Two graphs. Left: the average miss over 1,500 epochs with 10,000 images whose centers are wrong at random. Against the true centers it falls to under 2 px after about 50 epochs and climbs to 7.7. Against labels that are just as wrong it falls to 10 and climbs to 12.4 to 12.8. With correct labels it stays near zero. Right: shapes named correctly against the number of training images. With 20% wrong labels 48% with 3,000 images, 72% with 10,000, 96% with 30,000 and 99.9% with 100,000](images/15_wrong_labels.png)

## The question

Real labels are never perfect. When is that a problem, how do you notice, and do more images help?

## What was run

The averaging network of [report 1](01_coordinates_vs_heatmap.md), 98,436 parameters, one shape per image, three trainings of 1,500 epochs
with 1,000 images for each case. The images are always correct, only the labels are wrong:

- **Random centers:** every center moved by a random amount, 8 px standard deviation in each direction, so 10 px on average.
- **Shifted centers:** every center moved by the same 8 px to the right.
- **Wrong shapes:** 20% of the images are labeled as one of the other two shapes.

Once with new images all the time, and the two random kinds also with a fixed set of 10,000, where an image always keeps its wrong label.
Everything is scored against the *true* centers and shapes, on 4,000 new images, unless it says otherwise.

## What happened

| Labels | New images all the time | 10,000 fixed images |
|---|---:|---:|
| Correct | 0.09 px, 100% | 0.13 px, 99.2% |
| Every center off at random, 10 px on average | **0.54 px** (0.47 to 0.61) | **7.3 px** (7.25 to 7.31) |
| Every center 8 px to the right | **8.0 px** | not tested |
| 20% of the shapes wrong | 99.7% | 69.9% (68 to 72) |

**Random mistakes cancel out.** The network cannot know which way a label was moved, so the best it can do is the average of all the labels it
could have been, and that is the true center. For the shapes, the best answer is the most common label, and that is still the correct one.

**Mistakes that are always the same do not.** Nothing in the data says that the labels are wrong, so the network learns them.

**A fixed set is learned by heart.** With 10,000 images and random mistakes, the network first gets within 1.5 to 1.7 px of the true centers, after 50 to
64 epochs. Then it starts to fit the single labels, mistakes included, and ends 7.7 px off on these 1,000 images. With 20% wrong shapes it peaks at 83 to 88% and
falls to 68 to 72%.

## Can you see when to stop, without a single correct label?

**If the mistakes are random, yes.** We kept 1,000 images out of the training. Their labels are just as wrong. The miss against those labels never looks good, 10.1 px
at best, because the labels themselves are 10 px off. But it falls and rises at the same time as the miss against the true centers. Stopping at
its lowest point gives 1.7 to 1.9 px, at most 0.15 px worse than the best moment.

**If they are always the same, no.** Scored against labels that are shifted, too, the network with the 8 px mistake is 0.12 px off. That looks
perfect, and it is wrong in every image.

## Does the learning rate matter?

*Added on December 29, 2026.* **Yes, a lot.** Everything above was trained with a learning rate of 0.001. These are the same trainings with 10,000 fixed images and other rates, at the end of
the 1,500 epochs:

| Learning rate | Trainings | Random centers: miss | Random centers: shapes correct | 20% wrong shapes: shapes correct |
|---:|---:|---:|---:|---:|
| 0.001 | 3 | 7.3 px | 92% | 70% |
| 0.003 | 1 | 6.7 px | 95% | 75% |
| 0.01 | 1 | 5.9 px | 96% | 68% |
| **0.03** | 3 | **2.4 px** (2.2 to 2.6) | 96% | **79%** (79.0 to 79.3) |
| 0.1 | 3 and 1 | 1.7 px (1.6 to 1.9) | 64% (45 to 93) | 41% |
| 0.3 | 1 | 3.4 px | 51% | not tested |

At 0.03, the network hardly learns the wrong centers by heart, and it still learns the task. At 0.1 the centers are even better, but the shapes fail.
Stopping in time is still better: at its best moment, the network with 0.03 is 1.2 to 1.4 px off.

**Why?** We expected that large steps keep pushing the single labels away again. That was wrong. When the finished networks of 0.03 go on for another 1,500
epochs at 0.001, they still hardly learn the mistakes by heart. Two things inside them are different, and testing each one alone shows that both are part of the
reason (three trainings each, measured on the 1,000 images of the curves above, where the full network ends 7.7 px off):

- **Most of the last layer is switched off.** 90 to 105 of its 128 channels are never active. At 0.001, all of them are used. A small network with about as many
  channels as the others still use, trained at 0.001 from the start, ends 5.9 px off.
- **The weights are about 12 times as large.** The values are normalized after every convolution, so that doesn't change the answer, but a step of the same size
  changes much less. As they are, the networks end 2.9 px off after the 1,500 epochs at 0.001. With their weights shrunk back first, it's 4.2 px.

The two don't explain everything: the networks with the shrunk weights still learn less by heart than the small one, and we don't know why.

## Do more images help?

Three trainings for each number, 15,000 steps, always the same amount of training, with a learning rate of 0.001:

| Training images | No wrong shapes | 5% | 10% | 20% | 40% |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 84% | 71% | 60% | 48% | 41% |
| 10,000 | 99.7% | 94% | 88% | 72% | 50% |
| 30,000 | 99.9% | 98.9% | 98.3% | 96% | 84% |
| 100,000 | 100% | 99.9% | 99.9% | 99.9% | 96% |

**Against random mistakes, yes.** 100,000 images with 20% wrong labels are as good as 10,000 without a single mistake. Against a mistake that is always
the same, more images with the same mistake cannot help: the network that saw 1.5 million of them is 8 px off.

Here, too, 0.001 isn't always the best rate. We repeated two of these numbers with a rate chosen on separate images: 10,000 images with 40% wrong shapes get 58%
instead of 50% (0.01, nine trainings), and with 5% wrong shapes 96% instead of 94% (0.003, three trainings).

## What you can do

1. **Label a sample again,** and compare. If the differences have nothing in common, they are random, and that can be fine. If they do, such as
   every center too far to the right, fix the labels first.
2. **Look at what the model gets wrong** on a few new images that you label very carefully. If it always misses in the same direction, your labels
   may have taught it that.
3. **Random mistakes:** get more images, or stop early. A validation set with the same kind of mistakes is good enough to see when. If you can't stop early,
   try a higher learning rate, and check that the network still learns every part of the task.

## How sure we are

- Three trainings each, and the gaps are far larger than the spread between them. Some of the other learning rates only have one training, see the table.
- What we expected was [written down before](../predictions.md), numbers 20, 25 and 42. Two limits were missed: random centers with new images cost 0.54 px instead of
  less than 0.5, and 100,000 images with 20% wrong shapes do even better than expected.
- The curve against the wrong labels comes from a second training with the same settings and the same seed.
- One small network, one simple task, and mistakes that do not depend on the image. Real mistakes often do: people miss small or hidden objects more
  often than large ones. That is a systematic mistake, too, and we have not tested it.

## Reproduce it

There is a [tutorial](../../videos/wrong_labels/) with two files to start with. The settings are `center_jitter`, `center_shift` and `wrong_names`, see
[every setting for the images](../../configs/README.md). `train_set_size: 10000` keeps a fixed set, and `lr` is the learning rate.

The scores are in [`data/15_wrong_labels.json`](data/15_wrong_labels.json), the curves in [`data/15_curves.json`](data/15_curves.json), and the
other learning rates in [`data/15_learning_rates.json`](data/15_learning_rates.json).
