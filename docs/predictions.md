# Predictions

What we expected before each experiment, and what came out. An entry is committed before its first result is seen
and is not changed afterwards. The result is added below it in a later commit, also when we were wrong. The history of
this file is the proof. (On December 24, 2026, a person's name was taken out of
several entries. Nothing else in them changed.)

Each entry says what would refute the prediction. "Seed spread" is the difference between the best and the worst of
otherwise identical trainings.

## 1. Rare or thin: why does a network lose a line?

**Written:** December 23, 2026, before the first training started.

**Question.** Lane markings cover well under 1% of a road image. Does a network miss such lines because the class is rare,
or because the lines are thin?

**Test.** One curved line behind the usual shapes, in 256 px images, as a class of its own. One group has the line in every
training image, 26, 10, 3 or 1 px wide. The other always has a 10 px line, in 100, 30, 10 or 5% of the training images.
Two pairs have the same share of pixels: 3 px in every image and 10 px in 30% (1.1%), and 1 px in every image and 10 px
in 10% (0.4%). A network with 192,325 parameters, plain cross-entropy, output at full resolution, 500 epochs of 1,000 new
images. Tested on 1,000 images that all have a line and 1,000 that have none.

**Prediction.** On clean images, thinness costs the score and rarity mostly costs training time:
- Within both pairs, the 10 px line has the higher IoU.
- All 10 px arms end within 3 points of IoU of each other, down to 5% of the images.
- Thin lines lose IoU mostly to their borders: at least 95% of the 3 px line is found within 1 px.

**Refuted if** the two arms of a pair score the same IoU (within 3 points), or if the 10 px line falls by more than 10
points when it gets rare. Then rarity itself is a problem on clean images.

**Next.** The same with noise and faint lines. There I expect rarity to cost score, because "background" becomes the safe
answer when the image leaves doubt.

**Result (December 23, 2026, one training each): refuted.** Rarity costs score on clean images as well.

| | Share of pixels | Line IoU | Found within 1 px |
|---|---:|---:|---:|
| 26 px, every image | 9.7% | 0.963 | 99.4% |
| 10 px, every image | 3.7% | 0.954 | 99.5% |
| 10 px, 30% of the images | 1.1% | 0.923 | 98.7% |
| 3 px, every image | 1.1% | 0.821 | 96.4% |
| 10 px, 10% of the images | 0.4% | 0.871 | 97.2% |
| 1 px, every image | 0.4% | 0.473 | 77.5% |
| 10 px, 5% of the images | 0.2% | 0.806 | 93.3% |

Two of three parts held: in both pairs the 10 px line scores higher, by 10 and by 40 points, and 96% of the 3 px line is
found within 1 px. But the 10 px line loses 15 points when only 5% of the images have one, where I had allowed 3 and set the
limit at 10. So at the same share of pixels being thin costs more, and being rare is not free. Whether time makes up for it
is prediction 15. Two more trainings of each follow.

**Three trainings each (December 26, 2026), clean images and the same with noise.** Line IoU, on average and each one:

| | Clean | With noise |
|---|---:|---:|
| 26 px, every image | 0.965 (0.963, 0.965, 0.966) | 0.958 (0.958, 0.958, 0.959) |
| 10 px, every image | 0.952 (0.954, 0.949, 0.953) | 0.938 (0.935, 0.937, 0.942) |
| 10 px, 30% of the images | 0.916 (0.923, 0.907, 0.919) | 0.911 (0.924, 0.900, 0.908) |
| 3 px, every image | 0.827 (0.821, 0.819, 0.842) | 0.798 (0.792, 0.794, 0.807) |
| 10 px, 10% of the images | 0.871, **0**, 0.877 | 0.864, **0**, 0.868 |
| 1 px, every image | 0.471 (0.473, 0.415, 0.526) | 0.268 (0.238, 0.235, 0.331) |
| 10 px, 5% of the images | 0.806, **0**, 0.827 | 0.775, **0**, 0.837 |

- The first trainings were typical: at the same share of pixels, the thin line stays behind by 9 points (3 px) and 40 (1 px, against the two trainings that worked), and a rare line of 10 px loses 14.
- *A new risk of rare lines:* with the line in 5 or 10% of the images, the second training answers "background" everywhere, for the shapes, too (mean IoU 0.25). It happens in all four of these, but they all start from the same seed, so it may be one unlucky start and not four. With the line in 30% or more, the same seed works.
- *Noise doesn't make being rare worse, different from what I expected:* the step from every image to 5% costs 14 points on clean images and 13 with noise (without the failed trainings). It is the thin line that suffers: 1 px drops from 0.47 to 0.27, and only 49 to 61% of it is found within 1 px.

## 2. Labels taken from the corner of a pixel

**Written:** December 23, 2026, before the first training started.

**Question.** Our loss made labels smaller by taking the corner pixel of each block instead of the middle one. What did
that cost?

**Test.** The same network at a quarter of the resolution, trained once with the old and once with the corrected loss, on
10 px lines in every image.

**Prediction.** The network learns the shift faithfully. With the old loss its lines lie about 1.5 px too far to the right,
with the new one less than 1 px off, and the line's IoU is at least 5 points lower with the old one.

**Refuted if** the difference in IoU is under 2 points.

**Result (December 23, 2026): it held.** Lines are drawn 1.47 px too far to the right with the old loss, and 0.50 px too far
to the left with the new one, because a block of four pixels has no middle one. At full resolution the shift is 0.00 px.
Line IoU is 0.722 with the old loss and 0.799 with the new one. The old network also draws a line in 54% of the images
without one, the new one in 16%; one training each, so that part may be chance.

## 3. Does the hand-written rule still win against a better network?

**Written:** December 23, 2026, while the two networks were training, before any score of theirs was seen.

**Question.** On faint shapes in heavy noise, a repaired rule of about 20 lines beat our network. But the rule had been
improved after it lost, and the network had not. Does a network with as much care win?

**Test.** The same images as before (color difference 8 to 60, noise of 50 levels). One network with four times the
training (6,000 epochs), one with twice the width and three times the training (4,500 epochs). One training each. 300 new
images per case, the same for all.

**Prediction.** Both get closer, and the wider one passes the rule at naming shapes with a color difference of 15 or more.
The rule stays ahead at locating them, because adding up evidence over the right area is close to the best anyone can do
there.

**Refuted if** a network locates shapes of 20 to 40 px with a color difference of 15 to 30 more closely on average than
the rule (2.2 px), or if neither passes the rule at naming.

**Result (December 23, 2026): it held, with two exceptions.** 300 images per case, average miss and names right:

| Size, color difference | Rule | Network as before | Wider, 4,500 epochs | 6,000 epochs |
|---|---:|---:|---:|---:|
| 20-40 px, 8-15 | 32.7 px, 36% | 35.8 px, 37% | 30.7 px, 39% | **29.6 px**, 40% |
| 20-40 px, 15-30 | **2.2 px**, 63% | 3.4 px, 53% | 3.2 px, 65% | 3.2 px, **70%** |
| 20-40 px, 30-60 | **0.54 px**, 89% | 1.25 px, 82% | 0.80 px, 91% | 0.88 px, **95%** |
| 64-96 px, 8-15 | **2.6 px**, 76% | 3.4 px, 65% | 3.0 px, 81% | 3.1 px, 81% |
| 64-96 px, 15-30 | **0.94 px**, 99% | 1.39 px, 97% | 1.15 px, 99% | 1.10 px, 99% |
| 64-96 px, 30-60 | 0.49 px, 99% | 0.64 px, 100% | **0.45 px**, 100% | 0.47 px, 100% |

Both networks got closer, and both name more shapes than the rule. On small shapes with a difference of 15 to 30 the rule is
still ahead by about a pixel. The exceptions: on larger, clearer shapes the networks are now as close as the rule, and on
the smallest, faintest ones they find slightly more (76 to 78% against 75%). One training each, and with 300 images
differences of a few points in the names are not certain. A test with more images follows in the report.

## 4. What does it cost to have one model for everything?

**Written:** December 23, 2026, before the training started.

**Question.** One network trained on noise, textures, hollow shapes and all sizes misses clean shapes by 0.17 px on average
after 9,000 epochs. The network trained on clean images only misses by 0.08 px, but had 1,500 epochs. What is the price
when both get the same training?

**Test.** The clean network again, with 9,000 epochs. One training.

**Prediction.** It improves as well, to 0.05 to 0.06 px. So the price stays at about three times the miss, and longer training
does not buy it back.

**Refuted if** the clean network stays above 0.075 px. Then most of the price was only a lack of training.

**Result:** open.

## 5. Does the network know roads, or just these cars?

**Written:** December 23, 2026, before the first training on real images started.

**Question.** In comma10k, 98.7% of the official test images come from a car that also has images in the usual training set.
Does that make the official score too good?

**Test.** Our small network (192,325 parameters), trained on 6,612 images of 588 cars, scored on the official test images and
on 1,074 images of 117 cars it never saw. Several identical trainings. To separate "unknown car" from "harder images", a
second network also gets 471 other images of those same cars, and equally many fewer of the others.

**Prediction.** Lane markings score 1 to 4 points of IoU lower on the unknown cars, road less than 2 points lower. Most of
that is the images and not the car: knowing the car brings back less than half of it.

**Refuted if** the lane score on unknown cars is not lower by more than the seed spread, or if knowing the car closes more
than half of the gap.

**Result:** open.

## 6. How far does our small network get on real roads?

**Written:** December 23, 2026, a few minutes after the training started, before any score of it was seen. Known at that
time: a trial with 400 images and 500 steps gave 0.75 IoU for road, 0.90 for undrivable, 0.93 for the own car, and nothing
at all for lane markings and movable objects.

**Question.** Does the network from our shape reports learn lane markings with plain cross-entropy, or does it keep
ignoring them?

**Test.** 192,325 parameters, no skip connections, no pretraining. Images at half size, scores enlarged and compared with
the full-size mask. 6,612 training images, 30 passes, one training. Scored on the 754 tuning images, from cars that are
not in training. The test images are not touched.

**Prediction.** The lines do get learned: lane IoU 0.25 to 0.45, road 0.90 or more. What the network draws is mostly real
(at least 70% of it within 2 px of a true lane pixel), and it misses more than it invents: it finds fewer lane pixels than
that share.

**Refuted if** lane IoU stays under 0.15, so that the class is still ignored after 30 passes, or if the network invents
more than it misses.

**What this cannot say.** The zero in the trial looks like the stuck network in report 12, but that had another cause: two
outputs sharing one error. Whether being rare or being thin is to blame here is what prediction 1 tests.

**Result (December 23, 2026): refuted.** Lane IoU is 0.061, far below the 0.15 that I had set as the limit, and road is 0.855
instead of 0.90. Undrivable 0.947, movable 0.535, own car 0.962.

One part held: what the network draws is mostly real (73% within 2 px), and it misses far more than it invents (it finds
10% of the lane pixels). Up to pass 15 it drew practically no lane at all. The class appeared around pass 20, when the
learning rate was already falling, and was still rising at the end. So the class is not hopeless, but this network is no
tool for questions about lanes. Predictions 5, 10 and 11 were written for this network. Prediction 10 is tested as planned.
5 and 11 wait until a small network finds lanes, and get a new entry with that network before they run.

## 7. Rare or thin, when the image leaves doubt

**Written:** December 23, 2026, before the first training started and before any score of experiment 1 was seen.

**Question.** On clean images I expect rarity to cost little (prediction 1). What if the image is noisy, so that a pixel can
look like line and background at once?

**Test.** The seven arms of experiment 1, with noise of 50 levels in training and test. Three trainings each.

**Prediction.** Now rarity costs score, because "background" is the safe answer in doubt. The 10 px line in 5% of the
images ends at least 10 points of IoU below the one in every image, and it loses found pixels rather than inventing more:
the found share falls further than the real share. Being thin still costs more than being rare: in both pairs the 10 px
line has the higher IoU.

**Refuted if** the 10 px line in 5% of the images stays within 5 points of the one in every image.

**Result:** open.

## 8. How coarse may the output be, for lines of a given width?

**Written:** December 23, 2026, before the first training started.

**Test.** Lines of 3 and 10 px in every image, output at full, half and quarter resolution, with the corrected loss of
experiment 2. Three trainings each. Coarse answers are enlarged as blocks before they are scored.

**Prediction.** Half resolution costs the 10 px line less than 5 points of IoU and the 3 px line more than 10. At a quarter
the 3 px line falls below 0.5. The lines are still found: at half resolution at least 90% of the 3 px line lies within 2 px
of a drawn pixel.

**Refuted if** the 3 px line loses less than 5 points at half resolution. Then output size is not what limits thin lines.

**Result (December 26, 2026), three trainings each,** line IoU:

| | Full resolution | Half | Quarter |
|---|---:|---:|---:|
| 10 px | 0.952 | 0.874 (0.874, 0.876, 0.872) | 0.800 (0.799, 0.799, 0.802) |
| 3 px | 0.827 | 0.639 (0.634, 0.655, 0.628) | 0.464 (0.466, 0.457, 0.468) |

Three of four parts held: the 3 px line loses 19 points at half resolution (more than 10 expected) and falls below 0.5 at a quarter, but it is still found: 95 to 98% of it lies within 1 px of a drawn pixel at half resolution, and 80 to 81% at a quarter. The 10 px line loses 8 points at half resolution, where I had expected less than 5.
So a coarser output costs the borders first. At half resolution, the line itself isn't lost.

## 9. Real roads: does the small network need more parameters, or more detail?

**Written:** December 23, 2026, before these trainings started and before the final score of experiment 6 was seen.

**Test.** Three changes to the network of experiment 6, one training each, all scored on the tuning images:
- *Skips:* half-size images, output at half of that, fine detail passed from the encoder to the decoder. 193,061 parameters.
- *Full size:* the same, but fed full-size images, so that it answers at half size.
- *Wider:* no other change, twice the width. 766,597 parameters.

**Prediction.** Detail helps lanes more than parameters do. Against the network of experiment 6, skips gain at least 5
points of lane IoU although a perfect answer at that size could only reach 86, full size at least 10, and four times the
parameters less than 5. Full size pays for it: the network then sees only half as much of the scene around each pixel, and
road gets worse by at least a point.

**Refuted if** the wider network gains more on lanes than the one with skips.

**Result, first part (December 23, 2026): skips.** Lane IoU goes from 0.061 to **0.537**, with 193,061 instead of 192,325
parameters and a coarser output. I had expected at least 5 points more, and it is 48. The network finds 75% of the lane
pixels within 2 px (before: 10%), and 90% of what it draws is real (73%). Road goes from 0.855 to 0.882, movable from
0.535 to 0.595. It has 0.37 on lanes after 3 epochs, where the network without skips had drawn nothing for 15. Full size
and the wider network are still open.

## 10. Real roads: what does it bring to count lane pixels ten times?

**Written:** December 23, 2026, before the training started.

**Test.** The network of experiment 6 with the error on lane pixels weighted ten times. One training.

**Prediction.** It draws thicker rather than better. Within 2 px, it finds at least 10 points more of the lane pixels, and
at least 10 points less of what it draws is real. Lane IoU changes by less than 3 points.

**Refuted if** lane IoU rises by more than 3 points.

**Result (December 23, 2026): refuted.** Lane IoU rises from 0.061 to 0.308, not by less than 3 points. The other two parts
held, and by far more than I had said: it finds 84% of the lane pixels within 2 px instead of 10%, and only 54% of what it
draws is real, instead of 73%. So it does draw thicker, but for a class that was almost ignored, that is still a large
gain. Skips gained more, without inventing more.

## 11. What did human correction of a network's drafts bring?

**Written:** December 23, 2026, before the trainings started.

**Question.** comma10k's masks were drafted by comma's own network and then corrected by people. The drafts agree with today's
masks at 0.72 IoU on lanes and 0.93 on road.

**Test.** The network of experiment 6 trained on the drafts of the same 6,612 images, and scored on today's masks of the
tuning images. Two trainings against two on today's masks.

**Prediction.** Trained on the drafts, it scores 5 to 15 points lower on lanes and less than 2 points lower on road.

**Refuted if** the lane scores of the two pairs overlap.

**What this cannot say.** Few people start from a network's drafts, so this is not what cleaning up a normal dataset brings.

**Result:** open.

## 12. Real roads: is the lane class only slow?

**Written:** December 23, 2026, after experiment 6, before this training started.

**Question.** In experiment 6 lane markings appeared only after 15 to 20 of 30 passes and were still improving at the end.
Does the same network learn them if it gets more time?

**Test.** The same network and data with 100 passes instead of 30. One training.

**Prediction.** Time helps, but does not solve it: lane IoU between 0.15 and 0.35.

**Refuted if** it stays below 0.12, or if it goes above 0.35. In the first case time is not the problem, in the second it was
the whole problem.

**Result (December 23, 2026): held.** Lane IoU is 0.284 after 100 epochs, against 0.061 after 30. It finds 43% of the lane
pixels within 2 px, and 83% of what it draws is real. Road stays the same (0.863 against 0.855).

More time would not have closed the gap to the network with skips. Lanes appear at epoch 15, nine tenths of the final score is
there at epoch 46, and the last ten epochs add 0.001, though by then the learning rate has shrunk to almost nothing. The
network with skips has 0.37 after 3 epochs and 0.537 after 30. So part of the jump reported in experiment 9 was time: of the
0.48 between the two networks after 30 epochs, 0.25 is left when the one without skips gets more than three times as long.
One training each.

## 13. What did human correction of a network's drafts bring? (replaces 11)

**Written:** December 23, 2026, before these trainings started.

**Why a new entry.** Prediction 11 was made for a network that finds almost no lanes. This is the same question for the
network with skips from experiment 9, which reaches 0.537 on lanes.

**Test.** Three trainings on the network's first drafts and three on today's masks, of the same 6,612 images. Scored on
today's masks of the tuning images.

**Prediction.** Trained on the drafts, it scores 5 to 12 points lower on lanes and less than 2 points lower on road.

**Refuted if** the lane scores of the two groups overlap, or if the difference is above 20 points.

**Result:** open.

## 14. Real roads: what still helps once the network has skips?

**Written:** December 23, 2026, before these trainings started.

**Test.** The network with skips and one change each, one training each: lane pixels counted ten times, twice the width
(766,000 parameters), and 100 epochs instead of 30.

**Prediction.**
- Weight: finds at least 8 points more within 2 px, but lane IoU *falls* by at least 3 points, because now it mostly draws
  thicker.
- Width: 3 to 7 points more lane IoU.
- Epochs: 2 to 5 points more.

**Refuted if** the weight raises lane IoU, or if none of the other two gains at least 2 points.

**Result:** open.

## 15. Is a rare line only a matter of time?

**Written:** December 23, 2026, after the first results of experiment 1, before these trainings started.

**Test.** The 10 px line in 5% and in every image again, with 2,000 epochs instead of 500. One training each.

**Prediction.** Most of the loss was time: the rare line rises from 0.81 to at least 0.90, and ends within 6 points of the one
in every image.

**Refuted if** it stays below 0.87.

**Result:** open.

# Back to the shapes

The first road results came before some basic questions about shapes were answered. A review of all reports on December 23,
2026 found the gaps below. Networks: *dense* is report 1's network with dense layers, *vote* its averaging network, *map*
the network that draws a small map with a peak. Three trainings per arm unless noted.

## 16. What does a network get for free?

**Written:** December 23, 2026, before the new trainings started. Already known, from one training each: with shapes only in
the left half, the smallest shapes in the right half are missed by 96 px (dense), 4.9 px (map) and 0.12 px (vote).

**Question.** A network is trained on part of what can happen. Where does it still work, and does that depend on its design?

**Test.** Dense, vote and map, trained with (a) shapes only in the left half, (b) only small shapes, 20 to 64 px, (c) only
upright shapes. Tested on the other half, on shapes of 96 to 128 px, and on turned ones.

**Prediction.** (a) The one training each repeats: dense is off by more than 40 px on the unseen half at every size, the vote
by less than 0.3. (b) On large shapes the vote stays under 3 px, the map and the dense network are off by more than 10. (c)
All three still find turned shapes within 2 px on average, but name fewer than half of the turned rectangles.

**Refuted if** the dense network gets under 10 px on the unseen half in any training, or if the order of the three designs
differs between trainings.

**Result (December 24, 2026): mixed, not refuted.** Average miss in px by size, 20 to 128 px, three trainings each:

| Trained on, tested on | Dense | Map | Vote |
|---|---:|---:|---:|
| Left half, right half | 55 / 36 / 24 / 16 | 4.1 / 2.1 / 1.1 / 0.6 | 0.19 / 0.08 / 0.06 / 0.06 |
| Left half, right 30% | 88 / 71 / 51 / 42 | 6.3 / 4.0 / 1.9 / 1.0 | 0.19 / 0.09 / 0.07 / 0.08 |
| 20 to 64 px, 96 to 128 px | **0.85** | 39.6 | 4.7 |
| Upright shapes, turned ones | 0.24 to 0.37 | 0.36 to 0.84 | 0.15 to 0.24 |

- *Half of the image:* the order held in every training, and so did the vote, with at most 0.2 px. The dense network is off by more than 40 px
  only near the right edge, not in the whole right half at every size, as I had said.
- *Large shapes:* wrong about the dense network and the vote. The dense network, which cannot move what it learned to
  another place, carries it over to larger shapes best of all. The vote is 4.7 px off, not under 3. The map held.
- *Turned shapes:* held. All find them within 1 px, and name 34 to 40% of the turned rectangles correctly.
- So no design gets everything for free. What carries over depends on what changes.

## 17. What do skip connections do?

**Written:** December 23, 2026, before the trainings started. Already known: on real roads they took lane markings from 0.061
to 0.537 IoU (experiment 9). Without them, the same kind of network gets 0.82 on drawn 3 px lines, so thin alone does not
explain it.

**Test.** Lines of 1, 3 and 10 px in every image, output at half resolution, with and without skips. The 3 px line also in
heavy noise.

**Prediction.** Skips are worth more the thinner the line is: less than 3 points of line IoU at 10 px, at least 5 at 3 px, at
least 10 at 1 px. In noise they are worth less than on clean images, because fine detail then carries the noise along. And
they make learning faster: with skips the network reaches nine tenths of its final line IoU in less than half the epochs.

**Refuted if** the gain does not grow from 10 to 3 to 1 px.

**Result (December 24, 2026): held, one number just missed.** Line IoU, mean of three trainings:

| Line | Without skips | With skips | Gain | Nine tenths of the end at epoch |
|---|---:|---:|---:|---:|
| 1 px | 0.192 | 0.317 | +12.5 points | 351 and 91 |
| 3 px | 0.639 | 0.688 | +4.9 | 142 and 43 |
| 10 px | 0.874 | 0.890 | +1.6 | 52 and 19 |
| 3 px, heavy noise | 0.623 | 0.665 | +4.2 | 154 and 72 |

I had said at least 5 points at 3 px. The rest held: the thinner the line, the larger the gain, a little less in noise, and less
than half the epochs everywhere. Not predicted: with one of the three seeds, none of the four networks without skips learned
circles and triangles (IoU 0). With skips, all twelve did. The four share a seed, so this may be one accident and not four.

## 18. Does the network look at the shape, or at the color?

**Written:** December 23, 2026, before the trainings started.

**Test.** The vote network. In 90, 99, 99.9 or 100% of the training images the color gives the name away: reddish rectangles,
greenish circles, bluish triangles. The other images have random colors. 1,500 epochs of 1,000 new images. Tested with
matching colors, with random colors, and with swapped colors, where every shape has another one's color.

**Prediction.** What counts is not the share but the number of images without the hint. Report 9 found that 5,000 different
images are too few to learn the names and 10,000 are enough. At 99% the network sees 15,000 without the hint, at 99.9% only
1,500. So:
- 100%: at most 45% right with random colors, at most 5% with swapped ones.
- 99.9%: under 70% with random colors, under 20% with swapped ones.
- 99%: at least 95% with random colors, at least 80% with swapped ones.
- 90%: at least 99% and at least 95%.
With matching colors all of them look perfect.

**Refuted if** 99.9% reaches 90% with random colors, or 99% stays under 80%.

**Result (December 24, 2026): refuted at 99%, as the criterion says.** Names right, mean of three trainings, in %:

| Hint in | Same colors | Random colors | Swapped colors |
|---:|---:|---:|---:|
| 90% | 99.9 | 94.1 | 72.6 |
| 99% | 100.0 | **43.0** | **1.1** |
| 99.9% | 100.0 | 34.4 | 0.1 |
| 100% | 100.0 | 33.4 | 0.0 |

The predictions for 99.9 and 100% held. For 99% I had said at least 95 and 80%, for 90% at least 99 and 95%. 15,000 images without
the hint are far from enough, and even 150,000 leave a gap. Experiment 24 shows what closes it. The trainings agree within 2 points,
except for swapped colors at 90% (70 to 78%).

## 19. Can the network learn by itself how much the center should count?

**Written:** December 23, 2026, before the trainings started.

**Question.** In report 12 we choose by hand how much the position counts against the name. Kendall et al. (2018) let the
network learn it, with one number per output.

**Test.** The stuck network (dense, squared error, 3.2 px off on average) with learned weights.

**Prediction.** It comes unstuck: less than 1 px off on average, and at least 97% of the smallest shapes named correctly. The
position ends up counting more than 500 times as much as it did, more than the 64 times we found best by hand.

**Refuted if** it stays above 2 px, or names fewer than 90% of the smallest shapes.

**Result (December 24, 2026): failed, but not refuted.** It comes partly unstuck: 1.8, 1.5 and 1.6 px off in three trainings, against 2.8 to 3.5
with fixed weights, and all names are right. I had said less than 1 px. The position ends up counting 5, 13 and 11 times as much,
not more than 500 times. Choosing the weight by looking at both errors does better: 1.1 px at 64 times (report 12).

## 20. How much do wrong labels hurt?

**Written:** December 23, 2026, before the trainings started.

**Test.** The vote network. Three kinds of wrong labels, on right images: every center off by a random amount (8 px standard
deviation in each direction, so about 10 px), every center off by the same 8 px to the right, and 20% of the names wrong.
With endless new images, and the two random kinds also with a fixed set of 10,000 images, where the same image always has the
same wrong label.

**Prediction.**
- Endless images, random centers: the errors cancel out. The network misses by less than 0.5 px, twenty times less than its
  labels.
- The same 8 px everywhere: it learns the mistake and is 8 px off.
- Endless images, 20% wrong names: at least 99% right, because the right name is still the most common one.
- 10,000 images: random errors no longer cancel out. More than 1 px off, and at least 3 points fewer names than with right
  labels.

**Refuted if** random center errors cost more than 1 px with endless images, or less than 0.3 px with 10,000.

**Result (December 24, 2026): held, one number just missed.** Mean over all sizes, three trainings each:

| Labels | Endless images | 10,000 images |
|---|---:|---:|
| Right | 0.09 px, 100.0% of the names | 0.13 px, 99.2% |
| Every center off at random, 10 px on average | **0.54 px** (0.47 to 0.61) | **7.3 px** (7.25 to 7.31) |
| Every center 8 px to the right | **8.0 px** | not tested |
| 20% of the names wrong | 99.7% | 69.9% (68 to 72) |

I had said less than 0.5 px for random centers with endless images. The rest held.

## 21. What does the network name a shape by?

**Written:** December 23, 2026, 21:31 CST, before anything beyond the pilot was computed.

**Already known from the pilot** (seed 1 only, 40 shapes per step, vote and map network). Between a circle and a square, the
answer flips to "rectangle" only when the corners are nearly complete: where the shape fills 93 to 97% of its box, which is
a corner radius of about 40 to 60% of half the side. Shown 300 outlines, thick or thin, the dense and the vote network
called every one a triangle, the map most of them. A graph for report 10 already says that hollow shapes are called
triangles. Erased corners, erased edges, growing holes and triangle to rectangle have not been tried.

**Question.** A rule with one number names every clean shape: how much of its tightest box does it fill? A triangle fills half,
a circle 79%, a rectangle all of it. Did the networks learn just that?

**Test.** The dense, vote and map network of report 1 and the vote network trained on everything, three trainings each. Shapes
with the area of a square of 20, 40 or 80 px, 300 per step, with the same places, angles and colors in every step.
- *Rounded:* square to circle, corner radius 0 to 100% of half the side.
- *Hole:* a square, a circle and a triangle, with a hole of the same form, 0 to 90% as wide as the shape.
- *Erased:* a square that loses a patch at each corner, or a patch in the middle of each edge. Both cost the same area and the
  same length of outline, 0 to 50% of it, so the rule cannot tell them apart.
- *Triangle to rectangle:* a triangle whose top gets wider, 0 to 100% of its base.
The control is the rule itself, with its limits halfway: below 64% triangle, below 89% circle, else rectangle.

**Prediction.** For dense, vote and map, averaged over three trainings, at 40 and 80 px:
- *Rounded:* they flip at a corner radius between 40 and 60%, before the rule, which flips at 71%. At 80 px the change from
  90% to 10% "rectangle" takes less than 30 points of radius. At 20 px it takes at least 1.5 times as long as at 80.
- *Hole:* the rule calls a square with a growing hole first a circle (hole of 33 to 60%), then a triangle. The networks skip
  the circle: at no hole size do they call more than 40% of the squares a circle. The network trained on everything names at
  least 95% correctly at every hole size.
- *Erased:* with 30% of the outline gone, fewer than 50% are still called a rectangle if it went at the corners, and more
  than 80% if it went at the edges.
- *Triangle to rectangle:* the rule says "circle" for tops of 29 to 79%. The networks say it for fewer than 10% of the shapes
  at every step, and flip from triangle to rectangle at a top of 20 to 50%.

**Refuted if** erased corners and erased edges differ by less than 20 points in two of the three networks, or if the networks
give the rule's name for more than 90% of the shapes in the steps between the clean ones. Then filling the box explains
them well enough. I am least sure about the holes.

**Result (December 23, 2026): mostly held.** The networks do not go by how much of its box a shape fills: between the clean
shapes they agree with that rule in only 65% of the cases.
- *Rounded:* held at 40 px (they flip at a radius of 47% on average), just missed at 80 px (39%).
- *Hole:* held, the part I was least sure of. A square with a hole is never called a circle but goes straight to "triangle". And
  a circle with a hole of 20% of its width is called a *rectangle* by the dense network (90%) and the vote (100%) at 80 px.
- *Erased:* failed. At 40 px the corners matter much more than the edges (15% against 65% still called rectangle), but at 80 px
  hardly (80% against 92%). A plus sign is still a "rectangle" for the vote and the map there.
- *Triangle to rectangle:* held.
It is not refuted by the letter, but at 80 px alone it would be. The criterion should have named the size.

## 22. Is the network's confidence worth anything?

**Written:** December 23, 2026, 21:31 CST, before any confidence was computed.

**Already known.** Only names, no confidences: on noise it never saw, the dense network names 32 to 52% correctly (25 levels),
the vote network 82 to 100%, the map 86 to 100%. All outlines are called triangles, see 21.

**Question.** A network gives each name a share, and the shares add up to 100%. When it says 90%, is it right 90% of the
time? And does the share drop when it sees something it does not know?

**Test.** The same twelve networks. Normal shapes in four size groups, clean and with noise of 10, 25 and 50 levels, 1,000 images
each. Then things that are none of the three: hexagons, cups, outlines, images of random pixels, and empty images. For each
network I set the threshold that 95% of its clean normal shapes pass, and count what else passes. For the map network the
same with the height of its peak.

**Prediction.**
- *Clean shapes:* mean confidence above 99%, and that is about right.
- *Noise it never saw:* too sure. With 25 levels, the dense network is on average at least 80% sure and right less than 50% of
  the time. Of its answers with at least 90% confidence, fewer than 60% are right. The vote and the map network are also too
  sure at 50 levels, by at least 10 points.
- *Trained on everything:* its confidence is off by less than 3 points at every noise level.
- *Unknown things:* the threshold lets more than half of the hexagons and more than half of the outlines through, for dense,
  vote and map. Training on everything does not help with hexagons.
- *Peak of the map:* it says whether something is there, not whether it is known. At the threshold that 95% of normal shapes
  pass, fewer than 10% of empty images and of random pixels pass, but more than 80% of the hexagons.

**Refuted if** the threshold on the confidence stops more than 90% of the hexagons and of the outlines in any of the four
networks. Then the share does tell known from unknown.

**Result (December 23, 2026): mixed, not refuted.**
- *Clean shapes:* held, except that the dense network is 98.6% sure and not above 99%.
- *Noise it never saw:* held for the dense network and the vote. At 25 levels the dense network is 99% sure and 37% right, and it
  gets surer as the noise grows. The map is too sure by 7.6 points at 50 levels, where I had said at least 10.
- *Trained on everything:* held, within 3 points everywhere.
- *Unknown things:* outlines pass (59 to 99%), but only 19 to 41% of the hexagons do, not more than half.
- *Peak of the map:* 94% of the hexagons pass and 6% of random pixels, as predicted, but 16% of empty images instead of
  under 10%.

## 23. Is a turned ellipse still a circle?

**Written:** December 23, 2026, 22:17 CST, before any turned ellipse was shown to a network.

**Question.** The generator turns rectangles and triangles, but never ellipses. So "circle" has only been seen upright. Did the
networks learn a round form, or a round form that stands straight?

**Test.** Ellipses with the area of a 40 or 60 px square, 1, 1.5, 2 and 3 times as long as wide, all inside the training
sizes. Upright, and turned by 15, 30 and 45 degrees, to the left or right, with the long side near horizontal or near vertical
equally often (so 60 and 75 degrees are covered by 30 and 15). 300 per step, the twelve networks of 21, three trainings each. The
rule "how much of its tightest box does it fill" calls all of them circles.

**Prediction.** Upright, at least 97% are called a circle. Up to a ratio of 1.5, at least 90% at every angle. At a ratio of 3 and
45 degrees fewer than half, for dense, average and map alike, and most of the others are called a rectangle. Training on
everything does not help, because its ellipses were not turned either.

**Refuted if** more than 80% of the ellipses with a ratio of 3 turned by 45 degrees are still called a circle in two of the
three networks.

**Result (December 23, 2026): held, with one miss.** Upright, 100% are called a circle. At a ratio of 3 and 45 degrees the
networks call 92 to 100% of them a *rectangle*, the one trained on everything included, and 0 to 8% a circle. At a ratio of
1.5 the map has 88% at one size, where I had said at least 90% everywhere. A second check with separately written drawing code
gave the same: 99 to 100% "rectangle".

**Addition, December 23, 2026, 22:23 CST,** after the twelve networks above were scored and before the ones below were. Is the generator the
reason? Report 9 has six networks of one design (joined, 500 epochs, 10,000 images or endless new ones). Three were trained on
images that were also turned at random, ellipses included, three were not. Prediction: at a ratio of 3 and 45 degrees, the
turned training gives at least 90% "circle", the other less than 20%. Refuted if the two groups overlap.

**Result of the addition:** held. With turned training images 100% are circles, without them 0.06%, three trainings each. So
the generator had taught every network that a slanted shape is not a circle. Nobody had noticed, because the test images came
from the same generator.

## 24. A shortcut in the training data: does the share of honest examples count, or their number?

**Written:** December 23, 2026, after the first training of each arm of experiment 18, before these trainings started. Known by
then (one training each, names right with random colors): 92.5% if the color gives the name away in 90% of the images,
40% at 99%, 32% at 99.9% and 31% at 100%, where 33% is guessing. So prediction 18 will fail at 99%: 15,000 images without
the hint were not enough. Both the 90% and the 99% network were still getting better when training ended.

**Question.** What gets a network off the shortcut: a large enough share of images where it does not work, or simply enough of
them?

**Test.** Three trainings that all see 150,000 images without the hint: 90% for 1,500 epochs (from experiment 18), 95% for
3,000 epochs and 98% for 7,500 epochs. And 95% for 1,500 epochs, which sees half as many. One training each.

**Prediction.** The number counts. The three with 150,000 end within 6 points of each other with random colors, and 95% for
1,500 epochs ends at least 8 points below them.

**Refuted if** 98% for 7,500 epochs ends more than 15 points below 90% for 1,500. Then the share matters by itself.

**Result (December 24, 2026): held.** Names right on 4,000 new images, one training each:

| Hint in | Epochs | Images without the hint | Same colors | Random colors | Swapped colors |
|---:|---:|---:|---:|---:|---:|
| 99% | 1,500 | 15,000 | 100.0% | 42.7% | 1.1% |
| 95% | 1,500 | 75,000 | 99.8% | 84.4% | 45.0% |
| 90% | 1,500 | 150,000 | 99.8% | 93.7% | 69.5% |
| 95% | 3,000 | 150,000 | 100.0% | 98.3% | 88.0% |
| 98% | 7,500 | 150,000 | 100.0% | 99.2% | 94.5% |

The three with 150,000 are within 5.5 points of each other, and 75,000 ends 9 points below the lowest of them. If anything, the
rarer the images without the hint, the better the network with the same number of them, because it also trains longer. With
the same colors, all five look perfect.

## 25. Can you stop before the wrong labels are learned?

**Written:** December 23, 2026, after the first training of each arm of experiment 20, before repeats two and three were scored.
Known by then (one training each): with 10,000 images and randomly wrong centers, the network is 1.7 px off after 53 epochs
and 7.7 px off after 1,500. With 20% wrong names it peaks at 85% right after 346 epochs and ends at 70%. With right labels
it only gets better.

**Question.** Networks seem to learn what the labels have in common first, and their mistakes afterwards. Is that reliable
enough to use, and can you see the right moment without right labels?

**Test.** Repeats two and three of experiment 20, and for all three trainings the score on 1,000 other images whose labels are
wrong in the same way, after every epoch.

**Prediction.** In all three trainings the center is best before epoch 150, and at least three times closer to the truth than at
the end. The wrong labels of the other images show the moment as well: stopping where the miss *against those wrong labels* is
smallest costs less than 0.5 px compared with the best epoch.

**Refuted if** the best epoch lies after 500 in any training, or if the wrong labels point to an epoch that is more than 1 px
worse.

**Result (December 24, 2026): held.** Averages over ten epochs, three trainings:

| Training | Best epoch, miss there | Epoch the wrong labels point to, miss there | At the end |
|---:|---:|---:|---:|
| 1 | 53, 1.72 px | 46, 1.86 px | 7.71 px |
| 2 | 64, 1.73 px | 68, 1.79 px | 7.67 px |
| 3 | 50, 1.54 px | 36, 1.68 px | 7.70 px |

The end is 4.4 to 5 times as far off as the best epoch. Stopping where the miss against the wrong labels of 1,000 other images is
smallest costs 0.06 to 0.15 px. That miss itself looks harmless, 10.1 px at its best and 12.4 to 12.8 at the end, because the labels
themselves are 10 px off. That curve is flat around its lowest point, so the exact epoch depends on the smoothing (with a centered
average over 9 epochs: 64, 62 and 42), but the miss there stays at 1.6 to 1.9 px either way. The score against the wrong labels comes from a second training with the same settings and the same seed.
This is for mistakes that are random. If they all go the same way, the wrong labels would point to the wrong place.

## 26. How many examples does it take to close a hole in the data?

**Written:** December 23, 2026, before these trainings started. Known: no training image had a turned ellipse, and every network
calls long turned ellipses a rectangle (experiment 23). Trained with random turning of all shapes, networks get them right. In
experiment 18, honest images in 1% of the training were not enough to get a network off a color hint (one training so far).

**Test.** The vote network with 0.1, 1, 10 or 100% of the ellipses turned at random. In 1,500 epochs that is about 500, 5,000,
50,000 or 500,000 turned ellipses. Three trainings each. Tested on the ellipses of experiment 23 (ratio 3, 45 degrees) and on the
normal test images.

**Prediction.** A hole closes faster than a hint is dropped, because the network has to look at the form anyway. 1% is enough
for at least 90% "circle", 0.1% gives between 20 and 80%, and 10 and 100% at least 99%. The normal test images show no
difference: at least 99.5% of the names right everywhere.

**Refuted if** 1% stays below 50%.

**Result (December 24, 2026): the main point held, two numbers did not.** Long ellipses turned by 45 degrees that are called a circle,
three trainings each:

| Ellipses turned in training | About how many | Called a circle | The three trainings |
|---:|---:|---:|---|
| none | 0 | 0% | 0, 0, 0 |
| 0.1% | 500 | 3% | 9, 0, 0 |
| 1% | 5,000 | 88% | 97, 93, 73 |
| 10% | 50,000 | **100%** | 100, 100, 100 |
| 100% | 500,000 | **100%** | 100, 100, 100 |

I had said at least 90% for 1%, and 20 to 80% for 0.1%. The rest held: on the normal test images all of them name at least 99.9%
correctly, so those images show neither the hole nor the repair. Turned at random and with any proportions, 98.3% of the ellipses
were right even without a single turned one in training, because few of them are that long. The average hides the hole.

## 27. Is it the window, or does the normalization help?

**Written:** December 23, 2026, before these trainings started. Known: in report 2 the error jumps when shapes outgrow the window.
But the normalization layers average over the whole image, so a cell does learn something about places it cannot see. Without
them the vote is 1.5 px off (one training), which could also mean that it is just harder to train.

**Test.** A normalization that treats every position by itself keeps the help in training and closes the leak. The map of
report 2 with 3, 4 and 6 layers and its settings, with normal, position-by-position and no normalization. The vote network
(1,500 epochs) with the last two. Three trainings each.

**Prediction.**
- *Map with 3 layers:* without the leak, the largest shapes get worse, from about 31 to at least 38 px, and at least 15 points
  fewer of them are named correctly. The smallest shapes, which fit the window, stay within 1 px of the normal network.
- *Map with 6 layers:* no difference above 0.5 px at any size.
- *Vote:* position by position it stays below 0.3 px on average at every size. Without normalization it is above 1 px again.
  So the vote needs help in training, not a view of the whole image, and report 1 has to say so.

**Refuted if** the vote with position-by-position normalization is more than 1 px off at any size, or if the map with 3 layers
gets no worse on the largest shapes.

**Result (December 24, 2026): refuted. The averages over the whole image do help, and not only in training.** Three trainings each,
1,000 new images per size group. Average miss on the smallest and on the largest shapes, and names right over all sizes:

| Network | Normalization | Smallest | Largest | Names right |
|---|---|---:|---:|---:|
| Map, 3 layers | normal | 2.3 px | 29 px | 97% |
| | position by position | 4.8 px | 55 px | 54% |
| | none | 5.7 px | 55 px | 42% |
| Map, 6 layers | normal | 1.1 px | 1.0 px | 99% |
| | position by position | 3 px in two trainings, the third learned nothing | the same | 34 to 53% |
| | none | 3.0 px | 3.0 px | 54% |
| Vote | normal | 0.2 px | 0.1 px | 100% |
| | position by position | 1.6 px | 1.7 px | 84 to 96% |
| | none | 1.9 px | 2.2 px | 85 to 89% |

- **What held:** without the leak, the small map gets much worse on shapes larger than its window.
- **What did not:** I had said that a normalization position by position is enough for the vote (below 0.3 px) and for the deep map. It is
  hardly better than none. My limit for "refuted" was 1 px.
- **So a cell uses what it learns about the whole image,** through the averages of the normalization. That fits the odd one out (29),
  where these averages were enough to compare shapes.
- **Open:** all of these had the usual length of training. After 35, 37 and 45, longer training could close part of the gap.

## 28. How many images does it take to learn a new shape?

**Written:** December 23, 2026, before these trainings started. Known: from 100 images and random weights, the vote names 38% of new
shapes correctly, where 33% is guessing (one training).

**Test.** The vote network first learns rectangles and circles only. Then it gets 30, 300 or 3,000 images with all three shapes, so
about 10, 100 or 1,000 triangles, and trains for 300 epochs. Three ways: from random weights, continuing from the trained
network, and with the trained convolutions kept as they are, so that only the last 516 numbers learn. Three trainings each.

**Prediction.** Names right over all three shapes, on new images:

| Images | Random weights | Continued | Convolutions kept |
|---|---:|---:|---:|
| 30 | at most 45% | at least 70% | at least 70%, and better than continued |
| 300 | at most 60% | at least 90% | 80 to 95% |
| 3,000 | at most 90% | at least 98% | below continued |

**Refuted if** random weights come within 5 points of the continued network at 300 images. Then what it knew about two shapes was
worth nothing for the third.

**Result (December 24, 2026): not refuted, but I was too optimistic.** Names right over all three shapes, on new images, three trainings each:

| Images | Random weights | Continued | Convolutions kept |
|---|---:|---:|---:|
| 30 | 35% | 46% | **65%** |
| 300 | 38% | 63% | **75%** |
| 3,000 | 76% | **97%** | 78% |

- **What it knew helps a lot.** 300 images are worth 25 points more to a network that already knows two shapes. I had expected even
  more: at least 90% with 300.
- **Few images: keep what is there. Many images: let everything learn.** The kept convolutions win with 30 and 300 images, and stop at
  78% with 3,000.
- **The new shape pushes out the old ones.** Before, it named 100% of the rectangles and circles correctly. After continuing with 300 images,
  it is 67%, and with 30 images 52%. With the convolutions kept, 86% and 79% are left. I had not predicted that.

## 29. The odd one out: what does it take to compare shapes?

**Written:** December 23, 2026, before these trainings started.

**Question.** So far every question could be answered at one spot of the image. Attention lets every spot look at every other one.
Does a network need that once the answer depends on the other shapes, and do our networks have other ways to get there?

**Test.** Three to seven shapes per image, 20 to 50 px, upright, not overlapping, with random colors. All have the same name except
one. The network has to point at that one and name it. 1,500 epochs of 1,000 new images, three trainings each. It has found the odd
one if the center nearest to its answer is the right one. Tested with 3, 5, 7 and 10 shapes; it never saw 10 in training.

**Prediction,** found with five shapes, where chance is 20%:

| Network | What a cell knows about the rest of the image | Found |
|---|---|---:|
| Vote, position-by-position normalization | nothing beyond its window of 31 px | 20 to 35% |
| Vote, as in report 1 | averages, through its normalization | at least 60% |
| Vote, position by position, plus one attention layer | everything | at least 95% |
| Map with 6 layers | a window about as large as the image, and averages | at least 90% |
| Map with 6 layers, position by position | the window only | 75 to 95% |
| Dense layers | everything, after the last grid | 50 to 90% |
| Small transformer | everything, in every layer | at least 90% |

With ten shapes, the attention layer still finds at least 85%.

**Refuted if** the first network finds more than 45%, because then the task needs no comparing, or if the one with the attention
layer finds fewer than 80%.

**Result so far (December 24, 2026): one training each, two more are queued. The limit I set for "refuted" is passed, because it
was set wrong.** Found with five shapes, and with ten:

| Network | Predicted, five shapes | Five shapes | Ten shapes |
|---|---:|---:|---:|
| Vote, position by position | 20 to 35% | **55%** | 54% |
| Vote, as in report 1 | at least 60% | 99.9% | 99.1% |
| Vote, position by position, plus one attention layer | at least 95% | 100% | 99.5% |
| Map with 6 layers | at least 90% | 100% | 99.8% |
| Map with 6 layers, position by position | 75 to 95% | **21%** (chance) | 10% (chance) |
| Dense layers | 50 to 90% | **99.8%** | 98.7% |
| Small transformer | at least 90% | **21%** (chance) | 12% (chance) |

- **55% needs no comparing.** The first network ranks the names. A rectangle outvotes the two others, and a circle outvotes a triangle,
  whichever is the odd one. When the
  odd one ranks above the others, it finds 90 to 100%. When it ranks below them, 9 to 16%. Half of the pairs are the right way
  round, so a fixed order alone gives about half, with any number of shapes. I had taken 1 in 5 as chance, and set the limit of 45%
  too low for that reason. Only clearly more than 55% shows that a network compares.
- **The averages in the normalization are enough.** The same network with them finds nearly all, without any attention.
- **The map without them did not learn it.** Its window covers about 191 of 256 px, so it could see enough to compare. Its loss
  hardly moved in 1,500 epochs. The same holds for the transformer. This says that they did not learn it with these settings, not
  that they cannot.

**Three trainings each (December 26, 2026): the picture stays.** Found with five shapes, and with ten:

| Network | Five shapes | Ten shapes |
|---|---:|---:|
| Vote, position by position | 54% (55.5, 54.9, 52.9) | 50% (53.6, 52.3, 45.5) |
| Vote, as in report 1 | 99.8% (99.9, 99.8, 99.8) | 98.1% (99.1, 97.0, 98.2) |
| Vote, position by position, plus one attention layer | 99.1% (100, 99.7, 97.7) | 95.8% (99.5, 99.2, 88.8) |
| Map with 6 layers | 100% (all three) | 99.6% (99.8, 99.6, 99.5) |
| Map with 6 layers, position by position | 20% (20.8, 19.0, 20.4), chance | 11% (10.1, 11.7, 10.7), chance |
| Dense layers | 99.6% (99.8, 99.4, 99.7) | 95.4% (98.7, 91.3, 96.1) |
| Small transformer | 22% (20.9, 22.0, 21.7), chance | 12% (11.7, 11.5, 11.5), chance |

The third training with the attention layer is clearly weaker than the other two (it names 93% correctly instead of 99 to 100%). With ten shapes, all three still find at least 85%, as predicted.

## 30. A small transformer on the usual task

**Written:** December 23, 2026, before these trainings started. Known: the vote is 0.1 px off on average with endless images and
0.12 px with 10,000 (one training), with 98,436 parameters.

**Test.** Three transformer layers in place of the convolutions, on patches of 16 px, with the same last layer: 529,412 parameters.
One shape per image, endless images and a fixed set of 10,000. Learning rates of 1e-3 and 3e-4, one training each. The
better one on the endless images gets repeated.

**Prediction.** With endless images it is between 0.3 and 1.5 px off on average and names at least 99%. With 10,000 it is more than
3 px off and names fewer than 90%, because it first has to learn from examples what a convolution has built in: that a shape
is the same shape everywhere.

**Refuted if** with 10,000 images it is less than twice as far off as the vote.

**Result so far (December 24, 2026): not refuted, but three of the four numbers were wrong.** One training each. Two more of the
slower one with endless images are queued.

| Images | Learning rate | Off on average | Named correctly |
|---|---:|---:|---:|
| endless | 1e-3 | 0.21 px | 45% |
| endless | 3e-4 | 0.21 px | 49% |
| 10,000 | 1e-3 | 0.41 px | 48% |
| 10,000 | 3e-4 | 0.36 px | 52% |

The vote is 0.09 px off with endless images and 0.13 px with 10,000 (three trainings each), and names at least 99%.

- **The centers are better than I said:** 0.21 instead of 0.3 to 1.5 px, and 0.4 instead of more than 3 px with 10,000 images. That is
  2.7 times as far off as the vote for the better one. The limit was twice.
- **The names are much worse:** about half, where guessing gives a third. I had said at least 99% with endless images. With 10,000 the
  loss on the training images falls far below that of guessing, so it learns those names by heart, but not the rule.
- **Why is open.** It was still improving slowly at the end, so more training may help. One guess is the first step, which turns a
  patch of 16 px into one cell with a single linear layer. Neither is tested.

**The repeats (December 26, 2026),** endless images, 3e-4, three trainings: 0.22 px (0.21, 0.24, 0.21) and 51% named correctly (49, 57, 47). The same as the first one. The guess about the first step is answered in 35: with convolutions in front, it names at least 99%.

## 31. A box is two more numbers. Does a network that finds centers learn them faster?

**Written:** December 23, 2026, before these trainings started. The question comes from the video series.

**Test.** One shape per image. First a network learns the center (the middle of the box, which for a triangle is not the center
of the shape) and the name, for 1,500 epochs. Then it learns the box, for 30, 100 or 300 epochs of 1,000 new images, in three
ways: from random weights, continued from the center network, or with the whole center network kept as it is, so that only the
new layer learns. For comparison, 1,500 epochs from random weights. Also 300 epochs on only 300 images. Three ways to say a box:
- *Dense, size:* width and height are two more outputs of the dense network, 514 new parameters.
- *Vote, size:* two more numbers read from the features the vote settled on, 258 new parameters.
- *Vote, sides:* left, top, right and bottom each vote for their own place, 1,032 new parameters.

Three trainings each. Scored by the overlap with the true box (IoU), averaged over the four size groups.

**Prediction.**

| | 30 epochs, random | 30 epochs, continued | 30 epochs, only the new layer | 300 epochs, continued | 1,500 epochs, random |
|---|---:|---:|---:|---:|---:|
| Dense, size | at most .35 | at least .70 | .40 to .70 | at least .90 | at least .94 |
| Vote, sides | at most .50 | at least .75 | .40 to .75 | at least .92 | at least .95 |

- *Vote, size* fails on large shapes: below .80 at 96 to 128 px even after 1,500 epochs, because the cells it reads from see only
  31 px and cannot know how wide the shape is. *Sides* stays above .90 at every size, because an edge is something you can see
  up close.
- On 300 images, continuing beats random weights by at least .20 for all three.

**Refuted if** random weights come within .05 of the continued network after 30 epochs, for the dense network or for the sides. Or,
for the second part, if *vote, size* reaches .90 on the largest shapes.

**Result (December 24, 2026): refuted in both parts.** Overlap with the true box, mean of the four size groups, three trainings each:

| Design | Epochs | Random weights | Continued | Only the new layer |
|---|---:|---:|---:|---:|
| Dense, size | 30 | .65 | **.89** | .56 |
| | 100 | .77 | .93 | .68 |
| | 300 | .88 | .95 | .70 |
| | 1,500 | .96 | | |
| Vote, size | 30 | .60 | **.77** | .55 |
| | 100 | .78 | .85 | .69 |
| | 300 | .86 | .91 | .76 |
| | 1,500 | .94 | | |
| Vote, sides | 30 | .59 | **.64** | .40 |
| | 100 | .71 | .78 | .60 |
| | 300 | .86 | .87 | .74 |
| | 1,500 | .955 | | |

- **Knowing the center helps with width and height, but hardly with the sides.** After 30 epochs the dense network is .24 ahead, the vote .17, the
  sides only .05. My limit for "refuted" was .05, and the sides are just below it (.047). Finding four sides is a new job.
- **Width and height do not fail on large shapes.** The vote reaches .95 at 96 to 128 px. I had said below .80, because its cells only see 31 px
  directly. They also get averages over the whole image (see 27).
- **Random weights learn boxes much faster than I thought:** .65 instead of at most .35 after 30 epochs.
- **With 300 images,** continuing is ahead by .16 (dense), .13 (vote, size) and .04 (sides), not by .20.

## 32. Boxes: is it the design, or how much the box counts?

**Written:** December 23, 2026, before any training of experiment 31 with a box had started. Experiment 31 uses one weighting: a pixel of
box error counts as much as a pixel of center error. CenterNet found that its box size may only count a tenth of its default
error, and got clearly worse with twice that (Zhou et al., 2019, Table 5b). So a comparison with one weighting could measure
the weighting.

**Test.** The three designs of experiment 31 from random weights, 1,500 epochs, with the box counting 0.1 and 10 times as much. One
training each.

**Prediction.** The weighting matters little here, because the error is in the same unit for both and grows with the miss, not
with its square. Within a design, the average IoU changes by less than .03. *Vote, size* stays at least .05 below *vote,
sides* on the largest shapes, whatever the weighting. The center gets worse by at most 0.2 px on average when the box counts
ten times.

**Refuted if** the best weighting of *vote, size* reaches the worst one of *vote, sides* on the largest shapes.

**Result (December 24, 2026): not refuted, by a hair, but mostly wrong.** Overlap with the true box, one training each (three for the weight 1, and for *vote, size* with 0.1 and *vote, sides* with 10):

| Design | The box counts 0.1 | 1 | 10 |
|---|---:|---:|---:|
| Dense, size | .952 | .960 | .948 |
| Vote, size | **.952** | .937 | .835 |
| Vote, sides | .942 | .955 | **.957** |

- **The weighting matters a lot for one design.** *Vote, size* changes by .12, not by less than .03. With a weight of 10, its center is 4.4 px off instead of 1.4.
- **It decides which design looks better.** With the box counting 1, the sides win. With 0.1, width and height win. With the best weighting for each, they are .005
  apart.
- On the largest shapes, the best *vote, size* gets .973 and the worst *vote, sides* .976. I had said they stay at least .05 apart.
- CenterNet's tenth is the best of these three weights for *vote, size* here, too.
- **Added after two repeats each:** *vote, size* with 0.1 gets .952, .954 and .951, *vote, sides* with 10 gets .957 three times. So those .005 are real, but
  they have a price: with a weight of 10, only 90 to 91% of the names are right. With a weight of 1, it is 99.8%, and the sides get .959, .948 and .958.
  Without losing the names, the two ways to say a box cannot be told apart.

## 33. Does it look for local signs?

**Written:** December 24, 2026, 00:45 CST, before any of these shapes was drawn or shown to a network.

**Question.** Report 3 ends with a guess: the networks look for local signs, like sharp right angles, and not for the whole form.
If so, a circle with a finely stepped edge is a rectangle, and a square with an edge of small round bumps is a circle.

**Test.** The edge of a circle or a square gets rougher step by step, from 0 to 12% of the side of a square with the same area
(40, 60 and 80 px, so up to 4.8, 7.2 and 9.6 px). The area stays the same. 300 shapes per step, turned at random, same places and
colors in every step.
- *Circle, stepped:* built from square blocks, so the edge is a staircase. All right angles point the same two ways.
- *Circle, cogs:* square teeth all around, as wide as they are high. Right angles that point everywhere.
- *Circle, pointed teeth (control):* as many teeth as the cogs, with the same average deviation from the circle, but with
  tips of 60 degrees. No right angles.
- *Circle, round bumps (control):* half circles, as many and as high as the cogs. No right angles.
- *Square, round bumps:* the same half circles all around, also one at each corner. No right angle is left.
- *Square, round bumps, corners intact (control):* the same, but the fifth of every edge next to a corner stays straight.
The twelve networks of 21, three trainings each, and the three of report 9 that also saw turned ellipses.

**Prediction.** At 80 px and steps of 10% (8 px), averaged over dense, average and map:
- The guess is half right. *First half, holds:* at least 50% of the stepped circles are called a rectangle.
- *It is the right angles, not the roughness:* pointed teeth give at least 30 points fewer rectangles than steps, and at least
  50% triangles. But roughness alone costs the circle something too: with round bumps, fewer than 50% are still circles.
- *Second half, fails:* fewer than 20% of the bumpy squares are called a circle, at every step and size. They stay rectangles
  or become triangles. With intact corners at least 10 points more are rectangles.
- Steps of 2% (under 2 px) change the name of fewer than 5% at every size.
- The three networks that saw turned ellipses fall for the stepped circle as well: at least 50% rectangles.

**The guess is refuted if** more than half of the stepped circles stay circles at every step in two of the three networks, or if
a round shape without right angles is called a rectangle as often as the stepped one (within 10 points). Then it is not
right angles they go by. The second half is refuted if the bumpy square is a circle in fewer than half of the cases at every step.

**Result (December 24, 2026): the guess is refuted, by its own control.** At 80 px and steps of 8 px, averaged over dense, average
and map, 65% of the stepped circles are called a rectangle. But so are 61% of the circles with pointed teeth, which have no right
angle. So it is not right angles they go by.
- *Held:* at least 50% for the stepped circle, fewer than 20% circles among the bumpy squares (none in 129,600 answers), and
  almost no effect of steps under 2 px.
- *Failed:* pointed teeth were to give 30 points fewer rectangles (4 points) and 50% triangles (36%), round bumps fewer than 50%
  circles (75%), intact corners 10 points more rectangles (3 points). The networks that saw turned ellipses fall for the steps in
  27% of the cases, not in at least 50%.
- *New:* what counts is the size of the teeth in px, not relative to the shape: 4 to 5 px for the dense and the average network,
  about 7 for the map. The designs differ a lot: at 8 px, 98% (average), 90% (dense) and 8% (map).

## 34. Does the center network know the size, or would any network do?

**Written:** December 24, 2026, before these trainings started. Known, from one training each (experiment 31): with the center network frozen and
only the new layer learning for 300 epochs, the overlap with the true box is 0.70 for the dense network and 0.78 for the vote. We
took that as a sign that they know something about the size without having been asked. But features nobody trained may
carry the size, too. The objection comes from the YouTube session.

**Test.** The same with a network that was never trained: random weights, frozen, and the same 514 or 258 new numbers learning the size for
30, 100 and 300 epochs. Three random networks each. Such a network cannot find the center, so all boxes are compared around
the right center, the ones of the trained networks too. For comparison: one fixed size for all images, the best one.

**Prediction.** After 300 epochs, the untrained vote gets between 0.50 and 0.68, and the trained one at least 0.10 more. For the dense network the
gap is at least 0.05. The fixed size gets less than 0.50.

**Refuted if** an untrained network comes within 0.05 of the trained one of the same design after 300 epochs. Then knowing the center
has taught it nothing about the size.

**Result (December 24, 2026): held.** Overlap with the true box, around the right center, mean of the four size groups after 300 epochs:

| Where the size comes from | Overlap |
|---|---:|
| One fixed size for every image (82 px) | 0.48 |
| Untrained dense network, 514 numbers learned | 0.55 (0.54 to 0.56, three networks) |
| Untrained vote, 258 numbers learned | 0.59 (0.58 to 0.60, three networks) |
| Dense network that had learned the center | 0.70 (0.67 to 0.72, three trainings) |
| Vote that had learned the center | 0.76 (0.75 to 0.78, three trainings) |

So learning the center did teach the networks something about the size, 0.15 and 0.17 more than random weights. But part of what we had
credited them with comes for free: random features beat a fixed size by 0.07 and 0.12. After only 30 epochs the vote's lead is just
0.08.

## 35. What does the small transformer need before it can name the shapes?

**Written:** December 24, 2026, before these trainings started. Known from 30: with 1,500 epochs the small transformer names about
half of the shapes, 49% with endless images and 52% with a fixed set of 10,000. So more different images alone changed nothing, at
that length of training. The odd one out (29) it did not learn at all.

**Question.** Transformers are said to need more data. Is it the number of images, the length of the training, or the first step? That
step turns a patch of 16 px, 768 numbers, into one cell of 128 with a single linear layer. A paper by Xiao and others,
"Early convolutions help transformers see better" (2021), found that replacing it makes large transformers easier to train.

**Test.** The same three transformer layers, the same last layer and a learning rate of 3e-4. One shape per image, one training each,
then repeats of what matters.

| Network | First step | Epochs of 1,000 images | Images | Parameters |
|---|---|---:|---|---:|
| `transformer_long` | patches of 16 px | 6,000 | endless | 529,412 |
| `transformer_long_10k` | patches of 16 px | 6,000 | 10,000 | 529,412 |
| `transformer_patch8` | patches of 8 px | 1,500 | endless | 553,988 |
| `transformer_conv` | the four convolutions of the vote | 1,500 | endless | 528,900 |
| `transformer_conv_10k` | the four convolutions of the vote | 1,500 | 10,000 | 528,900 |
| `odd_transformer_conv` | the four convolutions, on the odd one out | 1,500 | endless | 528,900 |

**Prediction,** shapes named correctly, average over the four sizes:

- With convolutions, at least 99% with endless images and at least 97% with 10,000. The odd one out is found in at least 95%.
- With patches of 8 px, 75 to 98%.
- Four times as long with endless images, 60 to 90%. Four times as long with 10,000 images, at most 60%, because it learns them by
  heart.

So I expect the first step to be the main problem, and the number of images to matter only once the training is long.

**Refuted if** the network with convolutions names fewer than 90%, or if the plain one names at least 98% after 6,000 epochs. In the
second case it only needed more training.

**Result so far (December 24, 2026): refuted by my own limit, just barely.** One training each, repeats are queued.

| Network | Images | Training | Named correctly | Off on average | 95% of the names after |
|---|---|---|---:|---:|---:|
| Patches of 16 px (from 30) | endless | 1,500 epochs | 49% | 0.21 px | never |
| Patches of 16 px (from 30) | 10,000 | 1,500 epochs | 52% | 0.36 px | never |
| Patches of 16 px | endless | 6,000 epochs | **98.0%** | 0.18 px | 2,853 epochs |
| Patches of 16 px | 10,000 | 6,000 epochs | **68%** | 0.26 px | never |
| Patches of 8 px | endless | 1,500 epochs | 79% | 0.92 px | never |
| Four convolutions first | endless | 1,500 epochs | **100%** | 0.07 px | 87 epochs |
| Four convolutions first | 10,000 | 1,500 epochs | **99.4%** | 0.12 px | 90 epochs |

The odd one out: with the convolutions first, 100% found with five shapes and 99.8% with ten. Without them, chance.

- **Transformers do need more data, if they start with patches.** I had set the limit at 98% for "it only needed more training", and it got
  98.0%. But it needed both: the same training on 10,000 images stops at 68%, because it learns those images by heart. At the short
  length, more images alone had changed nothing.
- **The first step decides how much it needs.** With four small convolutions instead of the patches, and just as many parameters, it
  learns the names about 30 times as fast, and 10,000 images are enough.
- **What I got right:** the numbers for the convolutions, the odd one out and the patches of 8 px. **What I got wrong:** I had said 60 to 90%
  for the longer training with endless images, and at most 60% with 10,000.

## 36. What does a ready-made vision-language model see in our images?

**Written:** December 24, 2026, before any of these models saw one of our images.

**Question.** Models that answer questions about images have hundreds of millions of parameters and have seen a large part of the
internet. How well do they do our task without any training, next to a network with 98,436 parameters that has seen nothing else?

**Test.** 300 new images with one shape, 20 to 128 px, as in report 1. Three small open models: Qwen3.5 (873 million parameters),
SmolVLM2 (256 million) and Florence-2 (232 million). Two questions, always worded the same: what kind of shape is it, and where is its
center? Florence-2 answers with a box instead, and we take the middle of it. For the others we also ask for the box. Each image is
shown at 256 px and enlarged to 768 px, because these models cut images into large patches.

**Prediction,** at the better of the two sizes:

| Model | Named correctly | Center, middle value of the misses |
|---|---:|---:|
| Qwen3.5, 873 million | at least 90% | 3 to 12 px |
| SmolVLM2, 256 million | 60 to 90% | more than 25 px |
| Florence-2, 232 million | no fair question, only reported | 1 to 5 px |

All of them are at least ten times as far off as the vote (0.05 px in the middle).

**Refuted if** one of them is less than 0.5 px off in the middle and names at least 99%. Then our small networks have no case here.

**Result (December 24, 2026): not refuted, but Florence-2 is much better than I said.** 300 images, one run each, without any
training on our shapes:

| Model | Parameters | Named correctly | Pointing at the center: middle value, average | Middle of its box: middle value, average | Box overlap (IoU) |
|---|---:|---:|---:|---:|---:|
| Florence-2, asked for "a shape" | 231 million | 95% (in its captions) | cannot point | **0.4 px, 2.0 px** | **0.93** |
| Qwen3.5, images at 768 px | 853 million | 99.7% | 26 px, 31 px | 11 px, 15 px | 0.63 |
| Qwen3.5, images at 256 px | 853 million | 88% | 87 px, 91 px | not compared | not compared |
| SmolVLM2 | 256 million | 69% | answers 0, 0 nearly every time | no box in half of the answers | |
| Our vote, three trainings, same images | 98,436 | 100% | 0.05 px, 0.08 px | has no box | |

- **What held:** the names of Qwen3.5 (at least 90%) and SmolVLM2 (60 to 90%), and that SmolVLM2 cannot place the center.
- **What did not:** I had said that all of them are at least ten times as far off as the vote. Florence-2 is about seven times as far off
  in the middle value, 25 times on average. For Qwen3.5 I had said 3 to 12 px. Only the middle of its box is that close, not its point.
- **Florence-2 almost solves the boxes without training.** 88% of them overlap by more than 0.9. Four of 300 miss the shape.
- **A change after the first look:** the boxes are compared with the pixels of the shape. Our own labels round boxes to whole pixels and
  count from the middle of a pixel, which made Florence-2 look 1.1 px off.
- Florence-2 always enlarges to 768 px by itself, so the two sizes gave the same answers. Other questions might get better answers
  from Qwen3.5 and SmolVLM2. We tried one wording each.

## 37. Hollow shapes in the training: are dense layers bad at them, or just not finished?

**Written:** December 24, 2026, before these trainings started. Known: with half of the training images hollow, the network with
dense layers names 80, 47 and 52% of the hollow shapes and 98, 50 and 69% of the solid ones (three trainings of 1,500 epochs). The
vote, on the same images, names all of them. The curves show that the dense networks only started to learn the names after 40 to 60%
of the training, and that the loss on their own training images was still high at the end.

**Question.** Is it the dense layers, the length of the training, or how much the name counts next to the center?

**Test.** The same network and images, three trainings each: 6,000 epochs instead of 1,500, and 1,500 epochs with the name counting ten
times as much.

**Prediction,** hollow shapes named correctly:

- Four times as long: at least 95% in at least two of three trainings, and solid ones back to at least 99% in those.
- The name counting ten times as much: at least 90% in all three, with the center less than twice as far off as before (0.7 px).

**Refuted if** the average of the three long trainings stays below 80%. Then training longer is not the answer, and the dense layers
are.

**Result (December 24, 2026): held. They were just not finished.** Three trainings each, 1,000 new images per size group:

| Network, half of the training images hollow | Hollow (thick) named correctly | Solid named correctly | Off on hollow ones |
|---|---:|---:|---:|
| Dense layers, 1,500 epochs | 81, 48, 52% | 98, 50, 71% | 0.7 px |
| **Dense layers, 6,000 epochs** | **100, 100, 100%** | **100, 100, 100%** | **0.23 px** |
| Dense layers, 1,500 epochs, name counts ten times | 99.7, 99.4, 99.6% | 100, 99.7, 99.8% | 0.8 to 1.2 px |
| Vote, 1,500 epochs | 100, 100, 100% | 100, 100, 100% | 0.4 px |

On the test images of the training, half of them hollow, the long ones reach 95% after 895 to 1,049 epochs, the vote after 199 to 237. So dense layers
take four to five times as long, but they get there. Counting the name more is a shortcut that costs the center about a third.

# More data, or better data? (38 to 42)

**Written:** December 24, 2026, before these trainings started. Seen before: 18 and 24 (color as a shortcut, endless images), 20 (wrong
labels), and a smoke test of the trainer with a tenth of the training on four of the sets.

**The same for all.** The averaging network with 98,436 parameters, one shape per image. 15,000 steps with 100 images, whatever the size
of the set, so a small set is shown more often. Three trainings each, with other images and other starting weights. "Good" images have
random colors. In "biased" ones the color gives the shape away. "Right" is the share of shapes named correctly on 3,000 new images
with random colors, where guessing gives 33%. Also measured: 18 combinations of three shapes and six colors, 300 images each.

## 38. Size against quality

**Test.** 3,000, 10,000, 30,000, 100,000 and 300,000 images, of which 0.1, 1, 3, 10, 30 or 100% are good.

**Prediction.**
- 10,000 images that are all good beat 300,000 with 1% good: at least 98% against at most 50%.
- With 1% good or less, no size gets above 60%. With 10% good, 30,000 images and more get 80 to 97%. With 30% good, at least 95%.
- The share counts more than the number. The same 3,000 good images: alone 75 to 95%, among 100,000 at most 60%.

**Refuted if** any set with 1% good gets above 75%.

**Result,** December 24, three trainings each, "good" images are the diverse ones. Shapes named correctly on new images with random colors, average of the three:

| Images | 0.1% diverse | 1% | 3% | 10% | 30% | All |
|---:|---:|---:|---:|---:|---:|---:|
| 3,000 | 34% | 35% | 36% | 40% | 48% | 84% |
| 10,000 | 35% | 36% | 42% | 57% | 92% | 99.8% |
| 30,000 | 34% | 41% | 56% | 88% | 99.6% | 100% |
| 100,000 | 35% | 44% | 59% | 95% | 99.9% | 100% |
| 300,000 | 35% | 46% | 64% | 94% | 99.8% | 100% |

As predicted: 10,000 diverse images beat 300,000 with 1% diverse ones, 99.8% to 46%. No size with 1% or less gets above 47% in any training. With 30% diverse, the 95% needs 30,000 images.
*Corrected on December 24, after an independent check of all results:* I had not named a size for "30% diverse, at least 95%". With 3,000 images it is 48% and with 10,000 it is 92%, so that part was wrong.
Not predicted: similar images are not useless. The same 3,000 diverse ones get 84% alone, **92% with 7,000 similar ones added, 88% with 27,000, but 59% with 97,000 and 46% with 297,000**. A few more examples help, until they drown the diverse ones.

## 39. Repairing a bad set

**Test.** 100,000 images, 1,000 of them good. Add more of the same, add good ones, remove biased ones, do both, show the good ones in half
of every batch, or change the colors at random. To see why: 15,000 good ones among 285,000 biased, shown in 1% or in half of every
batch, and a network trained on biased images first, then only on good ones.

**Prediction.**
- Nothing done: 33 to 45%. 10,000 more of the same: within 3 points of that. 10,000 good ones added: 70 to 95%.
- Removing biased ones down to 1,000 helps, but only to 45 to 75%, because 1,000 good ones are too few even alone.
- Changing the colors at random: at least 97%, without a single new image.
- 15,000 good ones in 1% of every batch: at most 50%. In half of every batch: at least 97%. So they were shown too rarely, and
  nothing has to be thrown away.
- Biased first, then 10,000 good ones: at least 97%. The shortcut can be unlearned.

**Refuted if** the 15,000 good ones in half of every batch stay below 85%. Then the biased images do harm of their own.

**Result,** December 24, three trainings each, "good" images are the diverse ones. All as predicted, except that 10,000 new diverse images do slightly better than I thought (95.3% instead of at most 95):

| 100,000 images, 1,000 of them diverse | Correct |
|---|---:|
| Nothing done | 44% |
| 10,000 more of the same | 45% |
| 1,000 diverse ones added | 56% |
| 3,000 diverse ones added | 67% |
| 10,000 diverse ones added | 95% |
| Similar ones removed, 10,000 left (the best number) | 59% |
| Similar ones removed, 1,000 left | 48% |
| The diverse ones in half of every batch | 55% |
| Colors changed at random | **100%** |

Among 285,000 similar images, 15,000 diverse ones get 43.5% if they are in 1% of every batch and 99.9% if they are in half of it, as good as alone. A network that learned the shortcut first and then trains on 10,000 diverse images gets 99.7%.
So the similar images do no harm of their own. The diverse ones were shown too rarely.

## 40. Gaps and crowds: three shapes in six colors

**Test.** 1,000, 10,000 and 100,000 images: balanced, slightly tilted (1 to 3 times as many), strongly tilted (1 to 100 times), no blue
triangles, 90% red circles, and blue only ever as a triangle.

**Prediction,** with 100,000 images:
- No blue triangles: they are still right in at least 70%, because the color never gives a shape away by itself.
- Blue is always a triangle: blue rectangles and blue circles are right in at most 20%.
- 90% red circles: every combination at least 95%, because about 590 of each are left. With 10,000 images, about 60 of each, the
  worst combination is below 80%.
- How many images of a combination there were does not decide alone. What the other images teach counts, too.

**Refuted if** blue triangles are right in fewer than 50% although all other combinations were there.

**Result,** December 24, three trainings each. **One prediction was clearly wrong:** if blue is only ever a triangle, blue rectangles and circles are still correct in 94 and 98% with 100,000 images, not in at most 20%. With 10,000 images it is 51 and 83%, with 1,000 only 10 and 12%. So the
network does learn this shortcut, but if the other five colors show that the color says nothing, enough images take it back.

| 100,000 images | All combinations | The worst one |
|---|---:|---|
| Balanced, or slightly tilted | 100% | 100% |
| Strongly tilted, 1 to 100 times | 99.8% | green rectangle, 99% |
| No blue triangles | 100% | blue triangle, 99.6% or more |
| Blue is always a triangle | 99.6% | blue rectangle, 94% |
| 90% red circles | 97.3% | red rectangle, 92% |

Blue triangles, never seen in training: 100% as predicted "at least 70", 91% with 10,000 images and 18% with 1,000. With 90% red circles, I expected at least 95% for every combination, and red rectangles only get 92%. With 10,000 images they get 18%.

## 41. Too much of one shape

**Test.** 100,000 images, 90% circles, and the same kinds of repair. Also 99% circles.

**Prediction.** With 90% circles, rectangles and triangles are right in at least 97% without any repair, and no repair changes the total by
more than 2 points. Removing circles does not help. With 99% circles, 60 to 95%, and balanced batches add at least 3 points.

**Refuted if** removing circles beats leaving them in by more than 3 points.

**Result,** December 24, three trainings each. With 90% circles as predicted: rectangles 99.6%, triangles 99.7%, and no repair changes the total by more than 0.2 points. Removing circles is not needed. With 99% circles the total is 58%, just below what I predicted (60 to 95), and it hides the real
problem: circles 100%, triangles 70%, **rectangles 4%**. Balanced batches bring it to 75% (rectangles 52%), far more than the 3 points I expected.

## 42. Wrong names, few or many images

**Test.** 3,000, 10,000, 30,000 and 100,000 images with 0, 5, 10, 20 or 40% wrong names.

**Prediction.** 100,000 images with 20% wrong names: 96 to 99.7%, about as good as 10,000 without any mistake. 10,000 with 20% wrong: 60 to
80%, as before. 100,000 with 40% wrong: 80 to 98%.

**Refuted if** 10,000 right ones beat 100,000 with 20% wrong by more than 5 points.

**Result,** December 24, three trainings each. As predicted, except that 100,000 images with 20% wrong names are even better than I thought (at most 99.7):

| Images | No wrong names | 5% | 10% | 20% | 40% |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 84% | 71% | 60% | 48% | 41% |
| 10,000 | 99.7% | 94% | 88% | 72% | 50% |
| 30,000 | 99.9% | 98.9% | 98.3% | 96% | 84% |
| 100,000 | 100% | 99.9% | 99.9% | 99.9% | 96% |

With enough images, the network averages random mistakes out. That only holds for random ones: a mistake that is the same in every image does not go away (20).

## 43. Many objects: what makes it hard?

**Written:** December 24, 2026, before the real trainings started. Seen before: a smoke test with 600 steps, a 25th of the training. There, grid
and map found 97 to 99.9% of the objects, with up to 10 and up to 100 per image. The two with fixed outputs found 0 to 5% with up to 10.

**Question.** With one shape per image, a network with a few outputs works. Does it still learn when there are 3, 10, 30 or 100, and what
decides that?

**Test.** Four ways to answer on the same first layers (0.54 million parameters), 100,000 images, shapes of 12 to 20 px that never overlap,
and from none up to the given number per image, drawn evenly. 15,000 steps with 100 images, three trainings each.

| | How it answers | Which answer is responsible for an object |
|---|---|---|
| Dense layers | as many outputs as there can be objects | the cheapest pairing, again in every step (Hungarian matching) |
| Queries | the same number of outputs, each looks at the image with attention | the same |
| Grid | every cell of 32 x 32 | the cell with its center |
| Map | a peak on 64 x 64 | the place of its center |

An object counts as found if an answer is within 6 px of its center. The learning rate is chosen for each of the four from two values,
with one training at up to 10 objects.

**Prediction.**
- Grid and map find at least 99.5% at every number, up to 100. All right in at least 90% of the images with up to 10 objects.
- Dense layers: at least 95% found with one object, 50 to 90% with 3, under 40% with 10, under 10% with 30 and 100.
- Queries: at least 95% with 1 and 3, 70 to 98% with 10, under 70% with 100.
- With the two fixed ones, an object keeps changing its output during the first half of the training: at least 30% of the objects from one
  check to the next (500 steps) with 10 objects, and more with more objects. With one object, there is only one output, so nothing can
  change.

**Refuted if** dense layers find more than 90% with 30 objects, or if the grid falls below 95% with 100.

**Result,** December 24, three trainings each. Images with everything correct, average of the three, and in brackets how many of the objects are found:

| Up to | 1 | 3 | 10 | 30 | 100 |
|---|---:|---:|---:|---:|---:|
| Dense layers | 100% | 77% (77) | 31% (59) | 13% (56) | 1.5% (40) |
| Queries | 100% | 94% (98) | 71% (93) | 49% (92) | 27% (93) |
| Grid | 99.7% | 99.2% (99.9) | 99.1% (100) | 98.4% (100) | 95.4% (100) |
| Map | **100%** | **100%** (100) | **100%** (100) | **100%** (100) | **99.9%** (100) |

- *As predicted:* grid and map find practically everything, up to 100 objects. All four sit on the same first layers, so this is about how they answer, not about the size of the network.
- *Wrong:* dense layers and queries do better with many objects than I thought. Dense layers find 59% with up to 10 and 40% with up to 100, not under 40 and under 10. Queries find 93% with up to 100, not under 70.
- *Wrong:* objects do not keep changing their output. With dense layers and 10 objects it is 8 to 10% from one check to the next in the first half of the training, not at least 30, and 2% in the second half. With queries it is 27 to 43%, although they do much better. So that is not what makes it hard. The next idea is
  tested in 68: a fixed output has to choose its object by place or by look, and goes wrong where another one has to take over.

## 44. Four ways to write down a box

**Written:** December 24, 2026, before the real trainings started. Seen before: a smoke test with 600 steps, a 25th of the training, for the
first three ways. Overlap 0.87 (center and size), 0.90 (template) and 0.89 (three templates).

**Question.** From YOLOv1 to YOLOv12, the numbers a network gives for a box changed four times. How much does that alone bring?

**Test.** One network with a 16 x 16 grid, 1 to 4 shapes of 12 to 112 px that never overlap, 100,000 images, 15,000 steps, three trainings each.
The cell with the center is responsible, every box is graded by the same error (GIoU), and all start with boxes of about 56 px. Only the meaning of the numbers
changes: center and square roots of the size (v1), a stretched template (v2, v3), three templates, four sides through exp (FCOS), four
sides as an average over 16 bins, and the same with its extra error (DFL). Measured: the overlap (IoU) on 3,000 new images.

**Prediction.**
- Together with the same error, the way of writing hardly matters in the end: all ways are within 0.02 of each other in average overlap, all at
  least 0.94.
- Early on, it does: after 1,000 steps, the best and the worst differ by at least 0.04. Center and size without a limit is among the
  two slowest.
- Three templates are not better than one, because our shapes have every size and one template can be stretched to all of them.
- On the smallest boxes (12 to 24 px), the two ways with sides are the worst: for some of them, the middle of the cell is outside the
  box, and a distance cannot be negative.
- The bins do not help on sharp edges. On blurry images (radius 4 px), they beat the plain sides by at most 0.01.

**Refuted if** the best and the worst differ by more than 0.05 in the end.

**Result (December 24, 2026): the main point held, two details did not.** Average overlap (IoU) on 3,000 new images, three trainings each:

| Way to write a box | After 500 steps | 1,000 | 2,500 | 15,000 | Boxes of 12 to 24 px |
|---|---:|---:|---:|---:|---:|
| Center and size (YOLOv1) | .792 | .836 | .910 | .9737 | .899 |
| One template (YOLOv2, v3) | .864 | .897 | .932 | .9753 | .906 |
| Three templates | .876 | .909 | .934 | .9736 | .897 |
| Four sides (FCOS) | .872 | .902 | .932 | .9757 | .898 |
| Four sides, 16 bins | .894 | .923 | .942 | **.9773** | **.908** |
| The same with its extra error (DFL) | .902 | .925 | .941 | .9763 | .908 |

- **In the end, the notation hardly matters:** all six are within .004.
- **Early on, it matters a lot:** after 1,000 steps, .089 lie between the first way and the best one. Center and size is the slowest.
- **Wrong about the smallest boxes.** I had said both ways with sides are the worst there. The bins are the best.
- **Wrong about the bins on sharp edges.** They do help, by .002, and each of their three trainings beats each of the plain sides. On blurry images it
  is .001, not more than on sharp ones.
- **The extra error (DFL) adds nothing in the end.** Each of its three trainings is below each of the bins without it.
- **Not tested:** many objects, boxes that overlap, and photographs, for which these ideas were made.

## 45. The stuck network: would four times the training have helped?

**Written:** December 24, 2026, before these trainings started. Known (report 12): after 1,500 epochs, this network is 3.2 px off on average
(2.8 to 3.5 in three trainings), and 500 more epochs changed nothing. But 34 and 37 showed that dense networks can look finished when
they are only out of learning rate.

**Test.** The same network and error, 6,000 epochs from the start instead of 1,500, three trainings.

**Prediction.** It gets better, but stays far from the 0.2 px of the right error: 1.5 to 3.0 px on average, all names right.

**What it means.** If it stays above 2.5 px, "longer training doesn't help" is right. Between 1 and 2.5 px, the sentence only holds for the 500 more epochs
we tested. Below 1 px, it is wrong.

**Result (December 24, 2026): it was not stuck, it was slow. My prediction was too pessimistic.** About 1 px after 6,000 epochs instead of 3.2, in all three trainings,
all names right. I had said 1.5 to 3.0 px. So "longer training doesn't help" is wrong. It helps very slowly:

| After | 500 | 1,000 | 1,500 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Off on average (first two trainings) | 7.0 | 5.8 | 4.8 | 4.1 | 2.9 | 2.0 | 1.2 | 1.0 px |

**Why the 500 more epochs of report 12 showed nothing:** they started again at the full learning rate. That threw the networks back to 9 to 13 px, and as the
rate shrank, they came back to where they had been. It looked like no change, but it was no test of longer training.

With the other error, the same network is at 0.2 px after 1,500 epochs.

## 46. The stuck network with four times the parameters, trained four times as long

**Written:** December 24, 2026, after two of the three trainings of 45 had ended (0.98 and 1.02 px) and before these started. Known: the bigger one is 2.4 to 2.9
px off after 1,500 epochs.

**Test.** 33.7 million parameters instead of 8.5, 6,000 epochs from the start, three trainings.

**Prediction.** 0.6 to 1.1 px, so a little better than the small one, like at the normal length. Neither reaches the 0.2 px that the right error
has after 1,500 epochs.

**Result (December 24, 2026): held.** 1.22, 1.13 and 1.03 px, against 1.03, 1.11 and 1.34 px for the small one with the same training. After the long training, four times
the parameters make no difference. (40,000 new images per network. On those, the small one of 45 is 1.2 px off, not 1.1.)
*Corrected on December 24, after an independent check of all results:* "held" was too kind. The average is 1.13 px, just above my 0.6 to 1.1, and "a little better than the small one" was wrong: there is no difference.

## 47. The stuck network: what does the learning rate change?

**Written:** December 24, 2026, before these trainings started, after the first two of 45 (about 1 px after 6,000 epochs). A question from the video series.

**Test.** The stuck network with its old error and 1,500 epochs, three trainings each: learning rates of 3e-4, 3e-3 and 1e-2 that shrink as before, and 1e-3
without shrinking. Known: 1e-3 with shrinking, 3.2 px.

**Prediction.**
- None of them fixes it: all stay above 2 px on average, against 0.2 px with the other error.
- 3e-4 is worse (4 to 8 px), because it moves too slowly. 1e-2 is worse, too, or does not learn the names.
- Without shrinking, it ends at 4 to 6 px. The shrinking rate does not only stop the learning, it also calms the shaking, which is worth
  about 1.5 px.

**Result (December 24, 2026): the main point held, two guesses were wrong.** Average miss, three trainings each, 40,000 new images:

| Learning rate | Average miss | The three trainings |
|---|---:|---|
| 3e-4, shrinking | 4.2 px | 4.0, 4.2, 4.3 |
| 1e-3, shrinking (as before) | 3.2 px | 3.3, 2.8, 3.5 |
| 3e-3, shrinking | 3.0 px | 3.3, 2.9, 2.9 |
| 1e-2, shrinking | 3.1 px | 3.4, 3.1, 2.9 |
| 1e-3, not shrinking | 5.6 px | 6.2, 4.5, 6.2 |

None of them gets near 2 px. I had said that 1e-2 is worse, and it is not: ten times the learning rate changes nothing.
*Corrected on December 24, after an independent check of all results:* the shrinking rate is worth 2.4 px, not about 1.5. Counting the center
more from the start gives 1.2 px (64 times) and 1.0 px (512 times) in the same time.

## 48. Do biased images do harm, or do they only push the good ones aside?

**Written:** December 24, 2026, before these trainings started. Known from the first round of 38: the same 3,000 good images give 82% alone, 94% among
10,000, 93% among 30,000, 61% among 100,000 and 47% among 300,000. But the number of steps is fixed, so among 300,000, each good image is shown only a hundredth as often
as alone.

**Test.** The 3,000 good ones next to 97,000 and 297,000 biased ones, but in 30% of every batch, as in the set with 94%. The reverse: among only
10,000, but in 1% of every batch. And the good ones alone, turned, zoomed and moved at random, to see whether the biased ones helped
because of new sizes, angles and places. Three trainings each.

**Prediction.**
- In 30% of every batch: 90 to 97%, no matter how many biased ones there are. So only the share per batch counts.
- Among 10,000 in 1% of every batch: at most 50%.
- Alone, but turned, zoomed and moved: at least 97%.

**Refuted if** the 3,000 good ones in 30% of every batch stay below 80% next to 297,000 biased ones. Then the biased images do harm of their own.

**Result (December 24, 2026): held, except for what the average hides.** The same 3,000 diverse images, three trainings each. Right on random colors, and
right for two rare combinations. In the similar images, blue is always a triangle and red always a rectangle.

| Next to them | Their share of every batch | All | The three trainings | Blue rectangles | Red circles |
|---|---:|---:|---|---:|---:|
| nothing | 100% | 84% | 82, 84, 84 | 81% | 90% |
| 7,000 similar | 30% | 92% | 94, 87, 95 | 56% | 82% |
| 27,000 similar | 10% | 88% | 93, 87, 86 | 38% | 56% |
| 97,000 similar | 3% | 59% | 61, 57, 59 | 10% | 0% |
| 297,000 similar | 1% | 46% | 47, 47, 43 | 0% | 0% |
| **97,000 similar** | **30%** | **96%** | 97, 94, 98 | 75% | 84% |
| **297,000 similar** | **30%** | **95%** | 96, 93, 96 | 63% | 82% |
| 7,000 similar | 1% | 45% | 48, 44, 42 | 0% | 0% |
| **nothing, but turned, zoomed and moved** | 100% | **100%** | 100, 100, 100 | 100% | 100% |

- **Only the share of the batch counts, not the size of the pile.** 7,000 similar images do as much damage as 297,000 if the diverse ones are shown just as
  rarely, and 297,000 do no more than 97,000 if they are not.
- **The average hides who pays.** Adding 7,000 similar images lifts the average from 84 to 92%, and lets blue rectangles fall from 81 to 56%. I had not
  predicted that, and had only looked at the average at first.
- **What the similar images were good for** is new sizes, angles and places: turning, zooming and moving the 3,000 does the same job completely.

## 49. Show the same good images more often, or add new ones?

**Written:** December 24, 2026, before these trainings started. The question: "are 100 new images better than oversampling existing images 1000 times?"
Known: with 1,000 good images among 99,000 biased ones, 46% are right (one training).

**Test.** The number of steps is always the same. Three trainings each.
- Oversampling: the 1,000 good ones count 3, 10, 30, 100 or 1,000 times, so they fill 3 to 91% of every batch.
- New ones: 100, 300, 1,000, 3,000 or 10,000 good ones are added, each counting once.
- The whole map: 100, 300, 1,000, 3,000, 10,000 or 30,000 different good ones, in 1, 3, 10, 30 or 50% of every batch, always next to 97,000 biased ones.
- Without any bad ones: 3,000 good images with four times the training.

**Prediction.**
- 100 new ones change nothing: within 3 points of 46%. Showing the old ones 10 times as often beats that by at least 10 points.
- Oversampling has a best point between 30 and 100 times, at 60 to 80%. At 1,000 times it gets worse again, because the network learns those 1,000 by heart.
- Oversampling never replaces variety: 10,000 new ones reach at least 90%, which no amount of oversampling of 1,000 does.
- On the map, 100 different ones stay below 55% at any share. From 10,000 different ones and 10% of every batch on, at least 95%.
- 3,000 good ones with four times the training: within 4 points of the 82% they reach normally.

**Refuted if** oversampling 1,000 images gets as good as adding 10,000 new ones, within 3 points.

**Result** (December 24, 2026, three trainings each; shapes correct on images with random colors, then blue rectangles and red circles, which are missing among the similar images):

| 1,000 diverse among 99,000 similar | Correct | Blue rectangles | Red circles |
|---|---:|---:|---:|
| as they are | 44.2% | 0% | 0% |
| 3 times as often | 56.8% | 6% | 0% |
| **10 times as often** | **63.1%** | 10% | 7% |
| 30 times as often | 59.8% | 8% | 6% |
| 100 times as often | 56.0% | 6% | 3% |
| 1,000 times as often | 49.0% | 10% | 2% |
| 100 new diverse ones | 48.4% | 1% | 0% |
| 300 new | 47.2% | 2% | 0% |
| 1,000 new | 55.6% | 8% | 0% |
| 3,000 new | 67.0% | 10% | 1% |
| **10,000 new** | **95.3%** | 55% | 76% |

The map, different diverse images (rows) and their share of every batch (columns), next to 97,000 similar ones:

| | 1% | 3% | 10% | 30% | 50% |
|---|---:|---:|---:|---:|---:|
| 100 | 36 | 36 | 35 | 35 | 36 |
| 300 | 41 | 43 | 41 | 39 | 39 |
| 1,000 | 45 | 56 | 63 | 58 | 53 |
| 3,000 | 44 | 63 | 87 | 95 | 97 |
| 10,000 | 46 | 64 | 94 | 99.6 | 99.8 |
| 30,000 | 44 | 65 | 95 | 99.9 | 99.9 |

- *100 new ones change nothing, showing the old ones 10 times as often beats that by at least 10 points:* partly. 4 and 19 points more than nothing (44.2%), so 100 new ones do change a little.
- *The best point is between 30 and 100 times, at 60 to 80%:* no, at 10 times, 63%. After that it gets worse, and at 1,000 times it is back at 49%, as expected.
- *Oversampling never replaces variety:* yes. No amount of it gets past 63%, 10,000 new ones get 95%.
- *The map:* 100 different ones never get past 36%. With 10,000 and 10% of every batch, 94% instead of the 95% I expected; with 30% and more, over 99%. Both are needed: enough different images, and a large enough share.
- *3,000 diverse ones alone with four times the training:* not trained yet.

Not refuted. So 100 new images are about as good as 1,000 times oversampling (48 and 49%), and showing the old ones 10 times as often beats both.



## 50. Is a higher weight the same as showing an image more often?

**Written:** December 24, 2026, before these trainings started. The question: "Is weighting the diverse samples more than the rest the same as
oversampling?" From here on, the good images of 38 to 49 are called diverse and the biased ones similar.

**Why it should be the same.** On average, both change the training by the same amount: a weight of 100 pushes as hard as 100 copies.

**Why it might not.** With 1,000 diverse images among 99,000 similar ones, a batch of 100 holds one diverse image on average. Oversampled 100 times, half of
every batch is diverse, 50 different images. With a weight of 100, it is still one image, and it decides half of the step alone.

**Test.** The same set and the same steps: the 1,000 diverse images 3, 10, 30, 100 or 1,000 times as often (from 49), or with a weight of 3, 10, 30, 100 or
1,000. The weighted errors are divided by the average weight, so both have the same average step. Three trainings each.

**Prediction.**
- Up to 10 times: the same, within 5 points.
- 100 times: the weight is worse by at least 5 points, and the centers are worse, too.
- 1,000 times: the weight is far worse, by at least 15 points.

**Refuted if** both are within 2 points of each other at 100 times.

**Result** (December 24, 2026, three trainings each, shapes correct on images with random colors):

| The 1,000 diverse images | Shown more often | Weighted more | Center, shown more often | Center, weighted more |
|---|---:|---:|---:|---:|
| 3 times | 56.8% | 46.9% | 0.18 px | 0.21 px |
| 10 times | **63.1%** | 48.2% | 0.20 px | 0.23 px |
| 30 times | 59.8% | 44.1% | 0.22 px | 0.28 px |
| 100 times | 56.0% | 48.3% | 0.27 px | 0.33 px |
| 1,000 times | 49.0% | 49.3% | 0.41 px | 0.36 px |

Without either: 44.2% and 0.17 px.
- *Up to 10 times the same, within 5 points:* no. The weight is already 10 points behind at 3 times, and 15 at 10 times.
- *At 100 times the weight is at least 5 points worse, also in the center:* yes, 8 points and 0.06 px.
- *At 1,000 times it is at least 15 points worse:* no, both are equally bad there.

Not refuted: they are not the same. Weighting brought between 0 and 5 points at any weight, oversampling up to 19. At 1,000 times, the weight gets the missing combinations a bit better (35% of the blue
rectangles and 30% of the red circles, against 10 and 2%), but not the rest.



## 51. Both repairs together: shown more often, and turned, zoomed and moved

**Written:** December 24, 2026, before these trainings started. Known from 48 (two or three trainings each): the 3,000 diverse images among 97,000 similar ones, in 30% of every
batch, give 96% on average, but blue rectangles stay at 75%, below the 81% without any similar images. Alone, but turned, zoomed and moved,
they give 100% everywhere.

**Test.** The same 3,000 among 97,000 with every image turned, zoomed and moved at random, once in 30% of every batch, once as they come (3%).

**Prediction.** With 30%: at least 99.5% on average, and blue rectangles at least 97%. As they come: at most 85%, because moving a shape does not take
away the hint of its color.

**Result (December 24, 2026): wrong for the main case.** Three trainings each:

| 3,000 diverse images, turned, zoomed and moved | All | Blue rectangles | Red circles |
|---|---:|---:|---:|
| alone (from 48) | 100, 100, 100% | 100, 99, 100% | 100, 100, 100% |
| among 97,000 similar ones, in 30% of every batch | 98, 99, 99% | 74, 90, 91% | 90, 95, 98% |
| among 97,000 similar ones, as they come (3%) | 46, 45, 44% | 0, 0, 0% | 0, 0, 0% |

- **Together they get close, but not all the way.** I had said at least 99.5% on average and 97% for blue rectangles. It is 98.7% and 85%.
- **So the similar images do some harm of their own.** Once the diverse ones are varied enough, everything the similar ones add is a
  wrong hint about the color.
- **Moving alone does not help at all** if the diverse ones are shown rarely: 45%, even less than the 59% without moving. The hint is in the
  color, and moving a shape does not change its color.

## 52. Taking the wrong hint away: a random hue

**Written:** December 24, 2026, before these trainings started. Known from 48 and 51: 3,000 diverse images among 97,000 similar ones give 59% as they
come, 45% if every image is turned, zoomed and moved, and 0 to 10% for blue rectangles. In the similar images, the color tells the shape.

**Test.** The hue of every image is shifted at random, newly in every batch. Brightness and saturation stay. Three trainings each:
- the 3,000 among 97,000 as they come, with the hue shifted over the whole color wheel
- the same with a small shift, a tenth of the wheel in both directions, like a usual default
- the whole wheel, plus turned, zoomed and moved
- 100,000 similar images and not a single diverse one, with the whole wheel
- the 3,000 diverse ones alone, with the whole wheel

**Checked before.** The backgrounds have random colors, so the shift changes them, too. On 6,000 similar images, a small network that only sees the color of
the shape and the color of the background names 100% of the shapes without a shift, 99.9% with the small one, and 35% with the whole wheel,
where guessing gives 33%. After the whole wheel, all hues are about equally frequent for every shape.

**Prediction.** Right on random colors:
- Whole wheel: at least 99%, and blue rectangles at least 97%.
- Small shift: at most 65%, and blue rectangles at most 20%. Red stays reddish, so the hint is still there.
- Whole wheel, turned, zoomed and moved: at least 99.5%.
- Not a single diverse image: at least 95%, but below the first one, because the similar images only have strong colors, and most of the
  test images have pale or dark ones. Blue rectangles at least 97%.
- The 3,000 alone: 80 to 92%. Their colors were never the problem.

**Refuted if** the whole wheel stays below 90% on random colors, or if the small shift gets above 80%.

**Result** (December 24, 2026, three trainings each; shapes correct on images with random colors, then blue rectangles and red circles):

| | Correct | Each training | Blue rectangles | Red circles | Center |
|---|---:|---:|---:|---:|---:|
| 3,000 diverse among 97,000 similar, no shift (48) | 59% | | 10% | 0% | |
| 3,000 diverse among 97,000 similar, whole wheel | 100.0% | 100.0 / 100.0 / 100.0 | 100.0% | 100.0% | 0.09 px |
| the same, small shift | 59.4% | 60.7 / 56.4 / 60.9 | 12.7% | 0.3% | 0.16 px |
| the same, whole wheel, also turned, zoomed and moved | 100.0% | 100.0 / 100.0 / 100.0 | 100.0% | 100.0% | 0.14 px |
| **100,000 similar, not a single diverse one, whole wheel** | 100.0% | 99.9 / 100.0 / 100.0 | 99.9% | 100.0% | 0.09 px |
| 3,000 diverse alone, whole wheel | 99.3% | 99.4 / 98.8 / 99.6 | 99.2% | 99.8% | 0.17 px |

- *Whole wheel at least 99%, also with turning, zooming and moving:* yes.
- *A small shift at most 65%, blue rectangles at most 20%:* yes. It brings nothing here. Red stays reddish, so the color still gives the shape away.
- *Not a single diverse image: at least 95%, but below the first one:* the first half is correct, the second isn't. It is just as good as with 3,000 diverse ones. So once the hue says
  nothing any more, the similar images are as good as any others, although they only have strong colors.
- *The 3,000 alone 80 to 92%:* no, 99% instead of 84% without a shift (48). The random hue helps them, too, because it makes many different images out of each one.

Not refuted. Knowing which hint is misleading and taking it away beats every repair with the images themselves (49, 50). But one has to know it: here the hue may change, because it says nothing about the shape.

## 53. Many objects: do networks with fixed outputs only need more training?

**Written:** December 24, 2026, before these trainings started. Known from the first round of 43 (one training each, 15,000 steps), share of images in which
everything is right, with up to 3, 10, 30 and 100 objects: grid 99, 99, 98 and 97%, map always 100%, queries 96, 76, 44 and 29%, dense layers 77, 30, 13
and 2%. The curves of the last two were still rising at the end.

**Test.** Dense layers and queries with 60,000 steps instead of 15,000, for up to 3, 10, 30 and 100 objects. One training each at first. Same
100,000 images, so each is seen 60 times instead of 15.

**Prediction.**
- Dense layers find at least 90% with up to 3 objects, 65 to 85% with 10, and at most 75% with 30 and 100. All right with 10: at most 60%.
- Queries find at least 98% with up to 10 and at least 96% with 30 and 100. All right with 100: 40 to 75%.
- Neither reaches the grid after its 15,000 steps, in all right, from 10 objects on.

**Refuted if** dense layers get everything right in more than 90% of the images with up to 10 objects. Then they only needed more training.

**Result,** December 24, one training each. Images with everything correct, after 15,000 steps (average of three) and after 60,000:

| Up to | 3 | 10 | 30 | 100 |
|---|---:|---:|---:|---:|
| Dense layers | 77 → 79% | 31 → 38% | 13 → 20% | 1.5 → 3.7% |
| Queries | 94 → 98.3% | 71 → 71% | 49 → 53% | 27 → 50% |

So no, more training is not what dense layers are missing. As predicted, neither reaches the grid from 10 objects on, and dense layers stay below 60% with 10. *Wrong:* I expected them to find at least 90% with up to 3 objects and 65 to 85% with 10. They find 78 and 60%, hardly more than before. The queries find 99.4% with 3 and 98.0% with 100 as
predicted, but only 94.4% with 10 and with 30, where I expected 98 and 96%.

## 54. How do established models do on our shapes?

**Written:** December 24, 2026, before these trainings started. Planned on December 22, when every model only got a short technical test (1,000 images, seen
three times). Seen there: a pretrained YOLO was 0.7 to 1.0 px off with 98.9% of the names right.

**Test.** MobileNetV3 small, EfficientNet-B0 (both as a backbone that gives a center and a name), Faster R-CNN and SSDLite with a MobileNetV3, YOLO26n and
RF-DETR Nano. Each with its default recipe, once with the weights trained on ImageNet or COCO and once from scratch, on 100, 1,000 and 10,000 of our
images. The sets of 100 and 1,000 are seen 100,000 images long, the set of 10,000 for 300,000. One training each. Scored on 5,000 new images in each of four size
groups. "Solved" as always: at most 2 px off (median) and at least 99% named, in every size group.

**Prediction.**
- Pretrained with 1,000 images, YOLO and RF-DETR solve it. Faster R-CNN and SSDLite do not, because of the names of the smallest shapes.
- With 100 images, pretrained, YOLO names at least 95% on average, the two backbones at most 85%.
- From scratch, nobody solves it with 1,000 images. With 10,000, YOLO does.
- The two backbones average over the whole image at the end, so they stay more than 2 px off on average, pretrained or not.
- Nobody gets below 0.2 px (median, over all sizes). Our averaging network does with endless images, at 0.05 px and 98,436 parameters.

**Refuted if** any of them solves it from scratch with 1,000 images, or if pretraining makes no difference of more than 5 points with 100 images for YOLO.

**Correction (December 24, 2026), after four short trainings had finished, before any score was looked at.** The two backbones only name the shape in this
comparison, as they are made to. They give no center. So the prediction that they stay more than 2 px off cannot be tested, and "solved" for them means the
names alone.

**Result:** open.

## 55. Can MobileNet and EfficientNet find the center, too?

**Written:** December 24, 2026, before these trainings started. In 54, the two only name the shape. People often use them as a backbone with a head of their own,
so here they answer both questions, with the two losses of our own networks (plain error along x and y in steps of 4 px, plus cross-entropy).
Seen before: one technical test each with MobileNet and 6,400 images shown. There the usual head was 17 px off in each direction, ours 4.

**Test.** Two heads on each of the two:
- *pooled:* the model's own head after global average pooling, with x and y as two more outputs, as it is usually done
- *grid:* our averaging head on the last feature map, 8 x 8 cells for a 256 px image

Pretrained and from scratch, on 100, 1,000 and 10,000 images, as long as in 54. One training each. Scored on 5,000 new images in each of four size groups.

**Prediction.**
- The usual head, pretrained: 3 to 8 px off (median, mean of the size groups) with 1,000 images, 1.5 to 4 px with 10,000.
- Our head, pretrained: below 1.5 px with 1,000 images and below 0.7 px with 10,000. At least 3 times closer than the usual head at both.
- The names stay within 2 points of 54 for both heads, pretrained and with at least 1,000 images.
- From scratch with 1,000 images, the usual head is more than 8 px off.

**Refuted if** the usual head comes within a factor of 1.5 of ours, pretrained with 10,000 images. Then the pooling costs nothing worth mentioning.

**Result** (December 24, 2026, one training each; median miss of the center and shapes correct, both averaged over the four size groups):

| | Head | 100 images | 1,000 images | 10,000 images |
|---|---|---:|---:|---:|
| MobileNetV3 small, pretrained | usual, pooled | 6.73 px, 79.7% | 3.01 px, 98.6% | 1.07 px, 99.9% |
| MobileNetV3 small, pretrained | **ours, on the grid** | 2.16 px, 82.3% | 1.00 px, 98.7% | 0.27 px, 99.9% |
| MobileNetV3 small, from scratch | usual, pooled | 6.93 px, 37.9% | 3.49 px, 45.0% | 1.39 px, 96.8% |
| MobileNetV3 small, from scratch | **ours, on the grid** | 4.08 px, 40.8% | 1.80 px, 61.3% | 0.46 px, 97.8% |
| EfficientNet-B0, pretrained | usual, pooled | 3.48 px, 95.1% | 1.79 px, 99.8% | 0.72 px, 100.0% |
| EfficientNet-B0, pretrained | **ours, on the grid** | 1.14 px, 93.7% | 0.47 px, 100.0% | 0.15 px, 100.0% |
| EfficientNet-B0, from scratch | usual, pooled | 7.92 px, 41.3% | 4.90 px, 51.7% | 2.84 px, 97.7% |
| EfficientNet-B0, from scratch | **ours, on the grid** | 2.57 px, 47.0% | 1.24 px, 85.6% | 0.37 px, 99.1% |

- *The usual head, pretrained, 3 to 8 px with 1,000 images, 1.5 to 4 px with 10,000:* only MobileNet with 1,000 images, just about. It is better than I expected: 3.0 and 1.8 px with 1,000, 1.1 and 0.7 px with 10,000.
- *Our head, pretrained, below 1.5 px with 1,000 and below 0.7 px with 10,000:* yes, 1.0 and 0.5 px, then 0.27 and 0.15 px. *At least 3 times closer:* yes for three of four, 3.8 to 5.0 times, and MobileNet with 1,000 images is right at the limit (2.997).
- *The names within 2 points of 54, pretrained and from 1,000 images on:* yes.
- *From scratch with 1,000 images, the usual head more than 8 px off:* no, 3.5 and 4.9 px.

Not refuted. The same model, the same images and about the same number of parameters (with MobileNet even 39% fewer), and the center is 3 to 5 times closer, only because the last layers keep the grid. The advantage holds
from scratch, too (1.7 to 7.6 times). One training each, so small differences mean nothing.

## 56. A small YOLOv1 of our own: what does each of its ideas bring?

**Note, December 26, 2026:** the versions with dense layers here have 1,024 hidden units, a quarter of the paper's, but its 50% dropout. That costs them most of what they lose (129). So the comparisons between them, and with the convolution, are on hold until they are measured again.

**Written:** December 24, 2026, before the real trainings started. Seen before: one technical test of each version with 300 steps, a 50th of the training, on 3,000 images.
There every version with dense layers at the end had an AP50 of 6 to 9, the one with a convolution at the end 93.

**Test.** Built from the paper (Redmon et al., 2015), only smaller: 8 x 8 cells with two boxes each, two dense layers at the end with dropout, squared errors for all
parts, the box counts 5 times and empty boxes half, square roots of width and height, the certainty should be the overlap with the true box, and of the two boxes
the one that overlaps most is responsible. Then five versions with one change each:
- *no_weights:* box and empty boxes count once
- *no_root:* width and height without the square root
- *one_box:* one box per cell
- *conv_end:* a 1x1 convolution instead of the dense layers, as from YOLOv2 on
- *entropy:* cross-entropy for certainty and shape

1 to 10 shapes of 16 to 90 px per image that never overlap, 100,000 images, 15,000 steps with 100 images, three trainings each. AP50, overlap, and the share of
images in which the number of shapes is right, on 3,000 new images.

**Prediction.**
- The paper version: AP50 between 80 and 95, the number is right in 40 to 70% of the images.
- The convolution at the end brings by far the most: AP50 at least 98.5, the number is right in at least 90%.
- One box is as good as two, within 1.5 points of AP50, because our shapes do not need two kinds of boxes.
- Without the weights, the overlap gets worse by at least 0.02, and AP50 by less than 5 points.
- The square root changes AP50 by less than 1 point.
- Cross-entropy: within 3 points of the paper version.

**Refuted if** any other change brings more AP50 than the convolution at the end.

**Result** (December 24, 2026, three trainings each, which agree within 1.4 points of AP50; averages on 3,000 new images):

| | Parameters | AP50 | IoU | Number of shapes correct | Everything in the image correct |
|---|---:|---:|---:|---:|---:|
| Paper version | 10.2 million | 94.4 | 0.77 | 79% | 67% |
| *no_weights* | 10.2 million | 86.7 | 0.73 | 71% | 50% |
| *no_root* | 10.2 million | 92.1 | 0.77 | 73% | 57% |
| *entropy* | 10.2 million | 96.2 | 0.78 | 91% | 81% |
| *one_box* | 9.9 million | 98.2 | 0.80 | 99% | 93% |
| ***conv_end*** | **1.0 million** | **99.8** | **0.91** | **99%** | **98%** |

- *The paper version, AP50 80 to 95, the number right in 40 to 70%:* the first is correct, the second isn't, 79%.
- *The convolution at the end brings the most, at least 98.5 and 90%:* yes. "By far" was too much, one box per cell comes close.
- *One box is as good as two, within 1.5 points:* no, it is 3.8 points better.
- *Without the weights, the overlap at least 0.02 worse, AP50 less than 5 points:* the first is correct, but AP50 loses 7.7 points.
- *The square root less than 1 point:* no, 2.3 points.
- *Cross-entropy within 3 points:* yes, 1.8 points better.

Not refuted.

**Why two boxes are worse here** (looked at afterwards, on 2,000 images). For 91% of the shapes, both boxes of the cell lie on the shape, and each of the two is the responsible one for half of the shapes. But the network
cannot tell which of its two boxes is the better one: the more certain box is the better one for only 57%, hardly more than by chance. The better box has an IoU of 0.80, exactly like the version with
one box, the one that gets picked 0.75. So there are more boxes that are too far off (53 instead of 14 per 1,000 shapes), and 36 per 1,000 shapes get a second answer from the same cell, against none.
In YOLOv1 the two boxes are meant for objects of different shapes or sizes. With the convolution at the end, two boxes do no harm.

*Corrected on December 25, 2026:* this said that ours do not need that. They do specialize, but only a little and only by size (three trainings, 20,365 shapes on 4,000 new images). Guessing the responsible box from the cell alone is correct in 57, 55 and 55%, from the cell and the size of the shape in 70, 69 and 69%, from the cell and tall or wide in 58, 58 and 57%, and from the
cell and the category in 55, 54 and 54%. In 52, 50 and 56 of the 64 cells, one box gets clearly larger shapes than the other (more than 99 of 100 random divisions), the median difference is 10.7 to 14.1 px. Which box that is changes from cell to cell, so over the whole image, each gets half of everything.

## 57. Does the design of the network protect it from similar images?

**Written:** December 24, 2026, before these trainings started. All of the data study (38 to 52) used the averaging network. Known for it: 10,000 diverse images 99.8%
(one training), 3,000 diverse among 97,000 similar ones 59%, 10% diverse in a large set 93 to 96%, shapes right on random colors.

**Test.** The dense network, once with both errors as they are and once with the name counting ten times, and the heatmap network (184,086 parameters), on four sets: 10,000
diverse images, 3,000 diverse among 97,000 similar ones, 10,000 diverse among 90,000 similar ones, and the second set with a random hue. 15,000 steps, three trainings each.

**Prediction.**
- All designs take the shortcut: with 3% diverse images, every one of them is below 70%, and below 15% on blue rectangles.
- With 10% diverse images, the dense network stays at least 10 points below the averaging one, the heatmap within 5 points of it.
- With the random hue, the averaging network and the heatmap get at least 98%, the dense one at least 95%.
- With 10,000 diverse images only, the dense network is the worst, below 97%, because it learns every place separately.

**Refuted if** one of the designs gets more than 80% with 3% diverse images and no random hue. Then the design does protect.

**Result (December 27, 2026, 12:25 PM),** three trainings each, shapes correct on new, diverse images. The averaging network, the dense layers and the heatmap have their own best learning rates, the dense layers with the category counting ten times only the first one (0.001):

| | Averaging | Dense layers | Dense, category counts 10 times | Heatmap |
|---|---:|---:|---:|---:|
| 10,000 diverse | 99.8% | 94.9% | 88.6% | 98.4% |
| 10,000 diverse, 90,000 similar | 94.8% | 80.5% (92.6, 71.0, 77.9) | 51.6% | 96.2% |
| 3,000 diverse, 97,000 similar | 65.1% | 44.3% | 41.9% | 64.2% (51.3, 69.7, 71.8) |
| blue rectangles there | 10% | 5% | 2% | 9% |
| the same, random hue | 100% | 99.6% | 99.8% | 100% |

- *All designs take the shortcut:* yes, all are below 70%, and below 15% on blue rectangles. Not refuted, no design protects.
- *10% diverse images:* yes, the dense layers are 14 points behind, the heatmap is within 5 points (1.4 ahead).
- *Random hue:* yes, for all.
- *10,000 diverse only:* yes, the dense layers are the worst, below 97%.
- With the first learning rate for all, the dense layers had looked twice as bad with 10% diverse images (43.7%).

## 58. Label smoothing: does the first trick from the papers help here?

**Written:** December 24, 2026, before these trainings started. Label smoothing (Szegedy et al., 2015) tells the network that the right name is not 100% right, but
95 or 90%, and spreads the rest over the others. It is one line of code. In the table of YOLOv4 it made the result worse in one row and better in another.

**Test.** The averaging and the dense network with 0, 5 and 10% smoothing, on 3,000 and 10,000 diverse images, and on 10,000 of which 20% have a wrong name. 15,000 steps,
three trainings each. Shapes right on 3,000 new images, the center, and how sure the network is when it is wrong.

**Prediction.**
- On right labels, smoothing changes the shapes right by less than 1 point with 10,000 images, and by less than 3 points with 3,000.
- With 20% wrong names, it helps: 10% smoothing brings at least 3 points for the averaging network.
- It makes the network less sure of itself: at least 5 points less on average with 10% smoothing.
- The center does not change by more than 0.05 px.

**Refuted if** smoothing brings more than 3 points on right labels, or if it brings nothing (less than 1 point) with wrong ones.

**Result (December 27, 2026): it brings practically nothing here.** Every version has its own learning rate, chosen on 3,000 separate images, and three trainings:

| Shapes correct | No smoothing | 5% | 10% |
|---|---:|---:|---:|
| Averaging network, 10,000 images | 99.7% | 99.8% | 99.8% |
| 3,000 images | **97.8%** (98.5, 97.3, 97.7) | 95.9% (96.3, 96.1, 95.3) | 95.0% (97.6, 93.5, 93.9) |
| 10,000 images, 20% wrong labels | 76.8% (77.9, 73.4, 79.1) | 77.9% (78.9, 75.3, 79.4) | 78.2% (80.1, 77.7, 76.8) |
| Dense layers, 10,000 images | 93.2% (96.6, 90.5, 92.6) | 91.9% (95.9, 86.6, 93.2) | 90.8% (95.6, 85.3, 91.4) |
| 3,000 images | 49.8% (52.5, 47.4, 49.5) | 49.4% (51.0, 49.3, 47.9) | 52.6% (49.6, 55.4, 52.8) |
| 10,000 images, 20% wrong labels | 59.5% (61.8, 59.6, 57.1) | 60.4% (63.7, 58.0, 59.5) | 60.5% (61.4, 57.1, 63.0) |

- *Correct labels:* less than 1 point with 10,000 images holds for the averaging network. The dense layers lose 2.4 points with 10%, but their trainings differ by 6 to 10 points, so that isn't a clear difference. With 3,000 images the averaging network loses 2.8 points with 10%, just inside the 3 I had expected.
- *Wrong labels:* I expected at least 3 points for the averaging network. It is 1.4, and all three versions overlap. So that part is wrong, but it isn't below the 1 point that would have refuted it completely.
- *How sure it is:* as expected, much less. The averaging network goes from 99.8 to 91.8% with 10,000 images, and from 91.6 to 78.5% with wrong labels. When it is wrong, it is only 59 to 67% sure instead of 84 to 88%. That is the one thing smoothing clearly does here.
- *The center* gets closer with wrong labels (0.41 to 0.30 px, averaging), more than the 0.05 px I had expected as the limit.
- With the usual learning rate 0.001 for all, smoothing would have looked 10 points *worse* with 3,000 images (86.2% without, 76.2% with 10%). With its own rate it is 3.

## 59. What does a network take over from ImageNet?

**Written:** December 24, 2026, before these trainings started. The question: everyone starts from ImageNet, so what does it do? Known from the first trainings of 54 (one each, names
only, MobileNetV3 small): pretrained 77, 99.7 and 100% right with 100, 1,000 and 10,000 of our images, from scratch 35, 45 and 99%. He et al. (2018) found on COCO that
pretraining mostly saves training time. Seen before: technical tests with 3,200 images shown, in which the first half of the layers already brought most of the
center (4 px off per direction, against 12 with shuffled weights).

**Test.** MobileNetV3 small and EfficientNet-B0 with our averaging head, center and name, on 100, 1,000 and 10,000 images, as long as in 55. One training each. The starts, besides
pretrained and from scratch (55):
- *shuffled:* the ImageNet weights of every layer in random order. Only their sizes are left.
- *first_half:* only the first half of the layers comes from ImageNet, the rest is random.
- *frozen:* ImageNet, and only the head learns (929 to 5,000 numbers).
- *scratch, four times as long.*

**Prediction.**
- With 1,000 images: the first half gives at least three quarters of what the full pretraining gains in names over scratch.
- Shuffled is within 5 points of scratch. It is what the filters look for that counts, not how large they are.
- Frozen names at least 90% with 1,000 images, but is at least twice as far off in the center as the fully trained one.
- Four times as long from scratch does not help with 1,000 images (less than 15 points), because the network has already learned them by heart. With 10,000 it catches up
  to within 0.5 points of pretrained.

**Refuted if** the shuffled weights bring more than half of the gain. Then it is not about what was learned from photos.

**Result:** open.

## 60. The same six small YOLOv1s on real photos

**Written:** December 24, 2026, before any training on photos. The question: "do we get the same results on more challenging datasets that yolo papers used?" Known: YOLOv2's own
table on PASCAL VOC (Redmon and Farhadi, 2016, Table 2), where a fully convolutional network with anchor boxes instead of the dense layers changed nothing (69.5 to 69.2 mAP). On our shapes
(56), the paper version has an AP50 of 94.5 in its first full training. The one with the convolution at the end is not known yet after a full training, only after 300 steps, where it was far ahead.

**Test.** The six versions of 56 on PASCAL VOC 2007 and 2012, 16,551 photos squeezed to 256 x 256, with a ResNet-18 as the first layers, once from ImageNet and once from scratch. 15,000 steps
with 100 photos, so each is seen 90 times (the paper: 135). Scaled, moved, mirrored and recolored as in the paper. One training each at first. Score as in the paper: mAP at an IoU of 0.5 on the
4,952 test photos of 2007. Counted before: 2.4 objects per photo, and 10.3% of the test objects share their cell of the 8 x 8 grid with another one (on our shapes 0.2%).

**Prediction.**
- From ImageNet, the paper version gets 45 to 58 mAP. The original has 63.4 with larger photos and a much larger network.
- From ImageNet, the convolution at the end changes that by less than 4 points, as in YOLOv2's table.
- From scratch, it brings at least 5 points, because there is less to learn by heart.
- ImageNet brings at least 20 points for every version.
- Of the objects that share their cell, at most 70% as many are found as of the others.
- One box per cell instead of two costs less than 3 points, no weights at least 3.

**Refuted if** the convolution at the end brings more than 8 points from ImageNet, or if ImageNet brings less than 10.

**Result:** open.

## 61. Is it the shared cells?

**Note, December 26, 2026:** the versions with dense layers here have 1,024 hidden units, a quarter of the paper's, but its 50% dropout. That costs them most of what they lose (129). So the comparisons between them, and with the convolution, are on hold until they are measured again.

**Written:** December 24, 2026, before these trainings started. The idea: change our images so that shapes share a cell, "to see if that is really what is causing the difference" between our
shapes, where a convolution at the end helps the small YOLOv1 a lot (56, first training: AP50 94.5 to 99.7), and PASCAL VOC, where YOLOv2's table shows no gain. On VOC, 10.3% of the objects
share their cell of the 8 x 8 grid with another one, on our shapes 0.2%.

**Test.** The images of 56, in three sets that differ in one thing. In *shared10*, small shapes are moved onto large ones, like a rider on a horse, until 10% of all shapes have their center
in the same cell as another one. In *apart10*, the same small shapes lie just as completely on the same large ones, but their centers are in another cell. *base* is unchanged. Measured: in both, 5.7% of
a shape's box is shared with another on average, and 9.9 against 0.1% share their cell. Four versions: the paper's, the convolution at the end, the same with a name for each of the two boxes
instead of one per cell (as from YOLOv2 on), and with 16 x 16 cells. 15,000 steps, one training each at first.

**Prediction.**
- Of the shapes that share a cell, the paper version and the convolution find at most 80% and name at most 60% right. Of the others, the convolution gets at least 98%.
- With *apart10*, the convolution gets everything right in at least 90% of the images, with *shared10* at least 12 points fewer.
- A name for each box brings back at least half of that. So do 16 x 16 cells.
- The convolution stays at least 3 points of AP50 ahead of the paper version, also with shared cells. So the shared cells cost both, and they are not the reason why YOLOv2 saw no gain.

**Refuted if** the lead of the convolution in AP50 with *shared10* is less than half of its lead with *apart10*. Then the shared cells explain the difference.

**Result** (December 24, 2026, one training each, 3,000 new images; mAP at an IoU of 0.5 as on VOC, so a box only counts with the correct shape):

| | *base* | *apart10* | *shared10* | Found and named, of the shapes that share a cell | Everything in the image correct: *apart10*, *shared10* |
|---|---:|---:|---:|---:|---:|
| Paper version | 94.4 | 93.8 | 91.4 | 59% | 60%, 56% |
| Convolution at the end | 99.8 | 99.5 | 96.6 | 67% | 95%, 83% |
| ... and a name for each box | 99.7 | 99.6 | **99.9** | **99%** | 96%, **98%** |
| ... and 16 x 16 cells instead | 100.0 | 99.9 | 99.1 | 88% | 99%, 93% |
| **Lead of the convolution** | **5.4** | **5.7** | **5.2** | | |

(The AP50 in the text above, which only looks at the box, says the same: the convolution leads by 5.4, 5.8 and 5.5.)

- *At most 80% found and 60% named of the shapes that share a cell:* only for the names of the paper version (59%). Both find more than I expected, 83 and 99%, because each cell has two boxes. What they get wrong is the name: 59 and 67%.
- *Everything correct in at least 90% of the images with apart10, at least 12 points fewer with shared10:* 95%, then 83%. That is 11.9 points, just missed.
- *A name for each box brings back at least half, and so do 16 x 16 cells:* yes, all of it and five sixths.
- *The convolution stays at least 3 points ahead:* yes.

Not refuted: shared cells cost both versions 2 to 3 points, and a name for each box repairs it, as YOLOv2 does. But the convolution's lead is about the same with and without them, so they do not explain why it brought nothing on VOC. Next: 60.

## 62. Is a bigger, well-known network better than our small one?

**Written:** December 24, 2026, before these trainings started. The author of the videos expected the well-known models to beat ours, because they are bigger, and asked for EfficientNetV2 and the other MobileNets.
55 only compared two ends of the same model. Known from 55: EfficientNet-B0, pretrained, with our head: 0.47 px and 100% with 1,000 images, 0.15 px and 100% with 10,000. Known from other tests with
other settings: our averaging network needs endless images for its 0.05 px, and gets 45% of the shapes correct with 1,000 diverse images.

**Test.** One training each, ours three. Same images, same number of steps, same losses and recipe as in 55:
- *ours:* the averaging network, four convolutions, 98,436 parameters, from scratch, because there are no ImageNet weights for it
- *more versions:* MobileNetV2, MobileNetV3 large, MobileNetV4 small and EfficientNetV2-S (20 million parameters), with our head, and pretrained also with the usual one
- *a finer grid:* EfficientNet-B0 and MobileNetV3 small, cut off at their last 16 x 16 feature map. Their full versions end with 8 x 8, ours has 16 x 16.
- *1.5 million images, each seen once:* ours, and EfficientNet-B0 with both grids

**Prediction.**
- With 100, 1,000 and 10,000 images, the pretrained EfficientNet-B0 beats ours clearly: more shapes correct at each, and at least twice as close with 1,000 and 10,000.
- From scratch with 10,000 images, ours is within a factor of 1.5 of EfficientNet-B0 in the center (0.37 px), but gets fewer shapes correct.
- With 1.5 million images, ours is closer than EfficientNet-B0 with its 8 x 8 grid. With 16 x 16, EfficientNet is as close as ours, within 30%.
- The finer grid brings the center at least 1.3 times closer with 10,000 images. All shapes stay above 99% correct.
- EfficientNetV2-S is not better than B0 with 10,000 images, pretrained: within a factor of 1.3 in the center. Of the MobileNets, V4 small is the closest.

**Refuted if** ours beats the pretrained EfficientNet-B0 with 10,000 images in the center. Then size and ImageNet are worth nothing here.

**Result:** open.

## 63. Does thin mean triangle? And does turning the images repair the ellipses?

**Written:** December 24, 2026, before the real trainings started. All our networks call a hollow circle a triangle. The session that works on the videos measured why, with the averaging network (three trainings): a
straight bar of 80 px is a triangle up to a width of 12 px and a rectangle from 20 px on, and a tenth of a thin ring is already a triangle. In our images, no rectangle and no circle is thinner than 20 px, only the
tips of the triangles are. So the theory: for these networks, thin means triangle.
Seen before: one technical test of each version with a 50th of the training (300 steps, 1,000 images per shape). There, the hollow circle was a triangle to the plain version, a rectangle with thin rectangles, and a
circle with thin ellipses, each in at least 98% of the thick outlines.

**Test.** 100,000 images, 15,000 steps, three trainings each:
- *plain:* as always
- *thin_rectangle:* 1 in 5 rectangles is only 3 to 12 px wide, turned at random
- *thin_ellipse:* the same with 1 in 5 ellipses. If the theory is right, only the label of the thin things decides, so here the hollow circle becomes a circle, without the network knowing any hollow shape.
- *turned:* plain, and every image is turned by a random angle whenever it is shown. Ellipses are never turned in our images, and three quarters of the way to a rectangle for the networks when they are (report 3).
Asked: hollow shapes from the generator (500 each, 64 to 128 px, thick and thin outline), bars and rings of different widths, and ellipses three times as long as wide, at 0 to 90 degrees (150 each).

**Prediction.** From the video session, before anything ran: with thin rectangles, the bar becomes a rectangle and the hollow circle mostly a rectangle. Mine:
- *plain:* hollow circles at least 95% triangle, ellipses at 45 degrees at most 20% circle.
- *thin_rectangle:* hollow circles, hollow triangles and hollow rectangles at least 80% rectangle.
- *thin_ellipse:* all three at least 80% circle.
- *turned:* ellipses at least 95% circle at every angle. Hollow circles stay triangles, at least 90%.
- Solid shapes stay at least 99.5% correct in all versions.

**Refuted if** the hollow circle stays a triangle in more than half of the cases with thin rectangles or with thin ellipses.

**Result** (December 24, 2026, three trainings each; share of the answers, the three trainings one after the other):

| | Answer | plain | thin_rectangle | thin_ellipse | turned |
|---|---|---:|---:|---:|---:|
| Straight bar, 80 x 5 px | rectangle / circle / triangle | triangle, 100% each | **rectangle, 100% each** | **circle, 100% each** | triangle, 100% each |
| Hollow circle, thin outline | triangle | 100, 100, 100% | 14, 12, 66% | 77, 100, 100% | 100, 100, 100% |
| Hollow circle, thick outline | triangle | 100, 100, 100% | 77, 87, 97% | 100, 100, 100% | 100, 100, 100% |
| Ellipse 3 : 1 at 30, 45 and 60 degrees | circle | 0% | 0% | 0% | **100% each** |

All of them get at least 99.5% of the solid shapes correct.

- *Refuted, by the criterion above:* with thin ellipses, the hollow circle stays a triangle. "Thin means triangle" is true for a line and only a part of the reason for a ring.
- *A bar follows whatever was thin in the training:* yes, in every training. *Hollow shapes too, at least 80%:* no. With thin rectangles, only the thin outline does, in two of three trainings (86, 88, 34% rectangle).
- *turned, ellipses at least 95% circle at every angle:* yes, 100% from 0 to 90 degrees in all three. *Hollow circles stay triangles:* yes.
- (The text above says "three quarters of the way to a rectangle" about turned ellipses. It should say that nearly all networks call them a rectangle at 45 degrees.)

**What is different about a ring?** Asked of the finished networks (lines of 5 px, 200 images per question, share of the thin label, three trainings):

| | thin_rectangle | thin_ellipse |
|---|---:|---:|
| One straight line, 150 px | 100, 100, 100% | 100, 100, 100% |
| Four short lines in one direction | 100, 100, 100% | 100, 100, 100% |
| Four short lines in four directions | 99, 98, 98% | 87, 10, 11% |
| Half of the ring, in ten pieces with gaps | 100, 100, 100% | 48, 20, 50% |
| Half of the ring, in one piece | 83, 74, 75% | 53, 3, 1% |
| The whole ring | 39, 25, 1% | 0, 0, 0% |
| A tenth of the ring | 100, 100, 100% | 94, 98, 95% |
| The same tenth, normalized with the mean and spread of the whole ring | 65, 62, 60% | 39, 22, 33% |

So it is not the length. Several directions at once, a long curved piece, and the normalization over the whole image each push it back to triangle. In the training, everything thin was one straight line.

## 64. How do you decide the architecture, and how small can it get?

**Written:** December 24, 2026, before these trainings started. The question: how much downsampling, how many layers per step, how many parameters in each layer, how fine the output, do residual connections help, and how small
can it really get? We never tested our own choice: four convolutions with stride 2 and 16, 32, 64, 128 channels were the simplest encoder that worked. Every version was run for 60 steps before, only to see that it runs.

**Test.** The averaging network (98,436 parameters) with one thing changed at a time. 100,000 images, 15,000 steps with 100 images, three trainings each, and in every round all versions see the same images in the same order. Scored on 2,500
new images in each of four size groups. *Solved* as always: at most 2 px off (median) and at least 99% of the shapes correct in every size group, in all three trainings.
- *Grid:* the same four layers, only fewer or longer strides, so that 64, 32, 8 or 4 cells per side are left instead of 16. And five or six steps instead of four.
- *Layers per step:* 2, and 3, 5 or 9 (12, 20 and 36 layers in total), these three plain and with residual connections
- *Channels:* starting with 2, 4, 8 or 32 instead of 16 (1,724, 6,468, 25,028 and 390,404 parameters), and 56 in every layer
- *Filters:* 5 x 5, and separable ones as in MobileNet, with 16 (13,764 parameters) and 32 channels at the start (49,028)
- *The three smallest again, trained four times as long,* to tell "cannot" from "not finished"
- *The two smallest with only the center, and only the shape,* to see whether the two jobs take channels away from each other
- *Upsampling:* the map network (184,086 parameters) with an output of 16, 32, 64, 128 and 256 cells

**Prediction, and why.**
- *Grid:* 64, 32, 16 and 8 cells solve it, 4 do not. The center goes first, and with the smallest shapes, because a shape that lies inside one cell gets that cell's middle as its center. Then the miss should grow with the size of a cell compared to the shape.
- *Five and six steps:* solved, but the center is not better than with four.
- *Layers:* 12 layers solve it with and without residual connections, and residual ones bring less than 20% in the center. With 36 layers, the plain network needs at least twice as many steps to 95% correct, or does not solve it, and the residual one solves
  it. If it is about learning, as the ResNet paper says, its error on the training images is higher, too, and at the start less of the error reaches the first convolution than in the residual one.
- *Channels:* 8 at the start still solve it, at the latest with four times the training. 4 do not, even then. The shape category goes first, and with the smallest shapes. The center stays under 2 px even with 2 channels at the start.
- *One job only:* the smallest network gets at least 3 points more of the shapes correct when it does not have to find the center.
- *The same number of channels everywhere* and *5 x 5 filters* change the center by less than 30%, and both solve it.
- *Separable:* 32 channels solve it, 16 do not.
- *Upsampling:* from 32 cells on, it is solved. 256 cells are less than 20% closer than 64, and take at least twice as long to train.

**Refuted if** the plain network with 36 layers is as good as the residual one and learns as fast. Then residual connections are not needed here, as long as there is a normalization. And the guess about small networks is refuted if the center breaks first.

**Result:** open.

## 65. How many images with random colors until the shortcut is gone?

**Written:** December 24, 2026, after these trainings had started, but before any score was looked at (seen: the first 32 of 1,500 epochs, all still near guessing). The wish: "we shouldn't stop at 10% of the data having random colors we should go
until it's like 99% correct". Known from 18 and 24: with random colors in 1, 5 and 10% of the images, 43, 84 (one training) and 94% of the shapes are correct on images with random colors.

**Test.** The same training (1,500 epochs of 1,000 new images) with random colors in 20, 30 and 50% of them, three trainings each, and two more for 5%. If 50% does not reach 99%, also 75%. Scored like the others, on 4,000 images.

**Prediction.** From the video session: 97, 98 and over 99%. Mine: 97 to 98.5% with 20%, 98.5 to 99.5% with 30%, at least 99.5% with 50%. The two new trainings with 5% end within 4 points of 84%.

**Refuted if** 50% stays below 99%.

**Result** (December 24, 2026, 4,000 new images, three trainings each):

| Images with random colors | Shapes correct, random colors | Each training | Every shape in another one's color | The matching colors |
|---:|---:|---:|---:|---:|
| 1% (18) | 43% | | 1% | 100% |
| **5%** | **77%** | 84.4, 75.2, 72.1 | 35% | 99.9% |
| 10% (18) | 94% | | 73% | 99.9% |
| **20%** | **99.7%** | 99.75, 99.85, 99.58 | 97.6% | 100% |
| 30% | 99.9% | 99.90, 99.95, 99.92 | 99.5% | 100% |
| 50% | 100% | 100, 100, 100 | 99.9% | 100% |

- *20% at 97 to 98.5%:* no, better, 99.7%. *30% at 98.5 to 99.5%:* better, too, 99.9%. *50% at least 99.5%:* yes.
- *The two new trainings with 5% within 4 points of 84%:* no, 75 and 72%. The first one was a lucky one. The same training again on the other computer, with the same seed: 76.9%.

Not refuted. With the matching colors, all of them look perfect, even the one with 1%.

## 66. The hollow circle, once more: is it the tips of the triangles?

**Written:** December 24, 2026, when these trainings were just starting, before any of them had finished. The questions: "What if we only had big triangles or what if we increased the thickness of the hollow circle?"
Known from 63: a thin line gets the label that thin things had in the training, a ring stays a triangle most of the time. New, asked of the same networks without any training: a ring of 96 px is a triangle up to a line of 24 px in all three plain
networks, a rectangle at 40 px, and a circle only when the hole is almost gone. A straight bar is a rectangle from 20 px on.
What fits: a cell of the last grid sees 31 px. On a line of up to about 24 px it sees both edges of the line at once. In the training, two edges that close and not parallel only exist at the tips of the triangles. On thicker lines, a cell sees one edge only.

**Test.** As in 63 (100,000 images, 15,000 steps, three trainings each, its *plain* version is the comparison):
- *big_triangle:* triangles only from 80 to 128 px, the other shapes as always
- *rounded_triangle:* the same big triangles with rounded tips, so that nothing of them is thinner than 20 px
- *hollow_no_circle:* 1 in 5 rectangles and 1 in 5 triangles is hollow, with lines of any width; circles are always solid
- *hollow_all:* 1 in 5 of every shape is hollow
Asked: rings of 96 px with lines of 3 to 48 px, bars and bands without ends of 3 to 40 px, 200 images each, and hollow shapes from the generator.

**Prediction.** From the video session: with big triangles the ring stays a triangle, because they have thin tips, too. With hollow shapes but no hollow circle, it does not become a circle. With all three hollow, it does. Mine:
- *big_triangle:* rings with lines of 5 to 24 px at least 90% triangle.
- *rounded_triangle:* the same rings at most 50% triangle on average, and thin bars, too. If the tips are the reason, taking them away has to change the answer.
- *hollow_no_circle:* less than 30% circle for lines of 5 to 24 px.
- *hollow_all:* at least 98% circle at every width.

**Refuted if** the ring stays a triangle in more than 80% with rounded triangles. Then it is not the tips.

**Result** (December 24, 2026, three trainings each; the most frequent answer and its share in the three trainings; where they differ, R, C and T):

| Line of the ring | *plain* | *big_triangle* | *rounded_triangle* | *hollow_no_circle* | *hollow_all* |
|---|---|---|---|---|---|
| 3 px | triangle 100, 100, 100% | triangle 100, 100, 100% | rectangle 100, 100, 100% | triangle 100, 100, 100% | circle 100, 100, 100% |
| 5 px | triangle 100, 100, 100% | triangle 100, 100, 100% | rectangle 100, 100, 100% | triangle 100, 100, 100% | circle 100, 100, 100% |
| 8 px | triangle 100, 100, 100% | triangle 100, 100, 100% | rectangle 100, 100, 100% | triangle 100, 100, 100% | circle 100, 100, 100% |
| 12 px | triangle 100, 100, 100% | triangle 100, 100, 100% | rectangle 100, 100, 100% | triangle 86, 100, 100% | circle 100, 100, 100% |
| 16 px | triangle 100, 100, 100% | triangle 100, 100, 100% | R 100% / T 80% / R 100% | R 81% / T 98% / T 80% | circle 100, 100, 100% |
| 24 px | triangle 100, 100, 100% | triangle 100, 100, 100% | R 72% / T 100% / R 70% | rectangle 100, 100, 100% | circle 100, 100, 100% |
| 32 px | R 100% / T 82% / T 96% | triangle 100, 100, 100% | R 55% / T 100% / R 98% | rectangle 100, 100, 100% | circle 100, 100, 100% |
| 40 px | rectangle 100, 100, 100% | rectangle 60, 99, 89% | R 58% / T 100% / T 64% | rectangle 100, 100, 100% | circle 100, 100, 100% |
| 44 px | circle 100, 100, 90% | circle 81, 98, 100% | circle 98, 78, 90% | circle 100, 100, 98% | circle 100, 100, 100% |

Bars of 80 x 5 px: triangle in *plain* (100% each), rectangle with only big triangles (84, 71 and 20%, the third one says triangle in 68%) and with rounded ones (89, 96, 96%).

All predictions held:
- *big_triangle at least 90% triangle:* 100%, up to a line of 32 px.
- *rounded_triangle at most 50% triangle on average, and thin bars, too:* 19% for lines of 5 to 24 px, 0% for lines of 3 to 12 px and for bars. The ring becomes a rectangle.
- *hollow_no_circle less than 30% circle:* 0%. Hollow rectangles are 100% and hollow triangles at least 99% correct (thick outline), hollow circles 0%. "Hollow" does not carry over from one shape to another.
- *hollow_all at least 98% circle at every width:* 100%.

Not refuted: the two versions with big triangles only differ in the tips, and that decides whether a thin ring is a triangle. Thicker lines are less clear with rounded tips: one of the three trainings goes back to triangle from 16 px on.
Two things to keep in mind: both versions with big triangles get many small solid triangles wrong (33 to 80%), which they never saw. And why the ring then becomes a rectangle and not a circle is not tested. Measured by the video session: in the averaging
network, the votes for circle come from the filled inside of a circle, which a ring does not have.

## 67. Can small rectangles turn the hollow circle into a rectangle?

**Written:** December 24, 2026, before these trainings started. The question: "shouldn't we at least be able to get it to be a rectangle with small enough rectangles?" The thin ones in 63 were all at least 20 px long. Known from there: with them, a ring with a
line of 3 px is a rectangle in 84, 74 and 16%, one of 8 to 20 px never. Of 66, the first training of two versions was in: with big triangles only, a 5 px bar became a rectangle (84%), and the ring stayed a triangle (100%).

**Test.** As in 66, three trainings each:
- *small_rectangle:* 1 in 5 rectangles has both sides between 3 and 24 px
- *any_rectangle:* all rectangles have both sides between 3 and 128 px, so there are thin, short and tiny ones of every length

**Why it should work:** the network adds up what its cells see, and a short piece of a ring looks almost like a small rectangle. **Why it might not:** the two edges of a rectangle are parallel, however small it is. In a 31 px window, a ring of 96 px
bends by 2 to 3 px, and a small rectangle has corners.

**Prediction.** Rings with lines of 3 and 5 px become rectangles in more than half of the cases, on average over the three trainings, in at least one of the two versions. With lines of 12 to 24 px they stay triangles in more than half.

**Refuted if** the thin rings stay triangles in more than half of the cases in both versions. Then the size of the rectangles is not what was missing.

**Result** (December 24, 2026, three trainings each): **refuted, and my prediction with it.** In both versions, the ring stays a triangle in 100% of the cases, for every line from 3 to 24 px, in all three trainings. That is even more than with the thin rectangles of 63.

It is not that the networks do not know small rectangles: they get 98 to 100% of those from 3 to 24 px correct. And with *any_rectangle*, a straight bar of 80 px is a rectangle at every width from 3 px on, 100% each.

**So what is the difference between a small rectangle and a piece of a ring?** Asked afterwards of the finished networks, 200 images per question, share of rectangle in the three trainings (the rest is triangle):

| Line of 80 px length | *any_rectangle* | *thin_rectangle* (63) |
|---|---:|---:|
| 5 px wide, straight or bent with a radius of 200 px and more | 100, 100, 100% | 100, 100, 100% |
| bent with a radius of 70 px | 96, 92, 84% | 100, 98, 97% |
| bent with a radius of 48 px | 69, 76, 58% | 93, 90, 90% |
| bent with a radius of 30 px | 38, 53, 25% | 71, 69, 84% |
| straight, from 6 px at one end to 10 px at the other | 100, 100, 100% | 100, 100, 100% |
| straight, from 2 to 14 px | 39, 38, 56% | 83, 63, 78% |
| straight, from 0 to 16 px | 3, 5, 7% | 28, 11, 28% |

The more a line bends, or the more its two edges run towards each other, the more it is a triangle. The two edges of a rectangle are parallel, however small it is, and the more thin rectangles a network has seen, the better it knows that. In
the training, two edges that are close and not parallel only exist at the tip of a triangle (66). A single bent piece is not yet the whole ring: that one also has more line and every direction at once (63).

## 68. Several shapes and boxes: dense layers, soft-argmax or heatmap?

**Written:** December 24, 2026, before these trainings started (seen: a technical test with a 50th of the training, only to see that everything runs). The questions for the video about the three designs: what about several objects, "where the soft-max clearly has some issues", and "what if
we wanted boxes instead of points"? Known: trained on one shape and shown two circles, the soft-argmax points between them and the heatmap at one of them (measured by the video session, one training). With up to 3 small shapes, a heatmap gets everything correct in 100% of the images, dense
layers in 77% (43).

**Test.** The three designs of the series, now all with boxes. Shapes of 20 to 90 px that never overlap, 100,000 images, 15,000 steps, three trainings each, scored on 3,000 new images:
- *one:* exactly one shape. *upto5:* 1 to 5. *always3:* always 3 to place, a few find no room.
- *dense* and *average* (soft-argmax) get as many answers as there can be shapes, each with a certainty, and are matched to the shapes by the cheapest pairing in every step. The soft-argmax has one score map per answer. The *map* has one peak per shape and reads width and height there.
A shape counts as found within 8 px of its center.

**Prediction.** From the video session: the heatmap wins with 4 and 5 shapes, the fixed answers do best when the number is always the same, and with one shape the IoU of soft-argmax and heatmap is within 0.02. Mine:
- *one:* all three get at least 99% of the images completely correct. The soft-argmax is the closest to the center, at most 0.15 px, the heatmap 0.2 to 0.4 px. The IoU of all three within 0.03.
- *upto5:* the heatmap finds at least 99.5% and gets at least 97% of the images completely correct. The soft-argmax finds 85 to 97% and gets 50 to 80%, dense layers find 40 to 75% and get under 30%. Both lose more with every additional shape.
- *always3:* the soft-argmax gets more images correct than for the images with 3 shapes in *upto5*, the heatmap does not change.

**Refuted if** the soft-argmax with five answers gets as many images completely correct as the heatmap, within 3 points. Then several shapes are no reason against it.

**Result,** December 24, three trainings each, average of the three:

| | Center off (median) | IoU of the box | Images with everything correct | With 1 / 2 / 3 / 4 / 5 shapes |
|---|---:|---:|---:|---|
| *one*, dense layers | 0.21 px | 0.971 | 100% | |
| *one*, soft-argmax | **0.15 px** | 0.973 | 100% | |
| *one*, heatmap | 0.28 px | 0.966 | 99.9% | |
| *upto5*, dense layers | 2.7 px | 0.795 | 49% (52, 44, 50) | 91 / 71 / 48 / 24 / 7% |
| *upto5*, soft-argmax | 2.3 px | 0.771 | 54% (54, 52, 56) | 90 / 74 / 55 / 34 / 15% |
| *upto5*, heatmap | **0.48 px** | **0.942** | **99.0%** (99.3, 99.1, 98.6) | 100 / 100 / 100 / 99 / 97% |
| *always3*, dense layers | 3.1 px | 0.779 | 49% (47, 53, 48) | |
| *always3*, soft-argmax | 2.2 px | 0.775 | 64% (66, 60, 66) | |
| *always3*, heatmap | **0.44 px** | **0.947** | **99.3%** (99.3, 99.5, 99.1) | |

- *As predicted:* with one shape it does not matter for the box which one it is. With several, the heatmap wins clearly, and the others lose more with every shape. The soft-argmax gains 10 points if there are always three, the heatmap stays the same.
- *Wrong:* the soft-argmax with five answers finds only 76 to 79% of the shapes, not at least 85, and dense layers get 44 to 52% of the images completely correct, not less than 30. So the two are much closer than I thought. With one shape, two of three soft-argmax trainings are 0.16 px off, just above the 0.15 I had
  set as the limit. And dense layers gain nothing if the number of shapes is always the same.

**Why do several answers work so badly?** Found afterwards, without a prediction. Two circles turn around each other (24 turns, 60 angles each, three trainings each, trained on *upto5*). If they are identical, the image after half a turn is the same again, so the two answers have to have swapped on the way.

| Both circles found within 6 px | Identical | Two colors |
|---|---:|---:|
| Dense layers | 70, 58, 70% | 72, 63, 70% |
| Soft-argmax | **0, 0, 0%** | 95, 86, 99% |
| Heatmap | 100, 100, 100% | 100, 100, 100% |

Dense layers sort their answers by place. Where another answer takes over, about 9 times in half a turn, the worse one is 8 to 60 px off (60 is missing), and 3 to 4 px everywhere else. The soft-argmax sorts its answers by look, because a cell only knows what it sees and not where it is. So two identical circles
are the same to every answer, and in 85 to 90% of these images one answer points at the middle between them. A heatmap has nothing to sort: the place is the answer.

## 69. Ten shapes: when does a network beat a rule?

**Written:** December 24, 2026, before the network was trained and before the rule's full test. From the video series: "There is no way in my mind a rule doesn't loose when you have multiple objects like how are you going to get your rule to work for 10 objects." Seen before: the rule on 100 images of seven of the eight
cases, where it got 85% of the images completely correct with touching shapes in one color, and at least 97% in the others. And a quick test by the video session, in which ten separate shapes were no problem for the old rule.

**Test.** Always ten shapes of 20 to 40 px, turned at random, clearly visible (at least 70 levels from the background). Eight cases: separate or touching (heaps of shapes that share a few pixels), each in its own color or all in the same one, clean or with noise of 25 levels.
- *The rule* is written for this task: by color, or by foreground if all have one color, then touching shapes are separated by a watershed or by cutting at the dents of the outline. Three ways to remove noise. It gets the best of up to 378 settings for every case, chosen on 200 other images.
- *The network* is the map network of the reports (184,120 parameters), one for all eight cases, 100,000 images, 15,000 steps, three trainings.
Scored on 1,000 new images of every case. An image is correct if all ten shapes are found within 6 px, with the correct shape, and nothing else.

**Prediction.**
- Separate shapes: both at least 95% in all four cases, within 4 points of each other.
- Touching, own colors: both at least 90%.
- Touching, one color: the network wins, by at least 5 points clean and at least 15 with noise. The rule gets 75 to 90% and 40 to 75%, the network at least 88% and 80%.

**Refuted if** the rule is within 3 points of the network with touching shapes in one color and noise. Then even heaps of ten shapes are no reason for a network.

**Result (December 25, 2026): refuted. The rule wins in all eight cases.** Images with everything correct, for the network three trainings:

| | Rule | Network |
|---|---:|---:|
| Separate, clean (own colors / one color) | 100 / 100% | 92 to 98 / 93 to 97% |
| Separate, noise | 99.1 / 99.9% | 88 to 96 / 91 to 98% |
| Touching, own colors (clean / noise) | 100 / 98.9% | 54 to 75 / 50 to 74% |
| **Touching, one color (clean / noise)** | **85.7 / 80.2%** | **53 to 67 / 51 to 70%** |

I had expected the network to win the last row, with at least 88 and 80%. It finds 94.5 to 98% of the touching shapes, but with ten of them in every image, that is not enough. 77 gives it a second try, and 83 a third one.

## 70. A tiny network with our rules built in

**Written:** December 24, 2026, before the real trainings started (seen: a technical test with 300 steps, only to see that it runs). The question: "why can't we have a small neural network that is able to see more of the whole shape and learn our simple rules for finding shapes and centers?"
Known: our averaging network adds up small pieces of 31 px (63, 66), and that is why a turned ellipse is a rectangle and a hollow circle a triangle. The map network sees 191 to 255 px at once and makes the same mistakes (report 3). So seeing more is not enough: nothing in the training asks it to use
the whole shape.

**Test.** *measure*, 980 parameters: three small convolutions (3 x 3, 3 x 3, 1 x 1) give every pixel a share, whether it is on the shape. No label says so. Behind them, fixed measurements of all shares together: the center is their average position, and four numbers that stay the same when
a shape is moved, turned, stretched or enlarged. Checked beforehand with perfect shares: area over spread is 12.0 for every rectangle, 12.6 for every ellipse and 10.4 for every triangle. A tiny network with 131 parameters reads the shape from the four numbers. 100,000 images, 15,000 steps, three
trainings, the same images and scores as in 64. Compared with the networks of 64: 1,724 parameters, all learned, and the usual one with 98,436. Then the questions of 63 and 66.

**Prediction.**
- It solves the task (at most 2 px, at least 99% correct in every size group) in at least two of three trainings, and is at most 0.3 px off (median). The one with 1,724 learned parameters does not solve it.
- Turned ellipses, three times as long as wide: at least 95% circle at every angle, although it never saw a turned one. Circles with a jagged edge: at least 70% circle, where the usual network says rectangle in 100%.
- The hollow circle is still not a circle. Our rule makes that mistake, too: a thin ring fills only a fifth of its box.
- With noise, which it never saw, it is worse than the usual network: every pixel of the background that gets a share far away spoils the measurements.

**Refuted if** it does not solve the task in any training, or if turned ellipses are circles in less than half of the cases.

**Result,** December 24, three trainings. **It works, but two of my four predictions were wrong.**

| 980 parameters | Center off (median) | Shape correct, by size group |
|---|---:|---:|
| First training, solved | 0.08 to 0.10 px | 99.3 / 99.8 / 99.8 / 99.6% |
| Second training | 0.11 to 0.16 px | 98.7 / 99.4 / 99.4 / 98.9% |
| Third training | 0.12 to 0.14 px | 98.3 / 99.1 / 98.9 / 98.2% |

- *Wrong:* only one of three reaches 99% in every size group. The other two miss it by less than a point. The center is as good as predicted.
- *As predicted:* turned ellipses are circles at every angle, circles with a jagged edge, too, at least 99% each, in all three. The usual network, with 100 times the parameters, says rectangle.
- *Wrong:* the hollow circle is a circle in all three. But so is the hollow rectangle, in 87 to 100%, so this is the correct answer for the wrong reason (72).
- *As predicted:* with noise of 25 levels it fails, 1 to 6 px off and 38 to 48% of the shapes correct. The usual network, which never saw noise either, is 0.2 to 0.7 px off and gets 94 to 99% correct.

So a network can be tiny and look at the whole shape, if the measurement is built in. The comparison with 1,724 learned parameters follows with 64.

## 71. Is it YOLO, or its augmentations?

**Written:** December 24, 2026, before these trainings started. YOLO26n, trained from scratch on 1,000 images, gets 100% of the shapes correct and is 0.41 px off (54, one training). My prediction there was that nobody solves it from scratch with 1,000 images, so that is refuted. On the same images, our averaging network gets
46% of the shapes correct and EfficientNet-B0 86% (62, 55). But YOLO's default recipe changes every image each time it is shown (four images in one, size, place, saturation, brightness), and the others are only mirrored. It also takes four times as many steps and enlarges the images to 640 px.

**Test.** 1,000 images, from scratch, as long as before: YOLO26n with all of that switched off except mirroring (one training), and our averaging network (three trainings) and EfficientNet-B0 with our head (one) with the same changes as YOLO, except four images in one. And both of ours with 100 images.

**Prediction.**
- YOLO without its augmentations gets at least 10 points fewer shapes correct.
- Our network with them gets at least 85% instead of 46%, EfficientNet at least 95% instead of 86%.
- With 100 images, our network stays below 60%, even with them.

**Refuted if** YOLO without augmentations still gets at least 98%, or if our network gains less than 15 points. Then it is something else in YOLO.

**Result,** December 24: **refuted, it is something else in YOLO.** From scratch, shapes correct, average over the four sizes, and median distance to the center:

| | Only mirrored | With YOLO's changes |
|---|---:|---:|
| YOLO26n, 1,000 images (one training) | **98.6%, 0.52 px** | 100%, 0.41 px |
| EfficientNet-B0 with our head, 1,000 images (three trainings) | 87% (86, 88, 86), 1.2 px | **97.0%** (96.4, 97.2, 97.4), **0.8 px** |
| EfficientNet-B0 with our head, 100 images (three trainings) | 47% (47, 45, 47) | **86%** (88, 81, 90), 1.0 px |
| Ours, 1,000 images (three trainings) | 46% (45, 44, 49), 0.9 px | 54% (48, 51, 62), 0.4 px |
| Ours, 100 images (three trainings) | 36%, 2.2 px | 37%, 0.5 px |

YOLO's changes here include the four images in one, the others get only size, place and color.

- *Wrong:* YOLO loses 1.4 points without them, not at least 10. Our network gains 8 points, not 40. So with 1,000 images, its lead over ours has little to do with augmentation.
- *As predicted:* EfficientNet gets above 95%, and with 100 images our network stays below 60%.
- What the changes always improve is the center: ours is two to four times as close with them.

What is left: YOLO's design, 25 times as many parameters, and images enlarged to 640 px. 79 and 80 take that apart. (*Corrected on December 25:* I had written that YOLO also takes four times as many steps, because its batches have 16 images. It collects the gradients of four batches first, so it updates its weights after 64 images, like our networks.)

## 72. Can the tiny network learn hollow shapes and noise, too?

**Written:** December 24, 2026, before these trainings started. Known from the first of the three trainings of 70: it solves the task with 980 parameters, turned ellipses and jagged circles are circles in 100%, and the hollow circle is one, too, which I had not expected. But hollow rectangles are circles in 96 to 99%, so
everything hollow is a circle to it. The reason can be calculated: one of the four numbers says how heavy the ends of a shape are, 5.3 for a solid circle, 5.6 for a rectangle and 6.4 for a triangle. With an outline of 5 px it is 4.0 for a circle and 4.2 for a rectangle, both on the far side of the circle. And with
noise of 25 levels it is 5.5 px off and never says circle correctly.

**Test.** The same network, three trainings each: 1 in 5 images with a hollow shape (*hollow*), half of the images with noise of 25 levels (*noise*), and both. 1,000 questions per shape: solid, hollow, with noise, and hollow with noise.

**Prediction.**
- *hollow*: hollow circles, rectangles and triangles at least 95% correct in at least two of three trainings, solid shapes still at least 98%. The numbers for it are there, 980 parameters are enough.
- *noise*: shapes with noise at least 90% correct and at most 1 px off. Clean ones get a little worse, but stay at least 97% correct.
- *both*: hollow shapes in noise stay below 90%. The first two convolutions only see 5 px, and thin lines disappear in the noise.

**Refuted if** *hollow* names hollow rectangles correctly in less than 80%. Then the numbers I built in are not enough.

**Result (December 25, 2026): refuted. Showing it hollow shapes made this network worse.** Correct in %, rectangle / circle / triangle, three trainings each:

| Trained on | Solid | Hollow | With noise | Hollow in noise |
|---|---|---|---|---|
| *hollow* | 88/86/87, 99/43/100, 100/80/100 | **45/64/87, 28/91/100, 51/92/100** | | |
| *noise* | 100/98/99, 100/96/97, 100/95/96 | | 100/98/99, 98/93/97, 99/95/98 | |
| *both* | 100/56/97, 94/32/96, 100/98/98 | 18/93/96, 19/90/95, 17/95/96 | 99/45/98, 94/32/97, 99/95/99 | 18/90/96, 21/88/96, 18/95/98 |

- *hollow, at least 95% of the hollow shapes and 98% of the solid ones:* no. It gets 28 to 51% of the hollow rectangles, and loses solid shapes that it could tell apart before.
- *noise, at least 90% with noise:* yes, 93 to 100%, and the clean ones stay at 95 to 100%.
- *both, hollow shapes in noise below 90%:* yes, because of the rectangles.

The reason was a mistake in one of the four numbers I had built in, not the size of the network: 74 finds and removes it.

## 73. How close may two shapes be for a heatmap?

**Written:** December 24, 2026, before these trainings started. Known: the heatmap networks of 68, trained on 1 to 5 shapes that never overlap, find two overlapping circles of 24 px in two colors in 0% of the images up to 20 px between the centers, in 3 to 5% at 24 px and 97 to 98% at 32 px. By design,
two peaks only need two cells between them, 8 px. In the training, the target around every center is a Gaussian with a sigma of 1.5 cells, 6 px.

**Test.** The same network, 1 to 5 shapes that may cover each other by up to 60%, 100,000 images, 15,000 steps, three trainings. Then the same question: two circles, 100 images per distance, both found.

**Prediction.** At 24 and 20 px, both are found in at least 90%, at 16 px in at least 80%, at 12 px in 30 to 80%, at 8 px in less than 20%.

**Refuted if** at 20 px less than half are found. Then it isn't the training images, but the design.

**Result,** December 24, three trainings: **refuted.** Both circles found, 100 images per distance:

| Between the centers | 24 px circles, trained without overlaps | Trained with overlaps | 40 px circles, trained with overlaps |
|---:|---:|---:|---:|
| 16 px | 0% | 0, 0, 0% | 2, 4, 4% |
| 20 px | 0% | 3, 2, 1% | 21, 17, 11% |
| 24 px | 3 to 5% | 57, 54, 49% | 75, 75, 83% |
| 32 px | 97 to 98% | 100, 100, 99% | 100, 100, 100% |

The images of 1 to 5 overlapping shapes are completely correct in 84, 84 and 86%, with five shapes in 56 to 59%.

*What happens there, looked at afterwards:* the second peak is not too weak, it is missing. At 12 to 20 px there is one strong peak (0.85 to 0.91), and in 86 to 99% of the images it lies in the middle between the two centers. So a heatmap takes the average, too, if two shapes are close enough.

*But the test was not good enough to blame the design.* I had not checked how often such pairs occur in the training. Of 8,000 training images, only 3 have two shapes of up to 40 px with less than 20 px between their centers. Next test: 75.

## 74. The tiny network, corrected: how brightly it marks a shape must not matter

**Written:** December 24, 2026, before these trainings started. Known: the first training of 72 with hollow shapes. It gets worse instead of better, 87% of the solid shapes correct instead of 99%, and 45% of the hollow rectangles. I looked for the reason in two steps:
1. *Are the four numbers enough?* With perfect pixels (60,000 drawn shapes, 1 in 5 hollow), the same small reader, 4 to 16 to 3, gets 100% of all shapes correct, solid and hollow. So they are.
2. *How does the network mark the pixels?* It finds them well, although no label says which ones they are: usually less than 1% of the weight of a solid shape lies outside. But it marks some colors with a share of 0.02 and others with 0.9. My first number adds the shares up as an area. A circle marked with 0.3
instead of 1 gets -8.3 instead of 0.96. So this number was useless, and that was my mistake, not a limit of the idea. Solid shapes can do without it, hollow ones can't.

**Test.** The same 980 parameters. Every share is divided by the strongest one in its image, and the area is (sum of m)² / (sum of m²), which is the number of pixels for any brightness. Trained on solid shapes only (*plain*), with 1 in 5 hollow, with noise in half of the images, and with both, three trainings each.

**Prediction.**
- *plain* solves the task in all three trainings, not only in one.
- *hollow*: hollow circles, rectangles and triangles at least 95% correct, solid ones at least 98%, in at least two of three.
- *both*: solid shapes with and without noise at least 97% correct. Hollow shapes in noise at least 80%.

**Refuted if** *hollow* still gets less than 80% of the hollow rectangles correct. Then the brightness was not the reason.

**Result (December 25, 2026): not refuted. The brightness was the reason. But not every training is perfect.** Correct in %, rectangle / circle / triangle, three trainings each:

| Trained on | Solid | Hollow | With noise | Hollow in noise | Solved |
|---|---|---|---|---|---:|
| *plain* | 99/98/100, 100/100/100, 100/100/100 | | | | 2 of 3 |
| *hollow* | 100/96/100, 100/99/100, 100/99/100 | 98/95/100, 96/94/100, 99/98/100 | | | 2 of 3 |
| *noise* | 99/99/100, 99/99/100, 100/100/100 | | 98/92/99, 97/94/99, 100/98/100 | | 3 of 3 |
| *both* | 98/97/100, 100/100/100, 100/98/100 | 92/90/100, 90/85/100, 98/91/100 | 95/85/99, 99/92/100, 97/89/100 | 91/82/99, 90/78/100, 93/80/99 | 1 of 3 |

- *plain solves the task in all three trainings:* no, in two. The third one misses it narrowly, 98.5 to 99.1% in the four size groups.
- *hollow, hollow shapes at least 95% and solid ones at least 98%, in at least two of three:* each part for itself, yes. Both together only in one: the first training has 96% of the solid circles, the second 94% of the hollow ones. With the old way to add up the shares it was 45% of the hollow rectangles.
- *both, solid shapes with and without noise at least 97%:* without noise yes, with noise no. Circles in noise are the hardest ones, 85 to 92%.
- *both, hollow shapes in noise at least 80%:* nearly. One training has 78% of the circles.

## 75. How close may two shapes be, if the training is full of close pairs?

**Written:** December 24, 2026, before these trainings started. Known: 73. By design, two peaks only need two cells between them, 8 px, and the targets of two centers 12 px apart still have two separate peaks.

**Test.** The same heatmap network, 100,000 images, 15,000 steps, three trainings. 1 to 5 shapes of 20 to 60 px in different colors. 6 of 10 are put 6 to 30 px from the center of another one, and at least 30% of every shape stays visible. Almost a quarter of all pairs are less than 20 px apart. Then the same
question as in 73.

**Prediction.** Both circles of 24 px are found in at least 90% at 20 px, at least 80% at 16 px, 40 to 80% at 12 px and less than 20% at 8 px.

**Refuted if** less than half are found at 16 px. Then it really is the design: the network shrinks the image to 4 x 4 cells and may lose which of two close shapes is where.

**Result,** December 24, three trainings: **refuted, it is the design.** Both circles found, 100 images per distance:

| Between the centers | 24 px circles | 40 px circles |
|---:|---:|---:|
| 12 px | 0, 0, 1% | 3, 7, 4% |
| 16 px | 4, 7, 10% | 43, 54, 60% |
| 20 px | 63, 70, 66% | 96, 95, 98% |
| 24 px | 100, 99, 100% | 100, 100, 100% |

A training full of close pairs helps a lot, at 20 px from about 2 to 66% and at 24 px from 53 to 100%. But below 16 px the heatmap still gives one peak for two small shapes, far above the 8 px its cells would allow. So the limit is not the cells, and it is not only the training either. What it is, is open: the body that shrinks the image to
4 x 4 cells, or the width of the Gaussian targets.

*Measured again on December 25, 2026, with 400 new pairs per distance (the first test kept no file):* 24 px circles: 0% at 12 px, 7% (4, 7, 11) at 16, 70% (61, 72, 78) at 20 and 99% (99, 99, 99) at 24 px. 40 px circles: 4, 54, 96 and 100%. Without close pairs in the training, the 24 px circles need 32 px for 96%.

## 76. Is it the technique, or the network below it?

**Written:** December 24, 2026, before these trainings started (seen: a technical test with 90 steps, only to see that everything runs). An objection of the video session to 68, and a good one: the dense layers and the soft-argmax sit on four convolutions, the heatmap on six and four back up. So 49, 54 and 99% compare the
technique and the body at the same time.

**Test.** The same images, training and scores as *upto5* in 68, three trainings each.
- *dense_big*, *average_big*: dense layers and soft-argmax on the body of the heatmap network.
- *map_small*: the heatmap directly on the four convolutions of the other two, 16 x 16 cells. Every cell sees 31 px, the shapes are up to 90 px large.
- *average_xy*, *average_xy2*: the soft-argmax of 68, but every cell also knows its position, as two more channels before the score maps, directly or with a layer of 64 units in between. If it sorts its answers by look (68), this should let it tell two identical circles apart.
- *map_softmax*: the heatmap network, but all cells share a sum of 1 instead of having a sigmoid each.

**Prediction.** Images with everything correct:
- *average_big* 60 to 85%, *dense_big* 50 to 75%. Both gain from the bigger body, and both stay at least 10 points behind the heatmap.
- *map_small* 10 to 50%. That is no argument against the technique: a cell in the middle of a large shape sees only its color and can't know that it is the middle.
- *average_xy2* 60 to 80%, *average_xy* a little less. Two identical circles that turn around each other are found in more than 60% (the video session's guess for this remedy) instead of 0%.
- *map_softmax* 95 to 99%. If the training has several shapes, the shared sum costs little.

**Refuted if** *average_big* or *dense_big* gets within 3 points of the heatmap. Then the body made the difference in 68, and not the technique.

**Result (December 25, 2026): not refuted. The technique makes the difference, but a bit more than half of the gap came from the body.** Images with everything correct, three trainings each:

| | On four convolutions (68) | On the body of the heatmap network | With five shapes in the image |
|---|---:|---:|---:|
| Dense layers | 49% | **79%** (77.1, 79.5, 79.7) | 42% |
| Soft-argmax | 54% | **78%** (80.5, 67.6, 85.3) | 48% |
| Heatmap | 11% (10.4, 10.7, 10.6) | **99%** | 97% |
| Heatmap with one shared sum | | 98.4% (98.6, 98.1, 98.3) | 95% |

- *average_big 60 to 85%, dense_big 50 to 75%, both at least 10 points behind:* yes, except that the dense layers do better than I expected. Both stay 20 points behind and are level with each other. The IoU is 0.82 and 0.84, against 0.94.
- *map_small 10 to 50%:* yes, at the very bottom. The technique alone does nothing if a cell can't see the shape.
- *average_xy2 60 to 80%, average_xy a little less:* no. 52% (51.8, 48.5, 56.9) and 57% (59.4, 55.3, 57.3), against 54% without the position. Knowing the position doesn't help.
- *Two identical circles, found in more than 60%:* no. 0% in all three trainings of *average_xy*, 19, 8 and 3% of *average_xy2*. On the bigger body, 93, 96 and 97% for the soft-argmax and 98, 99 and 96% for the dense layers. So what it takes is a cell that sees both circles, not a cell that knows
where it is.
- *map_softmax 95 to 99%:* yes.

The soft-argmax varies a lot from training to training, so it and the dense layers got two more. With all five: **soft-argmax 77%** (80.5, 67.6, 85.3, 78.2, 72.6), **dense layers 79%** (77.1, 79.5, 79.7, 78.8, 79.5). With five shapes in the image, it is 44% and 43% instead of the 48 and 42% in the table.

**Does it depend on the learning rate? (December 25, 2026)** 102 showed that one rate for everybody can be unfair, so all three got others. Images with everything correct, on the same test images as above:

| Learning rate | Dense layers | Soft-argmax | Heatmap |
|---|---:|---:|---:|
| 3e-4 (one training) | 57% | 76% | 97% |
| 1e-3 (as above) | **79%** (five) | **77%** (five) | **99%** |
| 3e-3 (three trainings) | 79% (78.5, 79.0, 78.8) | 65% (86.7, 30.0, 79.0) | 99% (99.2, 99.2, 99.3) |
| 1e-2 (one training) | 69% | 77% | 98% |

The first trainings again on 3,000 separate images, never used for training or testing, to choose the rate properly (3e-4, 1e-3, 3e-3, 1e-2): dense layers 55, 77.3, 77.4 and 68%, soft-argmax 75, 79, 86 and 75%, heatmap 97, 99.2, 98.9 and 98%. So 1e-3 is the choice for the heatmap and as good as any for the dense layers. For the soft-argmax it
would be 3e-3, but that rate failed in one of three trainings (87, 30, 79%, 65% on average), so it keeps the rate next to it, 1e-3.

The result holds at every rate. The worst heatmap training of all has 96.8%, the best one of the other two techniques 86.7%. For the soft-argmax, the higher rate gave the best single training and also by far the worst one, so 1e-3 stays.

## 77. Ten shapes: a second try for the network

**Written:** December 24, 2026, before these trainings started. Known: the first of the three trainings of 69. The rule wins in all eight cases. With touching shapes in one color it gets 85.7% (clean) and 80.2% (noise) of the images completely correct, the network 53.2 and 50.7%. The network names 99.7% of the shapes it finds
correctly, but finds only 95% of the touching ones, and 73 showed that it merges shapes whose centers are close. The rule had been improved for this task and got the best of up to 378 settings for every case. The network got one try.

**Test.** The same images and tests. One training each: *long* (four times the training), *wide* (twice the channels, 733,800 parameters), *fine* (128 x 128 cells instead of 64 x 64), *skip* (skip connections from the way down to the way up), *fine+skip*. The best one gets two more trainings.

**Prediction.** Touching shapes in one color: *wide* and *skip* 60 to 80%, *long* and *fine* 70 to 90%, *fine+skip* is the best one, with at least 90% clean and 85% with noise. So it beats the rule there. With separate shapes it gets at least 98%, about as good as the rule.

**Refuted if** none of the five beats the rule on touching shapes in one color, clean or with noise.

**Result (December 25, 2026): not refuted, but only just. The longer training beats the rule on touching shapes in one color.** Images with everything correct, one training each:

| | Clean | Noise | Separate shapes |
|---|---:|---:|---:|
| Rule | 85.7% | 80.2% | 99.1 to 100% |
| First try (three trainings) | 53 to 67% | 51 to 70% | 88 to 98% |
| *long* | **88.3%** | **85.7%** | 98.2 to 99.5% |
| *skip* | 86.9% | 83.5% | 98.1 to 99.1% |
| *wide* | 83.9% | 83.8% | 98.5 to 99.6% |
| *fine+skip* | 75.3% | 71.7% | 92.5 to 96.7% |
| *fine* | 50.8% | 50.6% | 92.3 to 94.5% |

- *long* 70 to 90%: yes. *wide* and *skip* 60 to 80%: no, both are better.
- *fine* 70 to 90%, and *fine+skip* the best one with at least 90%: no. The finer grid doesn't help at all, it makes things worse.
- On 1,000 images, a difference of 3 points can be chance. So clean, *long* and *skip* are level with the rule, and with noise, *long* is ahead. (Of the first version of the rule. A better one is tested in 93.)
- Touching shapes in their own colors stay with the rule: 100%, against 89% at best.

## 78. Heaps of touching shapes in one color: where does the rule give up?

**Written:** December 24, 2026, before the first result (seen: some of the images). The question comes from the video session.

**Test.** 1 to 30 shapes of 20 to 40 px in one heap, each touching at least one other, all in the same color, half of the images with noise of 25 levels. One network, trained on 100,000 of these images, with the best version of 77, three trainings. Tested on 1,000 images each with exactly 2, 5, 10, 20 and 30 shapes, clean and
with noise. The rule of 69 gets the best of its settings for each of the ten tests, chosen on 200 other images.

**Prediction.** Images with everything correct, clean:

| Shapes | 2 | 5 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|
| Rule | 97% | 91% | 78% | 50% | 25% |
| Network | 98% | 95% | 88% | 75% | 60% |

The rule loses 3 to 10 points more with noise, the network at most 3. They are level at 2 shapes, and the network is ahead from 10 on.

**Refuted if** the rule is still ahead with 20 or 30 shapes.

**Result (December 25, 2026): not refuted, the network is ahead with every number of shapes,** see the table in 83. The first version of the rule gets 98.5, 90.9, 74.9, 49.0 and 27.2% clean and 98.1, 89.7, 71.2, 42.4 and 22.4% with noise. **These numbers say little about rules in general:** this rule has a gap that gets worse with every shape. See 93 for a better one.

## 79. Each of YOLO's augmentations on its own

**Written:** December 24, 2026, before these trainings started, except for two of 71, which had just been scored: our averaging network with YOLO's changes of size, position and color (no mosaic) gets 48 and 51% of the shapes correct with 1,000 images, instead of 46% without. The center gets more than twice as close. So my
prediction in 71, at least 85%, is wrong. The question behind this one: are some of YOLO's benefits just augmentations that people don't realize they could do on their own?

**Test.** One basis for all: images are only mirrored. Then one group of YOLO's default augmentations at a time, with its default strength: *mosaic* (four images in one), *scale* (0.5 to 1.5 times as large, moved by up to 10%), *colors* (saturation up to 70%, brightness up to 40%, hue only 1.5%), and all of them.
- YOLO26n from scratch with 100 and 1,000 images, one training each. Only mirrored also with 10,000 images, and pretrained with all three numbers.
- Our averaging network with 100 and 1,000 images, three trainings each, *scale*, *colors* and both. It gives one answer per image, so mosaic is not possible. Both also with 10,000 images.

**Prediction.** Shapes correct:
- YOLO from scratch, only mirrored: 40 to 70% with 100 images (86% with everything), 85 to 98% with 1,000 (100%), at least 99% with 10,000. Pretrained, it loses less than 5 points with 100 images.
- The mosaic helps YOLO the most, because it puts four shapes into every image and makes them smaller. Alone it brings back at least half of what is lost with 100 images.
- For our network, *colors* helps the shapes more than *scale*, and *scale* helps the center more. Neither gets it above 60% with 1,000 images. What it lacks are other hues: with a random hue, 3,000 images in random colors get 99.3% instead of 84% (38, 39), and YOLO's default changes the hue by only 1.5%.

**Refuted if** YOLO with only mirroring stays within 2 points of the full recipe with 100 images. Then its lead has nothing to do with augmentation.

**Result:** open.

## 80. Our network, as large as YOLO

**Written:** December 24, 2026, before these trainings started. The question: YOLO26n has 2.5 million parameters, ours 98,436. How do they compare at the same size? Known: from scratch with 100, 1,000 and 10,000 images, YOLO gets 86, 100 and 100% of the shapes correct, with all its augmentations (one training each), ours 36, 46 and
97.5%, only mirrored (62, three trainings).

**Test.** The same soft-argmax head on four bodies, the same images, 100, 1,000 and 10,000 of them, once only mirrored and once with YOLO's changes of size, position and color, three trainings each:

| | Every cell sees 31 px | Every cell sees the whole shape (six steps down, four up) |
|---|---|---|
| Small | *ours* | *ours_deep*, about 0.2 million parameters |
| As large as YOLO, about 2.5 million | *ours_wide* | *ours_deepwide* |

YOLO is the comparison, only mirrored (79) and with everything. It enlarges the images from 256 to 640 px, so it also runs at 256 px, only mirrored, with 100 and 1,000 images.

**Prediction.** Shapes correct with 1,000 images, only mirrored:
- *ours_wide* 45 to 60%: more channels alone hardly help. *ours_deep* 55 to 80%, *ours_deepwide* 60 to 85%. So seeing more counts more than being larger.
- With YOLO's changes, *ours_deepwide* gets 85 to 97%, and with 10,000 images at least 99%.
- YOLO, only mirrored, stays ahead of all four with 1,000 images, by at least 5 points.
- At 256 px, YOLO is worse than at 640 px, by at least twice the distance to the center.

**Refuted if** *ours_deepwide* reaches YOLO within 2 points under the same conditions with 1,000 images. Then it was the size, and nothing about YOLO's design.

**Result so far (December 25, 2026), our four networks, three trainings each; YOLO follows with 79.** Shapes correct on average over the four sizes, and median distance to the center:

| | 100 images | 1,000 images | 10,000 images |
|---|---:|---:|---:|
| *ours* (62), only mirrored | 36% | 46% | 97.5% |
| *ours_wide*, only mirrored | 36%, 1.4 px | 41%, 0.4 px | 98.3% (98.2, 98.4, 98.3), 0.2 px |
| *ours_deep*, only mirrored | 38%, 2.5 px | 41%, 1.2 px | 97.0% (97.2, 97.4, 96.4), 0.4 px |
| *ours_deepwide*, only mirrored | 38%, 1.7 px | 41%, 0.5 px | 90.9% (91.0, 91.1, 90.6), 0.3 px |
| *ours*, YOLO's changes | 37%, 0.5 px | 54%, 0.4 px | 96% (94, 95, 99), 0.4 px |
| *ours_wide*, YOLO's changes | 35%, 0.3 px | 43%, 0.2 px | 95% (92, 97, 96), 0.4 px |
| *ours_deep*, YOLO's changes | 37%, 0.8 px | 39%, 0.5 px | 48% (51, 45, 47), 0.4 px |
| *ours_deepwide*, YOLO's changes | 39%, 0.5 px | 39%, 0.6 px | 42% (42, 42, 41), 0.4 px |

All my numbers for 1,000 images were wrong: neither more channels nor seeing the whole shape helps, and with YOLO's changes the two deep ones hardly get past guessing. **This is a statement about this short training, not about these networks.** They see 100,000 or 300,000 images, and their error for the
shape has hardly moved by then. With a full-length training, see 92.

## 81. Does the main point of the data study hold for more than colors?

**Written:** December 24, 2026, before these trainings started. The question comes from the video session. In 38 to 53, "similar" always meant that the color gave the shape away.

**Test.** The averaging network of the data study, 15,000 steps, three trainings each. 1,000 diverse images and 99,000 that are similar in one thing, all in random colors: *size* (20 to 40 px instead of 20 to 128), *place* (all centers in the left 30%), *rotation* (rectangles and triangles always upright). Tested on diverse images.
For each: nothing done, not a single diverse image, 10,000 diverse ones added, the diverse ones in 30% of every batch, and every image moved (turned, zoomed and shifted at random, half of the images each), with and without diverse images. *Place* also with dense layers.

**Prediction.** Shapes correct, unless it says px:
- *place*: harmless for this network, at least 99% and less than 0.3 px off even without a single diverse image, because its weights are the same everywhere. Dense layers with 1,000 diverse images are more than 5 px off, and moving the images brings them below 1 px.
- *rotation*: 85 to 97% with nothing done, 60 to 80% without any diverse image. Moving gets at least 99%.
- *size*: 80 to 95% with nothing done, 50 to 75% without any diverse image. Moving gets at least 98%.
- In all three, moving helps at least as much as 10,000 new diverse images. So the main point holds: find out what is missing, then add exactly that.

**Refuted if** moving stays more than 3 points behind 10,000 diverse images for size or rotation.

**Result (December 25, 2026): not refuted. How much similar images hurt depends on what is similar. The fitting augmentation repairs it every time.** Shapes correct on diverse images, 1,000 diverse and 99,000 similar, averages of three trainings with a learning rate of 1e-3:

| Similar in | Nothing done | Not one diverse image | 10,000 diverse ones added | Diverse ones in 30% of every batch | Moved | Moved, not one diverse image |
|---|---:|---:|---:|---:|---:|---:|
| Color (39, 52) | 44% | | 95% | 55% (half) | | 100% (hue) |
| Rotation, always upright | 87% (87, 89, 86) | 64% | 99.9% | 95% | **99.9%** | **100%** |
| Size, all small | 98.9% (99, 99, 99) | 48% | 99.9% | 95% | 99.7% | 80% |
| Place, all on the left | 100% | 99.9% | 100% | 100% | 100% | 100% |
| Place, dense layers | 92%, 1.5 px | | 99.1%, 0.5 px | | 98.5%, 0.3 px | |

- *Place harmless for this network:* yes, 0.1 px off even without a single diverse image. *Dense layers more than 5 px off:* no, only 1.5 px, but moving brings them below 1 px, as expected.
- *Rotation 85 to 97% with nothing done, 60 to 80% without diverse images, moving at least 99%:* yes.
- *Size 80 to 95% with nothing done:* no, better. 1,000 images with other sizes are nearly enough. Without any, 48%, just below the 50 to 75 I expected. Moving at least 98%: yes.
- *Moving helps at least as much as 10,000 new diverse images:* yes, within 0.2 points.
- Not predicted: showing the diverse ones more often makes it worse for size (95 instead of 99%). The same 1,000 images are learned by heart.
- Zooming by up to two times can't turn 20 to 40 px into 128. So without a single diverse image, moving only gets to 80% for size. The augmentation has to cover what is missing.

The learning rate was the same for all, and 102 showed that this can matter. The main ones are being repeated with the best rate.

## 82. The same body for everything, and sorting instead of pairing

**Written:** December 24, 2026, before these trainings started. Known: two of three rounds of 76. On the body of the heatmap network, with 1 to 5 shapes, dense layers get 77 and 80% of the images completely correct, the soft-argmax 81 and 68%, the heatmap 99% (68). The ideas come from the video session.

**Test.** Same body, same images, training and scores as in 68, three trainings each: dense layers and soft-argmax for exactly *one* shape and for *always three*. And for 1 to 5 shapes without any pairing: answer 1 is responsible for the shape furthest to the left, answer 2 for the next one (*sorted*).

**Prediction.** Completely correct:
- *one*: at least 99.5% for both, and the soft-argmax at most 0.2 px off, the dense layers at most 0.3.
- *always three*: dense layers and soft-argmax 75 to 90%.
- *sorted* helps the dense layers by 0 to 8 points and hurts the soft-argmax. If the pairing were the problem, sorting would fix it. But two shapes one above the other change places when one of them moves by a pixel, so sorting has jumps, too.

**Refuted if** *sorted* gets either of them to at least 95%. Then the pairing was the problem all along.

**Result (December 25, 2026): not refuted. Sorting doesn't help, so the pairing is not the problem.** Images with everything correct, all on the body of the heatmap network, three trainings each:

| | One shape | Always three | 1 to 5, paired (76) | 1 to 5, sorted |
|---|---:|---:|---:|---:|
| Dense layers | 100%, 0.16 px | **90.5%** (90.6, 90.8, 90.1) | 79% (77, 80, 80) | 64% (64, 63, 64) |
| Soft-argmax | 100%, 0.14 px | 59% (**24**, 74, 77) | 78% (81, 68, 85) | 78% (81, 68, 85) |
| Heatmap (68) | 99.9%, 0.28 px | 99.3% | 99.0% | |

- *One:* yes, both 100% in all three trainings, 0.14 and 0.16 px off.
- *Always three, 75 to 90%:* the dense layers just above that. The soft-argmax no, below 80% in all three. One of its trainings went badly wrong, with only 72% of the shapes named correctly.
- The columns have different numbers of shapes. Next to the images with exactly three shapes in the training with 1 to 5, a fixed number helps the dense layers by 3 points (87% there), and the soft-argmax does worse in two of three trainings (85, 68, 87% there).
- *Sorted helps the dense layers by 0 to 8 points and hurts the soft-argmax:* no, the other way round. It costs the dense layers 15 points and changes nothing for the soft-argmax.
- Which of its trainings are good or bad is the same with and without sorting. So for the soft-argmax, a lot depends on the random weights at the start.

## 83. Ten shapes and heaps: everything that helped, together

**Written:** December 24, 2026, before these trainings started. Known: the second try of 77, one training each. Touching shapes in one color, clean and with noise: *long* 88 and 86%, *skip* 87 and 84%, *wide* 84 and 84%, *fine+skip* 75 and 72%, *fine* 51 and 51%, the rule 86 and 80%. Three trainings of the first try: 53 to 67 and 51 to 70%.

**Test.** *wide+skip+long* on the ten shapes of 69 and on the heaps of 78, three trainings each.

**Prediction.** Ten touching shapes in one color: at least 95% clean and 93% with noise. In the heaps, clean: 2 shapes 99%, 5 shapes 98%, 10 shapes 94%, 20 shapes 85%, 30 shapes 72%, and at most 4 points less with noise. The rule gets 98.5, 91, 75, 49 and 27% there.

**Refuted if** the rule is ahead with 10 or more shapes.

**Result for the heaps (December 25, 2026): not refuted. The network is ahead, but not by much once the rule is as good as we could make it.** Images with everything correct, clean / with noise, three trainings, next to the second version of the rule (93):

| Shapes in the heap | 2 | 5 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|
| Rule, second version | 99.7 / 99.0 | 98.6 / 98.2 | 96.8 / 95.4 | 94.1 / 91.9 | 89.4 / 85.0 |
| **Network, average** | **99.8 / 99.7** | **99.4 / 98.8** | **98.5 / 97.3** | **96.4 / 94.1** | **93.0 / 89.6** |
| The three trainings, clean | 99.7, 99.7, 100 | 99.5, 99.2, 99.4 | 98.8, 98.6, 98.1 | 96.5, 96.2, 96.4 | 92.2, 92.9, 93.9 |
| The three trainings, noise | 99.7, 99.5, 100 | 98.9, 98.7, 98.9 | 98.2, 96.8, 97.0 | 94.0, 94.0, 94.2 | 88.9, 89.1, 90.9 |

- It does better than I expected, by 5 points with 10 shapes and by 21 with 30.
- *At most 4 points less with noise:* yes, 3.4 at most.
- Correct per shape with 30 clean ones: 99.4% for the rule, 99.8% for the network. In an image with 30 of them, that is the difference between 89 and 93%.

The ten shapes of 69: 97.7% clean and 95.4% with noise (one training so far), level with the rule at 97.1 and 96.2%.

## 84. Does YOLO only see more pixels?

**Written:** December 24, 2026, before these trainings started. YOLO enlarges our images from 256 to 640 px. The question comes from the video session.

**Test.** Our small network (*ours*) and the one that sees the whole shape (*ours_deep*) with images enlarged to 640 px, 1,000 images, only mirrored, three trainings each. YOLO at 256 px is part of 80.

**Prediction.** *ours* gets worse in the shapes, 38 to 46% instead of 46: a cell still sees 31 px, but that is now only 12 px of the image. *ours_deep* changes by less than 8 points. Enlarging adds no information. The center gets a little closer for both.

**Refuted if** either of them gains more than 15 points.

**Result (December 25, 2026): refuted. For the network that sees the whole shape, enlarging the images makes a huge difference.** 1,000 images, only mirrored, three trainings each:

| | 256 px | Enlarged to 640 px |
|---|---:|---:|
| *ours* (62) | 46% (45, 44, 49), 0.9 px | 39% (39, 39, 41), 0.6 px |
| *ours_deep* (80) | 41% (40, 41, 43), 1.2 px | **86%** (89, 81, 88), 0.9 px |

- *ours 38 to 46%:* yes.
- *ours_deep changes by less than 8 points:* no, it gains 45. "Enlarging adds no information" is true, but it says nothing about how fast a network learns. With the same short training, it now gets the shapes that it only guessed before.

So part of what makes YOLO learn so fast is that it sees 640 px. Why, is open. The same six steps of downsampling now see 51 px of the original image instead of 127, and the coarsest map has 10 x 10 cells instead of 4 x 4.

## 85. A rare category among many shapes

**Written:** December 24, 2026, before these trainings started (seen: a technical test with 40 steps). The question comes from the video session.

**Test.** 30 to 60 small shapes per image, 1% of them triangles, the heatmap network of 43, 6,000 steps, three trainings each. *nothing*: 2,000 images, about 900 triangles. *more_same*: 4,000. *weight10*, *weight100*: a wrong category counts 10 or 100 times for a triangle. *often*: only images with triangles are shown. *new*: 200 more
images, a third of the shapes in them triangles. *paste*: five triangles cut out of the training images are pasted into every image, in four versions. *balanced*: 2,000 images with a third each, as the best case. Tested on 1,000 images of the same kind, and on 1,000 with a third each.

**Prediction.**
- *nothing*: at least 98.5% of all shapes correct on images of the same kind, but only 40 to 85% of the triangles. So the overall score hides it.
- *more_same* gains 5 to 20 points for the triangles, *often* less than 5: with 45 shapes per image, showing images with triangles more often still shows mostly other shapes.
- *weight10* helps, *weight100* helps the triangles more, but then "triangle" is correct in less than 90% of the cases where the network says it.
- *new* and *paste* both get at least 90% of the triangles, *paste* without a single new image.

**Refuted if** *nothing* already gets at least 95% of the triangles. Then 1% isn't rare enough to be a problem.

**Result:** open.

## 86. A shortcut that isn't a color

**Written:** December 24, 2026, before these trainings started. The question comes from the video session.

**Test.** The data study's 1,000 diverse and 99,000 similar images. Here the place gives the shape away: triangles in the left third, circles in the middle, rectangles on the right. The averaging network and dense layers, three trainings each: nothing done, every image moved at random, a random hue, and both without a single diverse image. Tested on diverse
images. Also the color shortcut with exactly 1,000 diverse images and a random hue.

**Prediction.**
- The averaging network doesn't fall for it, at least 99% with nothing done: its shape category comes from averaged features that don't know the place. Dense layers do, 40 to 65%.
- Moving gets the dense layers to at least 90%, a random hue to within 5 points of doing nothing. So the augmentation has to fit the shortcut.
- The color shortcut with 1,000 diverse images and a random hue: at least 99.5%.

**Refuted if** the averaging network gets less than 90%, or if the random hue helps the dense layers by more than 10 points.

**Result:** open.

## 87. YOLOv1 with everything we have learned

**Note, December 26, 2026:** the versions with dense layers here have 1,024 hidden units, a quarter of the paper's, but its 50% dropout. That costs them most of what they lose (129). So the comparisons between them, and with the convolution, are on hold until they are measured again.

**Written:** December 24, 2026, before these trainings started. Known (56, three trainings): the paper's version gets 57% of the images completely correct, one box per cell 93, a 1x1 convolution at the end 98, cross-entropy 81.
**Correction (December 24, 2026, before the first result):** the paper's version gets 67%, not 57. The 57 belongs to the version without the square root. The prediction below stays as it is.

**Test.** All three changes together, three trainings. The box counting 1, 2, 10 and 20 times instead of 5, one training each. And the repeats of 61, shapes that share a cell.

**Prediction.** All three together: at least 98.5% completely correct, but at most one point better than the convolution alone. With the box counting 2 to 10 times, the result stays within 8 points of the paper's, with 1 it is worse. The repeats of 61 confirm it: the shared cell costs every version about the same.

**Refuted if** all three together are worse than the convolution alone.

**Result (December 26, 2026):** images with everything correct on the test images, 15,000 steps:

| | Everything correct | Overlap (IoU) |
|---|---:|---:|
| The paper's version (box x 5) | 66.6%, three trainings | |
| One box, a convolution and cross-entropy together, 3e-4 | **98.4%** (98.7, 97.8, 98.6) | 0.94 |
| Only the convolution, 3e-3 | 98.1% (98.1, 97.1, 99.2) | |
| Box x 1, one training | 51.9% | 0.73 |
| Box x 2, one training | 59.5% | 0.75 |
| Box x 10, one training | 71.7% | 0.78 |
| Box x 20, one training | 78.4% | 0.79 |

- All three together are 0.3 points better than the convolution alone, so at most one point, as expected, and the trainings overlap. At least 98.5% was just missed. Rates from 1e-4 to 1e-2 all get 98 to 99% with seed 1.
- The weight of the box: x 2 to x 10 stays within 8 points, and x 1 is worse, as expected. But it doesn't stop at 5, the highest one tried is the best. So the box learns too little with the paper's weight on our images. 50 and 100 are next (127).
- The repeats of 61 were done before.

**The learning rates of the first YOLO's versions (56), December 26, 2026.** Until now all of them had 1e-3. Every version got 3e-4 and 3e-3, too, and 1e-2 where 3e-3 was the best. Chosen on 500 separate images with seed 1, images with everything correct on the test images, three trainings:

| | Best rate | Everything correct | At 1e-3 before |
|---|---:|---:|---:|
| Paper | 1e-3 | 66.6% (67.4, 66.1, 66.3) | the same |
| No weights | 1e-3 | 50.2% (50.9, 47.9, 51.9) | the same |
| No square root | 3e-3 | **71.4%** (73.7, 72.5, 67.9) | 56.9% |
| One box per cell | 1e-3 | 92.8% (93.4, 92.8, 92.1) | the same |
| Cross-entropy | 3e-3 | 89.1% (87.9, 91.0, 88.4) | 81.4% |
| Convolution at the end | 3e-3 | 98.1% (98.1, 97.1, 99.2) | 97.9% |

So the version without the square root overtakes the paper's in this number. That does **not** mean the square root is useless. It is there for small boxes, and on 3,000 new images (three trainings each, a shape counts as found if a box overlaps it by at least half):

| Longer side of the shape | With square root (1e-3) | Without (3e-3) |
|---|---:|---:|
| Below 24 px (178 shapes) | **68.9%** (69, 67, 71) | 24.2% (26, 29, 18) |
| 24 to 40 px (1,581) | **94.5%** (94, 95, 95) | 70.6% (74, 72, 66) |
| 40 to 64 px (4,933) | 98.9%, overlap 0.80 | 93.2%, overlap 0.75 |
| 64 px and more (8,743) | 99.5%, overlap 0.83 | 97.2%, overlap 0.80 |

The boxes are better with it at every size, and AP50 is, too (94.4 against 92.9%). But the paper's version draws a wrong number of boxes more often (the number is correct in 79 instead of 92% of the images), and that decides "everything correct". Looked at after the result, so it isn't a prediction.

## 88. Why do dense layers fall for the color?

**Written:** December 24, 2026, before these trainings started. Known (57, three trainings): with 10,000 diverse and 90,000 similar images, dense layers get 44% of the shapes correct, the averaging network 95 and the heatmap 96. The guess of the video session: dense layers have to learn every shape again in every place, but a color is the same everywhere.

**Test.** The same images with every shape exactly in the middle, for all three. And the original images with dense layers and soft-argmax on the body of the heatmap network. Each also with the 10,000 diverse images alone, three trainings.

**Prediction.** In the middle, the dense layers get at least 85%, within 10 points of the others. On the larger body they get 60 to 85%, because the convolutions below have already seen the whole shape.

**Refuted if** the dense layers stay below 65% with every shape in the middle. Then the place is not the reason.

**Result:** open.

## 89. How much of a shape is left in 16 x 16 colors?

**Written:** December 25, 2026, before these trainings started. Known from the video session: if every 16 px patch only has its average color, a transformer with patches still finds the center to within 0.7 to 0.9 px. After a normal training it names 49% of the shapes on such images, almost as many as on normal ones (50 and 54%), so it had hardly used
anything inside the patches yet. The open question: is the shape still in these images at all?

**Test.** 100,000 images, but every 16 px patch only has its average color, in training and test. Dense layers and soft-argmax on the body that sees the whole image, and the averaging network whose cells see 31 px, three trainings each.

**Prediction.** The large bodies name 70 to 88% of the shapes, because shapes larger than about 50 px can still be told apart, and are at most 1 px off. The small network gets 45 to 65%.

**Refuted if** a large body gets at least 95%. Then the average colors are enough for the shape, too, and the edges inside the patches are not what the transformer was missing.

**Result:** open.

## 90. Which part of the first step makes a small transformer so slow?

**Written:** December 25, 2026, before these trainings started. Known: with 16 px patches and one linear layer, 1,500 epochs name 49 to 53% of the shapes. With four small convolutions instead, 100% after about 90 epochs. But the convolutions change several things at once: they normalize and have activations, they are deeper, they
see 31 px instead of 16, and they use the same weights at every place inside a patch.

**Test.** The same transformer, 1,500 epochs with new images, three trainings each. Only the first step changes:
- *act*: one linear layer per patch, then a group normalization and a ReLU.
- *1x1*: the same with a second layer and another normalization and ReLU.
- *overlap*: one linear layer, but every patch is 32 px wide, one every 16 px.
- *inside*: four 2x2 convolutions with stride 2. They never look outside of their own 16 px patch, but use the same weights everywhere inside it.
- *conv_plain*: the four convolutions without normalization.

**Prediction.**
- *inside* gets at least 95%, although it sees no more than a patch. So what matters is that the weights are shared inside the patch.
- *act* and *1x1* stay below 75%. *overlap* gets 55 to 80%, in spite of 300,000 more parameters.
- *conv_plain* gets at least 98%.

**Refuted if** *inside* stays below 75%, or if *act* or *1x1* gets at least 95%. Then it is not the sharing, but the wider view, the normalization or the depth.

**Result:** open.

## 91. Or does its learning rate drop too early?

**Written:** December 25, 2026, before these trainings started. The question comes from the video session. Known: the four times longer training of the transformer with patches names 83 to 89% after 1,500 of its 6,000 epochs, when its learning rate is still high. The normal one ends at 49 to 53% there, because its rate has shrunk to zero.

**Test.** 1,500 epochs with a constant learning rate of 3e-4, two trainings.

**Prediction.** 75 to 90% of the shapes, on average over the last 50 epochs. So part of "it needs four times as long" is only the learning rate. The center is worse than with a shrinking rate.

**Refuted if** it stays below 65%.

**Result:** open.

## 92. Our network, as large as YOLO, with a full-length training

**Written:** December 25, 2026, before these trainings started. Known: the first of three trainings of 80. The larger bodies are not better, and with YOLO's changes and 10,000 images, *ours_deep* and *ours_deepwide* get only 51 and 42% of the shapes correct. The reason is visible in the training: their error for
the shape category has hardly moved, 1.05 at the end, and guessing is 1.10. In 54, 62 and 80, every model sees 100,000 images with sets of 100 and 1,000, and 300,000 with the set of 10,000. Our networks normally see 1.5 million, and they learn the center first and the shape late (report 3).

**Test.** The four bodies of 80 with 1,000 and 10,000 images, only mirrored and with YOLO's changes, 1.5 million images long. One training each, two more for whatever is worth telling. The learning rate shrinks over the whole training, as before.

**Prediction.** Shapes correct:
- With 10,000 images and YOLO's changes, all four get at least 98.5%. The collapse of the two deep ones is gone.
- With 1,000 images and YOLO's changes, *ours_deepwide* gets 88 to 98%, *ours* 65 to 88%.
- With 1,000 images, only mirrored, longer training hardly helps, because the networks learn the images by heart: *ours* below 65%, *ours_deepwide* 45 to 80%.
- So YOLO keeps two advantages: it needs fewer than a tenth of the training steps, and with 1,000 images it doesn't need any augmentation (98.6%). *Corrected on December 25, 2026:* the second half is wrong. The repeats got 88.1 and 97.1%, see 105.

**Refuted if** *ours_deepwide* stays below 85% with 10,000 images and YOLO's changes. Then it is not the length of the training.

**Result:** open.

## 93. A better rule for touching shapes

**Written:** December 25, 2026, before the test on the 1,000 images of 69 and 78. The video session found that the rule fails with many shapes mostly because of a gap in it: it only looks at the outer outline, so a ring of shapes stays in one piece. Reading my own code, I found more: it stops after 9 cuts in a row, looks at the 6 deepest
dents only, and can't cut a single shape off a large heap. And it names a piece only by how much of its tightest box it fills. The network of 83 had been improved several times by then, the rule only once.

**Test.** The second version opens every hole at its thinnest wall, cuts without those limits, and names a piece by the rectangle, ellipse or triangle that overlaps it most. Developed on other images (seen there, 50 to 200 images each, clean: 98, 96, 97 and 98% of the images completely correct with 5, 10, 20 and 30 shapes. First version: 92, 73, 47 and 22%).
The settings are chosen on 200 images again and tested on the same 1,000 as the network, clean and with noise. Also on ten touching shapes in one color from 69.

**Prediction.**
- Clean: at least 94% for every number of shapes. Level with the network with up to 20 shapes (3 points), ahead with 30.
- With noise, 3 to 8 points less than clean, so a little behind the network.
- Ten shapes from 69: at least 93% clean and 88% with noise, better than every network of 77.

**Refuted if** the rule stays more than 5 points behind the network with 30 clean shapes.

**Result (December 25, 2026): not refuted. The better rule is close to the network, but with many shapes it stays a little behind.** Images with everything correct, 1,000 per number, clean / with noise:

| Shapes in the heap | 2 | 5 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|
| Rule, first version | 98.5 / 98.1 | 90.9 / 89.7 | 74.9 / 71.2 | 49.0 / 42.4 | 27.2 / 22.4 |
| **Rule, second version** | 99.7 / 99.0 | 98.6 / 98.2 | 96.8 / 95.4 | 94.1 / 91.9 | **89.4 / 85.0** |
| Network (83, one training so far) | 99.7 / 99.7 | 99.5 / 98.9 | 98.8 / 98.2 | 96.5 / 94.0 | 92.2 / 88.9 |

- *Clean, at least 94% everywhere, and ahead of the network with 30:* no. With 30 shapes it is 89.4%, 3 points behind. On my development images it was 98%, but those were only 50.
- *Level with the network with up to 20 shapes (3 points):* yes.
- *With noise, 3 to 8 points less than clean:* less than that, 0.4 to 4.4 points.
- *Ten shapes from 69, at least 93 and 88%, better than every network of 77:* yes, 97.1 and 96.2%, against 88.3 and 85.7% for the best of them.

What each step brings, with the settings chosen again every time (clean / with noise, last column: share of all shapes correct with 30 clean ones):

| | 2 | 5 | 10 | 20 | 30 | Shapes, 30 |
|---|---:|---:|---:|---:|---:|---:|
| First version | 98.5 / 98.1 | 90.9 / 89.7 | 74.9 / 71.2 | 49.0 / 42.4 | 27.2 / 22.4 | 92.0% |
| + holes opened | 98.8 / 98.4 | 96.1 / 94.7 | 89.8 / 86.3 | 78.2 / 72.0 | 64.0 / 54.1 | 97.8% |
| + better cuts | 99.2 / 98.0 | 96.6 / 94.3 | 91.8 / 88.4 | 81.3 / 72.8 | 73.9 / 63.6 | 98.7% |
| + best fitting shape | 99.7 / 99.0 | 98.6 / 98.2 | 96.8 / 95.4 | 94.1 / 91.9 | 89.4 / 85.0 | 99.4% |

What stopped the first version was not that it was a rule. Most of the gap between 27 and 92% came from a rule that nobody had looked at closely.

## 94. Does a heatmap need the focal loss?

**Written:** December 25, 2026, before these trainings started. The question comes from the video session: RetinaNet (2017) built a detector around the focal loss, YOLOv3 (2018) lost about 2 points with it. Our heatmap uses CenterNet's version. In 76, with one to five shapes in every image, that network gets 99.3, 99.1 and 98.6% of the images
completely correct. Only 1 to 5 of its 4,096 cells are centers.

**Test.** The same network, images and training, three trainings each, only the error for the map changes:
- *map_bce*: binary cross-entropy against the same Gaussian peaks, added up over the cells and divided by the number of shapes, like the focal loss.
- *map_bce_mean*: the average over all cells, which is what PyTorch does if nobody says anything.
- *map_bce_peaks*: like *map_bce*, but a cell counts up to 100 times more, the closer it is to a center.

**Prediction.**
- *map_bce* gets at least 97%, so the focal loss is worth at most 2 points here. The video session expects that it learns a lot slower and ends at 95% or more.
- *map_bce_mean* is the worst, 80 to 97%, because its error is so small next to the others.
- *map_bce_peaks* gets 95 to 99%, a little less exact.

**Refuted if** *map_bce* stays below 95%. Then a heatmap with this few centers does need the focal loss.

**Result:** open.

## 95. Too few cells, or cells that never look?

**Written:** December 25, 2026, before these trainings started. The question comes from the video session. Known: the first of three trainings of 64. With 8 cells per side, the averaging network is 4.2 px off for the smallest shapes, with 4 cells 19 px. I had blamed the number of cells. But I made the grid coarser with a longer stride, and a 3 x 3
filter with stride 4 never looks at every fourth row and column: the last filter of *grid8* sees 52% of the features below it. *steps5* has 8 cells, too, but skips nothing, and it is 0.24 px off. It also has one more layer and 2.5 times the parameters.

**Test.** *grid8_all* and *grid4_all*: 2 x 2 features are averaged before a filter with stride 2, instead of a stride of 4. Nothing is skipped, with the same 98,436 parameters. Same images and scores as 64, three trainings each.

**Prediction** (the video session's, and I agree): with 8 cells it is solved, and less than 0.5 px off on average. With 4 cells it is a lot better than before, but more than 2 px off for the smallest shapes.

**Refuted if** 8 cells stay more than 2 px off for the smallest shapes. Then it is the number of cells.

**Result (December 25, 2026): not refuted. The cells were not too few, they never looked at half of the features.** Average miss for shapes of 20 to 40, 40 to 64, 64 to 96 and 96 to 128 px, three trainings (*grid8* and *grid4*: one so far):

| | Miss | Correct, smallest shapes | Solved |
|---|---|---:|---:|
| 8 cells, stride 4 (*grid8*) | 4.19 / 1.75 / 0.95 / 0.79 px | 99.2% | |
| **8 cells, nothing skipped** | **0.40 / 0.15 / 0.10 / 0.09 px** | 99.8% | 3 of 3 |
| 4 cells, stride 4 (*grid4*) | 19.4 / 11.2 / 7.4 / 5.5 px | 83.0% | |
| **4 cells, nothing skipped** | **1.96 / 0.59 / 0.32 / 0.28 px** | 99.2% | 2 of 3 |

- *With 8 cells solved, and less than 0.5 px off on average:* yes, 0.19 px on average over the four sizes.
- *With 4 cells more than 2 px off for the smallest shapes:* no, only just. 1.92, 1.90 and 2.07 px. So even 4 x 4 cells of 64 px are nearly enough to place a shape of 20 px.
- The video session moved shapes through the image pixel by pixel: with the stride of 4, the error repeats every 32 px and jumps by up to 14 px from one position to the next. With nothing skipped, the pattern is gone.

The parameters are the same in all four, 98,436.

## 96. How much of a pretrained network has to learn, until the center is exact?

**Written:** December 25, 2026, before these trainings started. The question comes from the video session. Known from 59 (EfficientNet-B0 with our head, ImageNet weights, 1,000 images, one training each): everything trained 100% and 0.47 px, everything frozen 92.1% and 7.57 px. A frozen MobileNetV3 is about 4 px off, with weights from
ImageNet as well as from COCO, so it is not that ImageNet never asks where something is. While writing this I saw that my "frozen" network kept its normalization and its random skipping of blocks active.

**Test.** EfficientNet-B0, ImageNet weights, 1,000 images, three trainings each: *frozen_still*, where the frozen layers do not change in any way, and the last 1, 2 or 4 of its 9 blocks trained, the rest still.

**Prediction.** *frozen_still*: at least 95% and 4 to 7 px. Last block: 2 to 5 px. Last two: 1 to 2.5 px. Last four: below 1 px and at least 99%. The reason I expect: our head turns a weighted sum of the features into shares with a softmax, and to place the average exactly, a share has to grow like the area of the shape inside the cell. Frozen
features do not have that, but a few layers can learn it.

**Refuted if** the last four blocks stay above 2 px. Then the early layers matter for the place.

**Result:** open.

## 97. YOLO with the same long training

**Written:** December 25, 2026, before this training started. Known, one training each: from scratch with 1,000 images and augmentation, YOLO26n gets 100% and 0.41 px after 100,000 images shown. Our network at the same size (92) gets 39% and 0.6 px after 100,000, and 99.6% and 0.09 px after 1.5 million.
Comparing a long training of ours with a short one of YOLO would not be fair.

**Test.** YOLO26n from scratch, the same 1,000 images, all its augmentations, 1,875 epochs, so 1.5 million images shown. Its early stopping is off, so that the learning rate shrinks to the end. One training.

**Prediction.** 100% of the shapes, and 0.15 to 0.35 px. So it stays behind ours in the center, because its box is trained to overlap well, and a box that is a quarter of a pixel off already overlaps almost perfectly.

**Refuted if** it gets to 0.12 px or less. Then YOLO only needed more time as well.

**Result:** open.

## 98. Why does enlarging the images help so much?

**Written:** December 25, 2026, before these trainings started. The test comes from the video session. Known from 84: with 1,000 images and a short training, the network that sees the whole shape gets 41% at 256 px and 86% with the same images enlarged to 640 px. Two things change on the way: its coarsest map has 10 x 10 cells instead of 4 x 4, and a cell of that map sees 51 px
of the original image instead of 127.

**Test.** The same training as in 84, three trainings each:
- *A, ours_deep_fine:* 256 px, but the last two steps down keep the size, with a dilated filter. 16 x 16 cells, and each still sees 127 px. 166,516 parameters instead of 184,436.
- *B, ours_deep7:* 640 px with one more step down and up. 5 x 5 cells, and each sees 102 px of the original. 287,220 parameters.

**Prediction.** The video session's guess: the finer map is the reason, so A gets at least 70%, and B falls back to about 40%. Mine: both land in the middle, A 50 to 75%, B 55 to 80%, because after enlarging, every edge also crosses 2.5 times as many positions, and each of them is an example for the filters.

**Refuted if** A stays below 50% and B above 75%. Then neither the finer map nor the smaller view is the reason.

**Result (December 25, 2026): not refuted. The finer map is the reason. Enlarging the images is not even needed.** 1,000 images, only mirrored, short training, three trainings each:

| | Coarsest map | A cell sees | Shapes correct | Center |
|---|---:|---:|---:|---:|
| *ours_deep*, 256 px | 4 x 4 | 127 px | 41% (40, 41, 43) | 1.2 px |
| *ours_deep*, enlarged to 640 px (84) | 10 x 10 | 51 px | 86% (89, 81, 88) | 0.9 px |
| **A, 256 px, finer map** | **16 x 16** | 127 px | **87%** (88, 88, 85) | **0.5 px** |
| B, 640 px, one more step down | 5 x 5 | 102 px | 61% (72, 62, 49) | 0.9 px |

- *A at least 70% (the video session):* yes. I had said 50 to 75%.
- *B back to about 40% (the video session):* only partly, 61%, and the three trainings are far apart. I had said 55 to 80%.
- So this network learned so slowly because it squeezed everything through 4 x 4 cells, not because the images were small. With 16 x 16 cells, it takes half the time per image of the enlarged version, too, and is closer to the center.

In the full-length training of 92, the network with 4 x 4 cells learns the shapes as well. So the coarse map costs time, not ability.

## 99. Everything we learned from YOLO, in 166,516 parameters

**Written:** December 25, 2026, before these trainings started. Known, from scratch with 1,000 images and the same short training: YOLO26n (2.5 million parameters, 640 px) gets 98.6% only mirrored and 100% with its augmentations (one training each). Our network gets 87% with the finer map of 98, only mirrored. EfficientNet gains 10 points from the augmentations
(71).

**Test.** *ours_deep_fine* of 98 at 256 px with YOLO's changes of size, position and color, 100, 1,000 and 10,000 images, and 10,000 only mirrored, three trainings each.

**Prediction.** With 1,000 images and augmentations 94 to 98.5%, and closer to the center than YOLO's 0.41 px. With 100 images 60 to 85%, YOLO 86%. With 10,000 at least 99.5%, with and without augmentations.

**Refuted if** it stays below 90% with 1,000 images and augmentations. Then there is something in YOLO that we have not found yet.

**Result (December 25, 2026): refuted. Something in YOLO is still missing.** Shapes correct on average over the four sizes, three trainings each:

| Images | Only mirrored | With YOLO's changes |
|---:|---:|---:|
| 100 | | 54% (61, 44, 58), 0.6 px |
| 1,000 | 87% (88, 88, 85), 0.5 px (98) | **76%** (93, 53, 83), 0.6 px |
| 10,000 | 99.0% (99.1, 98.8, 99.0), 0.2 px | 96.6% (99.3, 92.0, 98.5), 0.3 px |

- *1,000 images with augmentations, 94 to 98.5%:* no, 76%, and the three trainings are far apart. In this short training, the augmentations make it worse everywhere: every image looks different each time, and there is not enough time to learn from that.
- *100 images, 60 to 85%:* no, 54%.
- *10,000 images, at least 99.5%:* no, 99.0% without and 96.6% with augmentations.

So the finer map is a big part of learning fast (98), and it is not all of it.

## 100. What else makes YOLO learn so fast?

**Written:** December 25, 2026, before these trainings started. Known: 99, *ours_deep_fine* gets 76% (93, 53, 83) with 1,000 images and augmentations in the short training, YOLO 100% (one training). Both update their weights after 64 images and see the same number of them.

**Test.** *ours_deep_fine* with 1,000 images and YOLO's changes, one thing changed at a time, three trainings each:
- *norm:* batch normalization with YOLO's settings instead of group normalization.
- *ema:* the test uses averaged weights, with YOLO's formula.
- *cells:* every cell in the middle half of the box learns the shape category, not only the weighted average of the features. In YOLO, up to ten cells learn from every object.
- *wide:* 2.32 million parameters instead of 0.17, about as many as YOLO.
- *batch16:* four times as many steps with a quarter of the images each. YOLO does not do that, but it shows how much is only the number of steps.
- *calm:* the last 8% of the training without augmentations. YOLO turns off its four images in one for the last 10 epochs of 125 (added on December 25, before the first result).

**Prediction.** *cells* helps most, at least 90%, because our average first has to find the shape before its category gets a clear signal. *batch16* at least 88%. *norm* 75 to 90%, *ema* within 8 points of 76%, *wide* 60 to 85%.

*calm:* 78 to 88%.

The video session's guess, also written before the first result: *cells* is the largest of the real changes, at least 8 points more. *norm* 3 to 8 points more. *ema* less than 3 points, but the three trainings get closer together. *wide* less than 3 points in either direction. *batch16* more than any other, at least 95%. Refuted if *cells* brings less than
*norm*, or if *batch16* stays below 90%.

**Refuted if** *cells* stays below 80%. Then the signal for the category is not what is missing.

**Result (December 25, 2026): not refuted, but both of us were far off with the steps and the parameters.** Shapes correct on average over the four sizes, 1,000 images, three trainings each:

| One change | Correct | The three trainings | Center |
|---|---:|---|---:|
| None (99) | 76% | 93, 53, 83 | 0.6 px |
| **Batch normalization** | **94%** | 95, 96, 92 | 0.9 px |
| **Every cell learns the category** | **93%** | 94, 95, 89 | 0.5 px |
| No augmentation in the last 8% | 85% | 91, 80, 85 | 0.6 px |
| Averaged weights | 83% | 88, 86, 75 | 0.5 px |
| Four times as many steps, a quarter of the batch | **43%** | 43, 40, 46 | 0.6 px |
| 14 times as many parameters | **40%** | 40, 40, 39 | 0.5 px |

- *cells at least 90%, and the largest effect:* at least 90% yes, but batch normalization is just as good, and a little ahead. By the video session's own condition, its guess is refuted by one and a half points.
- *norm 75 to 90%:* no, better. It costs exactness at the center.
- *ema within 8 points:* yes. *calm 78 to 88%:* yes.
- *batch16 at least 88% (the video session: 95%), wide 60 to 85%:* no. Both make it much worse. Smaller batches give noisier steps, and a larger network reacts more to the same learning rate. So the learning rate of 1e-3 may simply be too high for our networks here. 101 tests that.

## 101. Was our learning rate too high?

**Written:** December 25, 2026, before these trainings started. Known: 100. If the noise of the steps is the problem, a smaller learning rate has to help where batch normalization helps. All networks of 62, 80, 84 and 98 to 100 used 1e-3.

**Test.** 1,000 images with YOLO's changes, short training, three trainings each:
- *ours_deep_fine*, *ours_deepwide_fine* and *ours_deep* (4 x 4 cells) with a learning rate of 3e-4.
- *ours_deep_fine* and *ours_deepwide_fine* with batch normalization and every cell learning at the same time, 1e-3. The first one also with 100 images.

**Prediction.** 3e-4: *ours_deep_fine* 85 to 95% instead of 76, *ours_deepwide_fine* 85 to 97% instead of 40, *ours_deep* 45 to 70% instead of 48 with 10,000 images. Batch normalization and cells together: at least 97%, the wide one at least 98%, and 80 to 92% with 100 images, where YOLO gets 86.

**Refuted if** *ours_deepwide_fine* stays below 60% with 3e-4. Then it is not the learning rate.

**Result (December 25, 2026): not refuted. The learning rate was too high for some of them, but it is only a part of the answer.** 1,000 images with YOLO's changes, shapes correct on average over the four sizes, three trainings each:

| | 1e-3 | 3e-4 | 1e-3, batch normalization and every cell |
|---|---:|---:|---:|
| *ours_deep_fine*, 16 x 16 cells | 76% (93, 53, 83) | 88% (91, 88, 86) | **97%** (97, 98, 95), 0.9 px |
| *ours_deepwide_fine*, 14 times as many parameters | 40% (40, 40, 39) | 69% (59, 64, 85) | **98%** (97, 99, 98), 0.5 px |
| *ours_deep*, 4 x 4 cells | 39% (39, 40, 39) | 40% (39, 40, 41) | |
| *ours_deep_fine*, only 100 images | 54% (61, 44, 58) | | 74% (68, 74, 80), 1.2 px |

- *ours_deep_fine 85 to 95% with 3e-4:* yes. *ours_deepwide_fine 85 to 97%:* no, 69%, but far more than the 40 before.
- *ours_deep 45 to 70%:* no. With 4 x 4 cells, a smaller learning rate changes nothing. So the finer map of 98 is not just a matter of the learning rate.
- *Both together at least 97%, the wide one 98%:* 96.8 and 97.7%, so just about.
- *80 to 92% with 100 images:* no, 74%. YOLO gets 86%.

So three things together bring a network with 166,516 parameters from 39 to 97% in the short training: cells that are fine enough, batch normalization, and every cell learning the category. All three are in YOLO. 102 checks this with the best learning rate for each.

## 102. The comparison of 54 to 100 again, with the best learning rate for every network

**Written:** December 25, 2026, before these trainings started. Known: 100. More steps with smaller batches and more parameters made our networks much worse, so 1e-3 may be too high for some of them. Then every comparison between them (62, 80, 84, 98 to 100) compared learning rates as well. The way to do it properly comes from the video session.

**Test.** 1,000 images, the short training, only mirrored and with YOLO's changes. For every network 1e-4, 3e-4, 1e-3 and 3e-3, one training each, scored on 4,000 development images that are neither training nor test images, and one more step if the best rate is at the edge. Then three trainings with the best one, scored on the test images. *ours* (98,436 parameters),
*ours_deep* (4 x 4 cells) at 256 and 640 px, *ours_deep_fine* (16 x 16 cells), the large versions *ours_deepwide* and *ours_deepwide_fine*, and EfficientNet-B0 from scratch. YOLO chooses its own learning rate and optimizer.

**Prediction.** Only mirrored:
- The large ones want 1e-4 or 3e-4, the others 3e-4 or 1e-3. EfficientNet stays at 1e-3 or 3e-3.
- *ours* gains less than 10 points. *ours_deep* gets 45 to 75%, so the finer map still wins by at least 10 points.
- *ours_deepwide_fine* gets 85 to 97%, more than the small one with the same map.
- Enlarged images still help the network with 4 x 4 cells, by at least 10 points.
- EfficientNet gains less than 5 points.

**Refuted if** *ours_deep* gets within 5 points of *ours_deep_fine*. Then 98 was about the learning rate and not about the cells.

**Result, only mirrored (December 25, 2026): not refuted. The finer map wins by 46 points, with the best learning rate for both.** 1,000 images, three trainings with the best rate, on the test images, next to the old numbers with 1e-3:

| | Best rate | Shapes correct | The three trainings | Center | With 1e-3 |
|---|---:|---:|---|---:|---:|
| *ours*, 98,436 parameters | 1e-2 | **69%** | 64, 60, 84 | 0.4 px | 46% |
| *ours_deep*, 4 x 4 cells | 1e-4 | 40% | 40, 40, 41 | 2.5 px | 41% |
| *ours_deep*, enlarged to 640 px, 10 x 10 cells | 3e-3 | 87% | 87, 87, 87 | 0.7 px | 86% |
| ***ours_deep_fine*, 16 x 16 cells** | 1e-3 | **87%** | 88, 87, 85 | 0.5 px | 87% |
| *ours_deepwide*, 4 x 4 cells, 2.58 million | 3e-4 | 45% | 51, 44, 42 | 1.0 px | 41% |
| *ours_deepwide_fine*, 16 x 16 cells, 2.32 million | 1e-3 | 85% | 84, 85, 87 | 0.3 px | |
| EfficientNet-B0 from scratch | 3e-3 | **94%** | 94, 94, 94 | 0.7 px | 87% |

- *The finer map still wins by at least 10 points:* yes. With 4 x 4 cells, all five rates give 41 to 42% on the development images. So here it really is the cells.
- *Enlarged images still help the network with 4 x 4 cells:* yes, by 47 points.
- *The large ones want 1e-4 or 3e-4:* only the one with 4 x 4 cells.
- *ours gains less than 10 points:* no, 23. It wants ten times the rate, and its three trainings are far apart. Its rate was at the edge of what I tried, so it also got 3e-2, three times: 59% (57, 66, 55). 1e-2 stays.
- *ours_deepwide_fine gets more than the small one with the same map:* no. 14 times as many parameters bring nothing for the shapes, only a closer center.
- *EfficientNet gains less than 5 points:* no, 7.

**Result, with YOLO's changes of size, position and color (December 25, 2026).** I had predicted nothing for these. The same procedure, three trainings each with the best rate:

| | Best rate | Shapes correct | The three trainings | Center | Only mirrored |
|---|---:|---:|---|---:|---:|
| *ours*, 98,436 parameters | 1e-3 | 53% | 49, 51, 59 | 0.4 px | 69% |
| *ours_deep*, 4 x 4 cells | 3e-4 | 40% | 40, 39, 40 | 1.0 px | 40% |
| *ours_deep*, enlarged to 640 px | 1e-3 | 93% | 97, 92, 92 | 0.6 px | 87% |
| *ours_deep_fine*, 16 x 16 cells | 3e-4 | 87% | 90, 88, 83 | 0.7 px | 87% |
| ***ours_deep_fine*, batch normalization and every cell** | 3e-3 | **98%** | 98, 99, 97 | 0.8 px | 92% (92, 94, 90) |
| *ours_deepwide*, 4 x 4 cells | 3e-4 | 40% | 40, 40, 40 | 0.4 px | 45% |
| *ours_deepwide_fine*, 16 x 16 cells | 1e-4 | 82% | 77, 81, 88 | 0.5 px | 85% |
| *ours_deepwide_fine*, batch normalization and every cell | 1e-3 | 97% | 94, 99, 97 | 0.5 px | |
| EfficientNet-B0 from scratch, 4 million parameters | 3e-3 | **99%** | 99, 99, 99 | 0.6 px | 94% |

With only 100 images, *ours_deep_fine* with batch normalization and every cell gets 83% (75, 94, 81) at 3e-3. YOLO gets 86, 100 and 100% with 100, 1,000 and 10,000 images, one training each so far.

- The finer map wins by 47 points here, too.
- With these augmentations, enlarging the images helps more than the finer map alone: 93 against 87%. Only mirrored, they are level.
- In this short training, the augmentations alone bring our networks little or nothing. *ours* even loses 16 points. They pay off together with batch normalization and every cell: 92 to 98%.
- Only mirrored, the best rate on the development images for that version was 1e-2, but one of its three trainings failed (93, 94, 65). So the table has the rate next to it, 3e-3.
- With these augmentations, more parameters don't help in any pair. Only mirrored, they bring 5 points with 4 x 4 cells (45 against 40%).

**Batch normalization and every cell on the other networks,** the same procedure, three trainings each:

| | Best rate | As it is | With both | The three trainings |
|---|---:|---:|---:|---|
| *ours_deep_fine*, 16 x 16 cells | 3e-3 | 87% | **98%** | 98, 99, 97 |
| *ours_deep*, 4 x 4 cells | 1e-2 | 40% | 53% | 43, 42, 73 |
| *ours* | 3e-3 | 53% | 48% | 43, 50, 52 |
| *ours_deep*, enlarged to 640 px | 3e-4 | **93%** | 37% | 37, 37, 38 |

So the two only pay off together with the finer map. On the enlarged images they break the network, at every rate from 1e-4 to 3e-3. One training each at 1e-3 to see which one it is, on development images: batch normalization alone 38%, every cell alone 97%. Why, is open. Every cell alone on all four networks follows.

## 103. What does ImageNet bring, with the best learning rate for every start?

**Written:** December 25, 2026, before these trainings started. Known from 102: EfficientNet-B0 from scratch gets 94% (94, 94, 94) with 1,000 images at 3e-3, not 87% as with the 1e-3 of 54, 59 and 71. So 59 and 96 compared the starts at a rate that is too low for at least one of them. Known at 1e-3, one training each
except for the first: pretrained 100%, first half 98%, frozen 92% and 7.6 px, from scratch four times as long 91%.

**Test.** EfficientNet-B0 with our head, 1,000 images, only mirrored, 100,000 images shown. The procedure of 102 for every start: 1e-4, 3e-4, 1e-3 and 3e-3, one training each, scored on 4,000 development images, up to 1e-1 as long as the highest rate is the best. Then three trainings with the best one, scored on the test
images. The starts are *pretrained*, *first_half*, *shuffled*, *frozen*, *frozen_still* and the last 1, 2 or 4 blocks trained (96). From scratch four times as long only with the best rate for the usual length, 3e-3.

**Prediction.**
- *pretrained* stays at 99.5% or more, so the lead over scratch shrinks from 13 to 6 points.
- *first_half* at least 98%, *shuffled* within 3 points of scratch.
- The frozen ones want 3e-3 or more. *frozen_still* stays above 4 px, the last four blocks get below 1 px and at least 99%.
- Four times as long from scratch gets 95 to 99%, better than the usual length. At 1e-3 it was only a little better.

**Refuted if** *shuffled* gets within 2 points of *first_half*, or if four times as long reaches *pretrained* within 0.5 points. Then ImageNet brings nothing here that the learning rate or a longer training doesn't.

**Result:** open.

## 104. Few images, long trainings, and why every cell helps

**Written:** December 25, 2026, before these trainings started. The questions come from the video session. Known: 102 for 1,000 images in the short training. With 1e-3, one rate for all, EfficientNet-B0 from scratch got 46% with 100 images only mirrored and 86% with YOLO's changes, and pretrained 94% (one training). The pooled head was
1.81 px off and the grid 0.46 px (pretrained, 1,000 images).

**Test.** The procedure of 102, a learning rate for every network, then three trainings with it.
- *A:* EfficientNet-B0 with 100 images, from scratch only mirrored, from scratch with YOLO's changes, and pretrained.
- *B:* *ours* with 1,000 images, only mirrored and with YOLO's changes, 4 and 15 times as long.
- *C:* EfficientNet-B0 pretrained with the pooled head, 1,000 images. The grid comes from 103.
- *D:* *ours_deep_fine* with 1,000 images and YOLO's changes, as it is, with every cell learning, and with every cell and batch normalization, three trainings each at the best rates known. During the training, on development images: how much of the weighted average lies on the shape, how many categories are correct, how far off
the center is.

**Prediction.**
- *A:* 50 to 65% only mirrored, 88 to 95% with the changes, pretrained 94 to 98%.
- *B, the video session:* with 15 times as long, the version with the changes is ahead by at least 5 points, because it never sees the same image twice and needs more time. Mine: the same, by more than 10 points, and about level at 4 times as long.
- *C:* the pooled head stays at least 3 times as far off as the grid.
- *D, the video session:* the network has to find the shape before it can learn the category. In numbers: without every cell, fewer than 50% of the categories are correct as long as less than half of the average lies on the shape. With every cell, they pass 50% before that.

**Refuted if** the version with the changes is still behind in B at 15 times as long, if C gets closer than 2 times, or if in D the category is learned with less than a quarter of the average on the shape.

**Result of D (December 25, 2026): half of the explanation is wrong.** *ours_deep_fine*, 1,000 images, YOLO's changes, 1,563 steps, three trainings each. The share of the average on the shape and the correct categories are measured on 400 development images:

| | Learning rate | More than half on the shape after | 60% of the categories after | Share on the shape then | Shapes correct at the end (test images) |
|---|---:|---:|---:|---:|---:|
| As it is | 3e-4 | 48 to 63 steps | 473 to 611 | 91 to 92% | 87% (91, 88, 83) |
| Every cell | 3e-4 | 48 to 63 | 473 to 611 | 91 to 93% | 91% (93, 92, 88) |
| As it is | 1e-3 | 24 to 35 | 660 to 879 | 90 to 93% | 86% (92, 87, 79) |
| Every cell | 1e-3 | 35 to 48 | 517 to 822 | 90 to 94% | 94% (96, 98, 89) |
| Every cell and batch normalization | 3e-3 | 48 to 63 | 317 to 431 | 85 to 89% | 98% (99, 99, 97) |

- *Without every cell, fewer than 50% of the categories as long as less than half of the average lies on the shape:* yes. The network finds the shape within the first 4% of the training and learns what it is much later.
- *With every cell, they pass 50% before that:* no, not in a single training. They get there at the same share, about 90%.

So the weak signal in the beginning is not why every cell helps. It is over long before any version learns the category. The plain version at 1e-3 is the one of 99, which had 93, 53 and 83 with the same seeds. The graphics card does not calculate exactly the same way twice, so one training of it says little.

**E, added on December 25, 2026, before its results were seen.** Then why does every cell help? The video session saw in the weights of D that 90% of the average lies on only 3 to 11 of the 4,096 cells, while the middle half of the box has 49 to 120. So its next guess is that more cells learn the category. *ours_deep_fine* as in D, 1e-3, three
trainings each: (a) as it is, but with twice the weight on the category, because the version with every cell adds a second loss for it. (b) The average and the 5 cells closest to the center. Its prediction: (a) stays within 4 points of the plain version, (b) brings less than half of what every cell brings. Refuted if one of them brings
at least three quarters of it.

**Result of E (a): refuted. It is the weight, not the cells.** 1e-3, test images, three trainings each: as it is 86% (92, 87, 79), every cell 94% (96, 98, 89), **only the average with twice the weight on the category 95%** (97, 95, 94). With 3e-4: 87% (91, 88, 83), 91% (93, 92, 88) and 94% (95, 93, 94). So what I had called an idea
from YOLO, every cell learning the category, only counted the category twice. (b) is open.

**F, added on December 25, 2026, before its trainings started.** Then batch normalization with twice the weight should do as well as batch normalization with every cell (98%), within 1.5 points, and clearly better than batch normalization alone at the same rate, 3e-3. And without batch normalization, 4 times the weight should do at least
as well as twice the weight, while the center gets a little worse. I don't expect more from 8 times. Refuted if batch normalization with twice the weight stays more than 3 points behind.

**Result of E (b): refuted, too.** With only the 5 cells closest to the center: 94% (97, 93, 93), the same as with every cell.

**Result of F (December 25, 2026): not refuted, and batch normalization is not needed either.** *ours_deep_fine*, 1,000 images, YOLO's changes, test images:

| | Learning rate | Shapes correct | The three trainings | Center |
|---|---:|---:|---|---:|
| As it is | 1e-3 | 86% | 92, 87, 79 | 0.55 px |
| Twice the weight on the category | 1e-3 | 95% | 97, 95, 94 | 0.6 px |
| **4 times the weight** | 1e-3 | **98%** | 98.3, 97.3, 98.0 | 0.7 px |
| 8 times the weight | 1e-3 | 98% | 98.3, 98.2, 97.9 | 1.1 px |
| Batch normalization | 3e-3 | 97% | 97, 98, 96 | 0.7 px |
| Batch normalization, twice the weight | 3e-3 | 98% | 98.4, 99.0, 96.9 | 0.8 px |
| Batch normalization, every cell (102) | 3e-3 | 98% | 98.4, 98.8, 97.0 | 0.8 px |

- *Batch normalization with twice the weight as good as with every cell:* yes, 98.1 and 98.1%. *Clearly better than batch normalization alone:* hardly, by 1.2 points.
- *4 times the weight at least as good as twice, the center a little worse:* yes. *8 times brings no more:* yes, only a worse center.

So the plain network with the finer map only had too little weight on the category. With 4 times the weight, it gets as far as with batch normalization. The weight was 1 in all comparisons of 102, so the finer map itself has to be tested again with it: *ours_deep* with 4 x 4 cells and 4 times the weight follows.

**Result of A, from scratch (December 25, 2026):** EfficientNet-B0 with only 100 images, own best rate, three trainings each. With YOLO's changes **94%** (93.6, 93.5, 95.8) at 3e-3, center 0.6 px, only mirrored 58% (61, 53, 59) at 1e-2, 1.7 px. With 1e-3 it was 86 and 46%. Both inside my prediction (88 to 95% and 50 to 65%). The rate for the
mirrored one is the highest I tried. YOLO has 87% (86, 89, 87) with 100 images and all its augmentations, and learns from 80 of them.

**B:** not needed anymore, 107 answered it. **A, pretrained (December 25, 2026):** 100 images, only mirrored, 91.9% (94.7, 91.4, 89.5) at 1e-3, center 1.2 px. I expected 94 to 98%, so no. From scratch with YOLO's changes is better, 94.3% and 0.6 px. The 94% of the first single training were the best of what is now four. From scratch only mirrored at 3e-2: 56%, less than the 62% at 1e-2 on the
development images, so 1e-2 stays.

**C:** pretrained, 1,000 images, own best rate, three trainings each. The pooled head 99.7% (99.9, 99.6, 99.7), 0.93 px at 1e-2, the grid 99.9% (100.0, 99.9, 99.9), 0.47 px at 1e-3. *At least 3 times as far off:* no, twice. With 1e-3 it was four times, so half of that was the rate.

**Both together (December 25, 2026):** pretrained and with YOLO's changes, 100 images: **99.9%** (99.9, 99.9, 99.95) at 1e-2, center 0.21 px, the smallest shapes 99.6%. Better than both guesses (97 to 99% and 98 to 99.5%). So they add up: neither 58%, pretrained 92%, changes 94%, both 99.9%. With 1,000 images from scratch and the changes, the same
network gets 98.8 to 99.2% and 0.8 px. The best rate changes with it: 1e-3 for pretrained alone, 1e-2 with the changes, which was the highest rate tried. *Added on December 25, 2026, before it started:* do pretrained weights and augmentations add up with 100 images? EfficientNet-B0 pretrained and with YOLO's changes. The video session expects 97 to 99%, I expect 98 to 99.5%. And 3e-2 once for the mirrored one from scratch.

## 105. What does our small network still need to equal YOLO?

**Written:** December 25, 2026, before these trainings started. Known, 1,000 images, YOLO's changes, short training: *ours_deep_fine* with batch normalization and every cell gets 98.1% (98.4, 98.8, 97.0), YOLO 100% (one training). All that is missing is in the smallest shapes, 20 to 40 px: 94, 96 and 88% there, at least 99.8% in every other
size group. And *ours_deepwide*, which only gets 40% in the short training, got 99.6% when it was trained 15 times as long (one training).

**Test.** *ours_deep_fine* with batch normalization and every cell, the procedure of 102, three trainings each:
- *longer:* four times as long.
- *enlarged:* the images enlarged from 256 to 512 px, so a small shape covers four times as many cells.

**Prediction.** *longer* at least 99.3%, and at least 97.5% of the smallest shapes. *enlarged* at least 99%, or it breaks like *ours_deep* did at 640 px with batch normalization. The repeats of YOLO stay at 99.5% or more.

**Refuted if** neither of the two gets the smallest shapes above 97%. Then it is not about time or size.

**Changed before either of the two had started (December 25, 2026):** 104 F showed that 4 times the weight on the category gets as far as batch normalization and every cell together (97.9%, also with every miss in the smallest shapes). So both tests use that simpler version. The prediction stays.

**Result (December 25, 2026): not refuted. With four times the training, the small network practically gets as far as YOLO.** Three trainings each on the test images, *ours_deep_fine*, 4 times the weight on the category:

| | Shapes correct | The smallest, 20 to 40 px | Center |
|---|---:|---:|---:|
| Short training (107) | 97.9% (98.2, 97.9, 97.6) | 92% | 0.7 px |
| **Four times as long** | **99.7%** (99.6, 99.8, 99.7) | 98.7% | **0.27 px** |
| Enlarged to 512 px | 99.1% (99.0, 99.2, 99.1) | 96.5% | 0.6 px |
| YOLO, short training (one training so far) | 100% | 100% | 0.41 px |

- *longer at least 99.3%, and at least 97.5% of the smallest:* yes. *enlarged at least 99%:* yes.
- Its center is closer than YOLO's, with 166,516 parameters instead of 2.5 million. The training is four times as long in images shown, 400,000 instead of 100,000.
- *YOLO's repeats at 99.5% or more:* yes, 100.0, 99.9 and 100.0%, center 0.44 px on average.

**YOLO's repeats, all from scratch, three trainings each (December 25, 2026):**

| | Shapes correct | The smallest | Center |
|---|---:|---:|---:|
| 1,000 images, all augmentations | 100% (100.0, 99.9, 100.0) | 99.9% | 0.44 px |
| 1,000 images, only mirrored | **94.6%** (98.6, 88.1, 97.1) | 81% | 0.87 px |
| 100 images, all augmentations | 87.4% (86.4, 88.6, 87.3) | 71% | 1.33 px |

**YOLO with four times the training** (500 epochs, all augmentations, one training): 99.9%, center 0.36 px instead of 0.44. So with the same number of images shown, 400,000, our small network gets 99.7% (three trainings) with a center of 0.27 px, and YOLO 99.9% with 0.36 px (one training).

So the 98.6% without augmentations was the lucky one of three. YOLO needs its augmentations with 1,000 images, too: without them, one of three trainings loses 12 points. The versions with a single augmentation and with 256 px are still one training each.

## 106. Does the heatmap network need to go down to 4 x 4 cells?

**Written:** December 25, 2026, before these trainings started. Every step down lets a cell see more of the image, and the heatmap needs cells that see the whole shape: directly on 16 x 16 cells that see 31 px, it gets 11% (76). But a cell can also see 127 px without shrinking the map to 4 x 4, with dilated filters. In the short
trainings of 98 and 102, that made a big difference: 87 against 40%. The heatmap network in 68 and 76 was trained 15 times as long.

**Test.** *map_fine*: the heatmap network of 76, but the last two steps down and the first two up keep the size. 16 x 16 cells at the coarsest, each sees 127 px, 166,584 instead of 184,120 parameters. The same images, the same full-length training at 1e-3, three trainings.

**Prediction.** Within 0.5 points of the 99.2% completely correct, and at least as close to the center (0.44 px). With a full-length training, the coarse map does no harm that can be measured here.

**Refuted if** it is more than 0.5 points better or worse.

**Result (December 25, 2026): not refuted by the number I had chosen, but my reason was wrong.**

| | Everything correct | With five shapes | Center | IoU |
|---|---:|---:|---:|---:|
| 4 x 4 cells at the coarsest (68, 76), four trainings | 99.1% (99.3, 99.1, 98.6, 99.2) | 97.2% | 0.47 px | 0.94 |
| **16 x 16 cells**, three trainings | **99.5%** (99.5, 99.7, 99.4) | 98.6% | **0.27 px** | **0.97** |

- *Within 0.5 points:* yes, just about. There was little left to gain.
- *At least as close to the center:* yes, almost twice as close, in every training. So "the coarse map does no harm that can be measured here" is wrong. It costs precision, also with the full-length training, and the boxes fit less well.
- (The first attempt of this test did not use the new body at all and only repeated the old network twice, 99.0 and 99.0%. The number of parameters gave it away.)

## 107. The weight on the category, for all the others

**Written:** December 25, 2026, before these trainings started, except for *ours_deep* with 4 times the weight, where the first three learning rates were known (46, 64 and 65% on development images instead of 40 to 43%). In 102, the center and the category counted the same in every network. 104 showed that this was too little for the category in
*ours_deep_fine*. So every comparison in 102 may also have compared how well a weight of 1 suits each network.

**Test.** 1,000 images, the procedure of 102, three trainings each: *ours_deep* and *ours_deep_fine* with 16 times the weight, *ours* with 4 and 16 times, only mirrored and with YOLO's changes, *ours_deep* at 640 px and *ours_deep_fine* only mirrored with 4 times, EfficientNet-B0 with 4 times, both.

**Prediction.**
- *ours_deep* with 4 x 4 cells reaches 60 to 80% at its best weight. The finer map stays at least 15 points ahead.
- *The video session:* the drop of *ours* from 69 to 53% with YOLO's changes gets smaller with 4 times the weight, but does not disappear.
- EfficientNet gains less than 1 point with the changes and less than 3 only mirrored.

**Refuted if** the finer map is less than 5 points ahead at the best weight for both, or, for the video session's part, if *ours* with the changes is level or ahead.

**Result for the two grids (December 25, 2026): refuted, by my own limit of 5 points.** With YOLO's changes, each with its best learning rate (1e-3, except for a weight of 1), test images, three trainings each:

| Weight on the category | 4 x 4 cells: shapes correct | Center | 16 x 16 cells: shapes correct | Center |
|---:|---:|---:|---:|---:|
| 1 (102) | 40% (40, 39, 40) | 1.0 px | 87% (90, 88, 83) | 0.7 px |
| 4 | 63% (79, 57, 53) | 1.2 px | **98%** (98, 98, 98) | **0.7 px** |
| 16 | 94% (95, 93, 94) | 4.6 px | 98.6% (98.5, 98.5, 98.8) | 1.8 px |

- *4 x 4 cells reach 60 to 80%, the finer map stays at least 15 points ahead:* no. With 16 times the weight, they get 94%, only 4.5 points less. So the 47 points of 102 were mostly about a weight that did not suit them.
- What stays: the 4 x 4 cells have to pay for it with the center, 4.6 px instead of 1.2. The finer map gets both at a weight of 4, and at every weight it is better in both.

With 64 times the weight, neither gets better anymore, only the center gets much worse.

**All networks (December 25, 2026).** Shapes correct and distance to the center, three trainings each, own best learning rate for every weight:

| | Weight 1 (102) | Weight 4 | Weight 16 |
|---|---:|---:|---:|
| *ours*, only mirrored | 69% (64, 60, 84), 0.4 px | 82% (85, 74, 87), 1.3 px | 88% (89, 87, 87), 3.5 px |
| *ours*, YOLO's changes | 53% (49, 51, 59), 0.4 px | 74% (75, 55, 92), 1.3 px | 95% (96, 92, 96), 5.2 px |
| *ours_deep*, 4 x 4 cells, changes | 40%, 1.0 px | 63%, 1.2 px | 94%, 4.6 px |
| ***ours_deep_fine*, changes** | 87%, 0.7 px | **98%, 0.7 px** | 99%, 1.8 px |
| *ours_deep_fine*, only mirrored | 87%, 0.5 px | 90% (90, 90, 89), 0.6 px | |
| *ours_deep*, enlarged to 640 px, changes | 93%, 0.6 px | **98%** (99, 98, 98), 1.0 px | |

(64 times the weight, with the changes: *ours_deep* 95% and 15 px, *ours_deep_fine* 99% and 7 px.)

- *The video session: the drop of* ours *with YOLO's changes gets smaller at 4 times the weight, but does not disappear:* yes, from 16 to 8 points. At 16 times it turns around, and the changes are ahead by 7. So that the changes hurt our small network was also about the weight, not about too little time.
- The enlarged images and the finer map get to the same place, 98%. Both give the network more cells on the shape. With 4 x 4 cells, the network can have the category or the center, but not both.

**EfficientNet-B0 with 4 times the weight (December 25, 2026), three trainings each, own best rate:** with the changes 99.2% (99.4, 99.4, 98.8) at 3e-3, center 0.8 px. With the normal weight it was 98.8%. Only mirrored 97.3% (96.4, 98.4, 97.1) at 1e-2, 0.9 px, before 94%.
- *Less than 1 point with the changes:* yes, 0.4. *Less than 3 only mirrored:* no, about 3.3.
- So only mirrored, EfficientNet is ahead of YOLO (94.6%, see 105). With the changes, YOLO stays ahead by 0.8 points, all of it in the smallest shapes (97.0 against 99.9%). EfficientNet sees them at 256 px, YOLO at 640.

## 108. The learning rate in the published videos, the boxes and the data study

**Written:** December 25, 2026. This is a check without a prediction, after 102 had shown that one learning rate for everybody can be unfair. It was started before 13, 14 and the boxes were recorded. One training at another rate each, more where it moved.

**Published, all with 1e-3, scored on the validation images:**

| | 1e-3 | Other rates |
|---|---|---|
| Video 1, stuck center | 3.2 px | 4.2 (3e-4), 3.0 (3e-3), 3.1 px (1e-2), see 47 |
| Video 2, dense layers trained on the left half | 61, 54, 60 px | 61 px (3e-3), 81 px (3e-4) |
| Video 3, 5% random colors | 88.5, 80.2, 73.7% | 89.3, 82.1, 84.3% (3e-3), 87.5% (1e-2), 55.5% (3e-4) |
| Video 3, 1% random colors | 45.8, 45.0, 44.3% | 44.9% (3e-3), 45.4% (1e-2) |
| Video 4, 20% wrong names, 10,000 images | 69.7, 72.9, 74.4% | 77.3% (3e-3), 73.4% (1e-2) |
| Video 4, wrong centers, 10,000 images | 7.7 px | 6.7 px (3e-3) |

Nothing here changes what the videos say. The 5% random colors gain 4 points on average, less than the difference between two trainings.

**The data study (57, 81):** 29 sets with 1e-3, 3e-3 and 1e-2, and 3e-2 if 1e-2 was the best. One training each on 3,000 development images (for 1e-3 the first training on the test images), then three with the best rate on the test images. Shapes correct with random colors, before and after:

| | 1e-3 | Best rate | |
|---|---:|---:|---:|
| 1,000 diverse and 99,000 similar | 44% | 44% | 1e-3 |
| 3,000 diverse and 297,000 similar | 46% | 47% | 1e-2 |
| 10,000 diverse | 99.8% | 99.8% | 1e-3 |
| 3,000 diverse | 84% | **97%** | 1e-2 |
| ... and 7,000 similar | 92% | 97% | 3e-3 |
| Only the 1,000 diverse | 45% | **87%** | 3e-2 |
| The 1,000 diverse shown 10 times as often | 63% | 84% | 1e-2 |
| ... 1,000 times as often | 49% | **95%** (99, 93, 92) | 3e-2 |
| ... weight of 10 in the loss | 48% | 52% | 1e-2 |
| Only 10,000 of the similar ones left | 59% | 79% | 1e-2 |
| 10,000 more similar ones | 45% | 41% | 1e-2 |
| 100, 3,000, 10,000 new diverse ones | 48, 67, 95% | 45, 77, 95% | 1e-2, 3e-3, 1e-3 |
| Random hue, not one diverse image | 100% | 100% | 3e-3 |
| Only triangles are blue, 10,000 images: blue rectangles | 51% | 87% (100, 62, 99) | 3e-3 |
| No blue triangles, 10,000 images: blue triangles | 91% | 99% | 3e-3 |
| Dense layers, 10,000 diverse and 90,000 similar | 44% | 80% (93, 71, 78) | 3e-2 |
| Heatmap, the same | 96% | 96% | 1e-3 |

So similar images hurt at every learning rate. But several remedies had looked useless only because of the rate: training on the 1,000 diverse images alone, or showing them much more often. The best rate for these two is the highest one tried, one step further follows, and the other remedies, too.

**All remedies with their own best rate (December 25, 2026)**, 1,000 diverse and 99,000 similar images to start with (44%), three trainings each:

| Remedy | Random colors correct |
|---|---:|
| Loss of the diverse images x 10, 30, 100, 1,000 | 52, 50, 50 and 49% |
| Diverse images 10 times as often | 84% (80, 84, 87) |
| 30 times | 86% (89, 83, 87) |
| 100 times | 92% (93, 96, 88) |
| 1,000 times | 95% (99, 93, 92) |
| Half of every batch | 94% (96, 91, 94) |
| Only 10,000 similar images left | 79% (78, 77, 83) |
| 3,000 left | 86% (85, 87, 87) |
| 1,000 left | 85% (82, 84, 88) |
| None left, only the 1,000 diverse | 87% (86, 88, 87) |
| 100 more diverse images | 45% (48, 43, 43) |
| 1,000 more | 49% (55, 43, 48) |
| 3,000 more | 77% (75, 78, 78) |
| 10,000 more similar ones | 41% (46, 37, 41) |

3e-2 was the best rate for 30 and 1,000 times, half of every batch, only the 1,000 diverse and 1,000 more, and it was the highest one tried. 1e-1 is worse for 1,000 times (90 instead of 98%) and for only the 1,000 diverse (71 instead of 86%, both on the development images). The other three were not tried at 1e-1.

**With more weight on the shape category (December 25, 2026).** In 107, four times the weight brought our network from 94 to 98%, so does it change this comparison? Main sets at their best rate from above, one training each with 4 and 16 times the weight, random colors correct on the test images:

| | Weight 1 (three trainings) | 4 | 16 |
|---|---:|---:|---:|
| 1,000 diverse and 99,000 similar | 44% | 44.8% | 44.9% |
| 10,000 diverse | 99.7% | 99.8% | 99.6% |
| 3,000 diverse and 7,000 similar | 96.7% | 95.4% | 95.8% |
| Only 3,000 diverse | 97.3% | 97.0% | 96.9% |
| Only the 1,000 diverse | 87.2% | 91.0% | 72.3% |
| The 1,000 diverse shown 1,000 times as often | 94.8% | 99.0% | 87.1% |
| 3,000 more diverse images | 76.9% | 69.8% | 72.4% |

Nothing turns around. With 16 times the weight, the sets with only 1,000 different diverse images get worse, and the center gets 3 to 17 times as far off. Their rate of 3e-2 was chosen for the normal weight.

**Similar positions with the dense layers (December 25, 2026), three trainings each:** 92.2% (94.3, 92.1, 90.3) at 1e-3, center 1.5 px off. With random positions as an augmentation 99.5% (99.5, 99.5, 99.5) at 3e-2, 0.28 px. The soft-argmax gets 100% and 0.09 px without it. 3e-4 follows for the first number, and for the three
other sets whose best rate was 1e-3, the lowest one tried.

## 109. Five ways to answer: more answers than shapes, a grid like YOLO's, and questions like DETR's

**Written:** December 25, 2026, before these trainings started (seen: a test on random images that everything runs). Two questions from the video: would dense layers and the soft-argmax find five shapes more often if they had more than five answers? And how do YOLO's grid and DETR's questions compare with them?

**Test.** The images, training and scores of 76 (1 to 5 shapes, 15,000 steps, the body of the heatmap network for all). The loss has the same parts with the same weights as for the dense layers.
- *dense_big* and *average_big* with 10 and 20 answers. The cheapest pairing decides which answer is responsible, as before.
- *yolo_8* and *yolo_16*: 8 x 8 and 16 x 16 cells. Each one says whether a center lies in it, where, how large the shape is and what it is, with one convolution that reads the features of its cell. If two centers share a cell, only one can be learned.
- *detr_5* and *detr_20*: 5 or 20 learned questions look at 16 x 16 cells, three layers with self-attention and cross-attention.

One training each at 1e-3 first, then two more, then 3e-4 and 3e-3 for each.

**Prediction.** Images with everything correct (known: dense layers 79%, soft-argmax 77%, heatmap 99%):

| | The video session | Mine |
|---|---:|---:|
| Dense layers, 20 answers | 83 to 90% | 78 to 84% |
| Soft-argmax, 20 answers | 80 to 88% | 78 to 88% |
| *yolo_16* | at least 97% | 97 to 99% |
| *yolo_8* | lower than *yolo_16* | lower by about as much as two centers share a cell |
| *detr_5* | 90 to 96% | 80 to 95% |
| *detr_20* | better than *detr_5* | better than *detr_5* |

I expect less from more answers for the dense layers, because all of them read the same 256 numbers, however many there are.

**Refuted if** dense layers or the soft-argmax get within 5 points of the heatmap with 10 or 20 answers.

**Result at 1e-3 (December 25, 2026): not refuted.** Three trainings each, five where it says so. The number behind the slash is for images with five shapes:

| | Everything correct | The trainings | Center |
|---|---:|---|---:|
| Heatmap (76, 106) | **99%** / 97% | 99.3, 99.1, 98.6, 99.2 | 0.47 px |
| *yolo_8* | **96.5%** / 91% | 96.5, 96.5, 96.5 | 0.47 px |
| *yolo_16* | 95.6% / 90% | 95.0, 95.5, 96.3 | 0.54 px |
| *yolo_4*, two centers share a cell in 3% of the images | 94.2% / 87% | 94.1, 94.5, 94.0 | 0.52 px |
| *detr_20* | 94.2% / 84% | 93.2, 94.7, 94.6 | 1.02 px |
| *detr_5* | 92.0% / 78% | 92.5, 92.6, 90.8 | 1.24 px |
| Dense layers, 20 answers | 84.8% / 62% | 83.9, 85.7, 84.9 | 1.42 px |
| Dense layers, 10 answers | 82.1% / 52% | 83.7, 81.8, 80.8 | 1.48 px |
| Dense layers, 5 answers (76), five trainings | 79% / 43% | | 1.6 px |
| Soft-argmax, 10 answers | 78.9% / 52% | 83.7, 74.0, 78.9 | 1.42 px |
| Soft-argmax, 20 answers | 78.7% / 45% | 78.5, 75.6, 82.1 | 1.49 px |
| Soft-argmax, 5 answers (76), five trainings | 77% / 44% | | 1.7 px |

- *Dense layers with 20 answers:* mine (78 to 84%) and the video session's (83 to 90%) both nearly fit, 84.8%. With 64 answers it is 82% again (111). *Soft-argmax with 20:* below the video session's 80 to 88%, at the bottom of mine.
- *yolo_16 at least 97%, yolo_8 lower:* no, the coarser grid is the better one. With 4 x 4 cells, shared cells cost it the images it cannot get.
- *DETR:* as expected, and better with 20 questions than with 5.

Other learning rates follow, and for DETR also the settings of the original and longer trainings (116).

## 110. The data study in gray

**Written:** December 25, 2026, before these trainings started. The question: a random hue repairs the similar images completely, so clearly the network struggles because of the shortcut over the color. What if it never saw a color, only brightness? Measured beforehand on the colors of the similar images: red rectangles are 93 bright on average
(0 to 255), green circles 142, blue triangles 62. Guessing the shape from the brightness alone is correct for 82% of them, so gray weakens the shortcut but does not remove it. And in 6% of the diverse images, shape and background differ by less than 5 of 255 in gray (12% by less than 10), in color never by less than 10.

**Test.** The averaging network of the data study, which gets the brightness in all three channels, in training and test.
- *gray:* 1,000 diverse and 99,000 similar images, only similar ones, 10,000 diverse, 3,000 diverse, 3,000 diverse and 7,000 similar, only 1,000 diverse.
- *light:* the same in gray, and in the training every image gets another contrast and brightness and half of them are inverted. That is what the random hue is for colors.

Every set gets its own learning rate, then three trainings, as in 108. In all the other videos, the color never tells the shape, so there is no such shortcut. There, gray only takes information away, or makes it easier with few images: *ours_deep_fine* with 1,000 images and 4 times the weight (107), once in gray, only mirrored and with YOLO's changes.

**Prediction.**
- *gray, 1,000 diverse and 99,000 similar:* 80 to 97%, far more than the 44% in color, because 18% of the similar images can't be explained by the brightness, so the network has to look at the shape. *Only similar ones:* 70 to 95%.
- *light:* at least 95% for both, but less than the 100% of the random hue.
- *gray, 10,000 diverse:* 95 to 99%, less than the 99.8% in color, because of the shapes that almost disappear.
- *Only 1,000 diverse:* within 5 points of the 87% in color.
- The bench network within 2 points of its 98% in color.

**Refuted if** *gray* stays below 60% with 1,000 diverse and 99,000 similar images. Then a shortcut that is correct in 82% of the images is enough to keep the network from learning the shape.

**Result for the network of 107 (December 25, 2026):** 1,000 images, 4 times the weight, own best rate, three trainings each. With YOLO's changes 96.2% in gray (96.2, 96.4, 95.9) and 97.9% in color, only mirrored 88.9% (88.5, 90.3, 87.8) and 89.7%. So gray costs up to 2 points, all of them in small shapes, and it does not make learning from few images easier.

**Result for the data study (December 25, 2026).** Random colors correct on the test images, own best rate, three trainings each:

| Images | In color (108) | *gray* | *light* |
|---|---:|---:|---:|
| 1,000 diverse and 99,000 similar | 44% | **73%** (72, 71, 77) | **99.8%** (99.8, 99.7, 99.8) |
| Only 100,000 similar | | 59% (52, 60, 64) | 99.8% (99.8, 99.9, 99.6) |
| 10,000 diverse | 99.8% | 99.1% (99.3, 98.9, 99.0) | 99.5% (99.5, 99.5, 99.4) |
| 3,000 diverse | | 97.9% (98.0, 97.9, 97.9) | |
| 3,000 diverse and 7,000 similar | 97% | 98.6% (98.6, 98.8, 98.4) | |
| Only 1,000 diverse | 87% | 87.6% (87.4, 84.5, 90.8) | 96.4% (96.8, 96.3, 96.1) |

- *80 to 97% for 1,000 diverse and 99,000 similar in gray:* no, 73%. *70 to 95% for only similar ones:* no, 59%. *light at least 95% for both, but less than the random hue:* yes. *10,000 diverse 95 to 99%:* 99.1%, just above. *Only 1,000 diverse within 5 points:* yes.
- Not refuted, but closer than I thought: a shortcut that is correct in 82% of the images costs 26 points, against 56 for the color.
- **The network switches from the color to the brightness.** With only similar images in gray, bright circles (yellow) are 100, 100 and 100% correct and dark ones (blue) 0, 0 and 0%. Blue triangles are 98, 99 and 100% correct, yellow ones 3, 10 and 12%. With 1,000 diverse images, yellow circles are 100% correct in all three and yellow rectangles 17, 8 and 31%.
- *What the dark circles are called:* trained again and kept, three trainings with only similar images: blue circles are called a rectangle in 84, 87 and 91%, a triangle in 15, 13 and 8%. A circle has to be bright: from black to white, it is always a circle from half brightness on. With *light*, it is a circle in every hue and every gray, in all three.
- What helps is the same as for colors: not taking the hint away, but making it random. And with only 1,000 diverse images, random brightness brings 9 points, because it is also an augmentation.

## 111. From dense layers to YOLO's grid, one step at a time

**Written:** December 25, 2026, before these trainings started. The idea for the video: the dense layers sort their answers by themselves, every answer gets an area of the image. What if we tell every answer its area from the start? Then the areas are a grid, and a dense head turns into YOLO's in a few steps. It also happened like that: the first YOLO
(Redmon et al., 2016) predicts its 7 x 7 grid with dense layers, the second one (2017) replaces them with convolutions. Known (109, one training each): dense layers with 5, 10 and 20 answers 79, 84 and 84%, *yolo_8* 96.5%.

**Test.** The images, body, training and scores of 109, always 8 x 8 = 64 answers, three trainings each:
1. *dense_big_64:* dense layers with 64 answers, and the cheapest pairing decides who is responsible. Only more answers.
2. *dense_grid_8:* no pairing anymore. Answer k is responsible for the shape whose center lies in cell k.
3. *dense_offset_8:* every answer only says where in its own cell the center is, not where in the image.
4. *own_grid_8:* every answer only reads the features of its own cell, not all of them. 17.1 million parameters become 0.7 million.
5. *yolo_8:* all cells share the same weights, 0.19 million. Checked: if every cell of 4 gets the same weights, it gives exactly the answers of 5.

**Prediction.** Images with everything correct: 80 to 86%, 82 to 90%, 86 to 93%, 92 to 96%, and 96.5% for the last one. The largest step is the one from 3 to 4, because all 64 answers of the dense layers still have to share the same 256 numbers.

The video session wrote down its own at 9:38, before the first result: 82, 87, at most 2 points more for step 3 (for a dense layer, the position of the cell is only a constant that its bias can learn), 95 and 96 to 97%. Its reason for sharing the weights: with few images, every cell on its own only sees a few shapes. So steps 2, 4 and 5 are also
trained with 10,000 instead of 100,000 images, and there step 5 should gain more on step 4.

**Refuted if** the steps do not get better in this order by more than the differences between trainings, or if another step brings more than the one from 3 to 4.

**Added after the first training of each step (82.0, 86.2, 90.8, 95.2 and 96.5%):** step 3 brings more than the video session and I expected. Two things change in it: every answer starts in its own cell and not in the middle of the image, and what it says is divided by 8, so it can be more precise. *dense_middle_8* is step 2, but every answer
starts in the middle of its cell. If the start is the reason, it gets within 1.5 points of step 3. My guess: it closes less than half of the gap, and the scale does the rest. Three trainings.

**Result (December 25, 2026): the staircase holds in every training, but the largest step is another one than both of us expected.** Three trainings each:

| | Everything correct | With five shapes | Center | Parameters |
|---|---:|---:|---:|---:|
| 1. 64 answers, paired | 81.9% (82.0, 81.7, 82.1) | 55% | 1.50 px | 17.1 million |
| 2. Every answer has its cell | 84.7% (86.2, 83.6, 84.4) | 62% | 1.45 px | 17.1 million |
| 3. It only says where in its cell | 91.1% (90.8, 90.8, 91.7) | 77% | 1.14 px | 17.1 million |
| 4. It only reads its own cell | 95.1% (95.2, 95.0, 95.1) | 89% | 0.60 px | 0.71 million |
| 5. All cells share their weights: YOLO's grid | 96.5% (96.5, 96.5, 96.5) | 91% | 0.47 px | 0.19 million |

- *Better at every step:* yes, in all three trainings.
- *The largest step is from 3 to 4:* refuted. It is from 2 to 3, 6.4 points, 15 with five shapes. The video session had expected at most 2.
- Its count on 400 images: whether the dense layers get 20 or 64 answers, only 8 or 9 of them ever find a shape. Four are responsible for the corners, four for the space in between.

**With 10,000 instead of 100,000 images (December 25, 2026), three trainings each, the same length:**

| | Everything correct | With five shapes | Step before | The same step with 100,000 |
|---|---:|---:|---:|---:|
| 2. Every answer has its cell | 50.6% (49.6, 51.2, 51.1) | 7% | | |
| 4. It only reads its own cell | 83.4% (83.2, 83.6, 83.4) | 64% | +32.8 | +10.4 |
| 5. All cells share their weights | 87.1% (88.2, 85.1, 88.0) | 73% | +3.7 | +1.4 |

*Step 5 should gain more on step 4 with fewer images:* yes, 3.7 instead of 1.4 points. But the large difference is the dense layers: with a tenth of the images, they lose 34 points, YOLO's grid loses 9. Only 1e-3 so far.

**Why step 3 helps (December 25, 2026):** *dense_middle_8* starts every answer in the middle of its cell, but still says where in the whole image the shape is: 86.7% (86.6, 86.6, 86.9), three trainings. That closes 2.0 of the 6.4 points between step 2 (84.7%) and step 3 (91.1%).
- *The start is the reason (within 1.5 points of step 3):* refuted. *It closes less than half of the gap:* yes, about a third.
- So the rest, 4.4 points, comes from the scale: the same change of an output moves the answer an eighth as far, so it can be more precise. That is what is left between the two, not a test of its own.

**Why only 8 of 64 answers are ever used (December 25, 2026):** 2,000 separate images, 5,993 shapes, three trainings each. With the pairing, 8, 9 and 8 of the 64 dense answers ever find a shape. If the cell decides (step 2, the same layers), all 64 do, in all three, and so do YOLO's 64 cells. The video session saw how it happens: at the start,
the pairing picks 27 to 29 different answers for eight images, after 5% of the training only 9 to 11. The answers that fit best already are picked, so only they get better, and the others learn to predict nothing.

**Rates for 10,000 images, one training each:** 1e-3 stays the best. Step 2 gets 27, 50 and 35% at 3e-4, 1e-3 and 3e-3, step 5 gets 75, 88 and 87%.

**Every step with its own best rate (December 25, 2026).** Until here, everything had 1e-3. The rates were compared on separate images, three trainings each at the best one:

| | Rate | Everything correct | With five shapes | Center |
|---|---|---:|---:|---:|
| 1. 64 answers, paired | 3e-3 | 86.9% (86.4, 87.8, 86.4) | 65% | 1.34 px |
| 2. Every answer has its cell | 1e-3 | 84.7% (86.2, 83.6, 84.4) | 62% | 1.45 px |
| 3. It only says where in its cell | 3e-3 | 91.5% (92.0, 91.0, 91.5) | 78% | 1.02 px |
| 4. It only reads its own cell | 1e-3 | 95.1% (95.2, 95.0, 95.1) | 89% | 0.60 px |
| 5. All cells share their weights | 3e-3 | 96.6% (96.8, 96.6, 96.4) | 93% | 0.44 px |

- **Step 2 brings nothing anymore.** So "better at every step", written above, only holds at 1e-3. All 64 answers find shapes (8, 9 and 8 with the pairing, also at 3e-3), but that alone does not make the images more often correct. The largest step stays the one to "where in its own cell".
- At 3e-3, step 2 gets 44, 56 and 81%, it only starts to learn after 2,000 to 3,000 steps. *dense_middle_8* gets 0% three times at 3e-3. I had guessed that the start in the middle of the image is the reason. Refuted, because this one starts in its own cell. An answer inside its own cell (step 3) has no problem with the same rate, so it is the
  scale of the answer.
- **More answers, from 109, at 3e-3:** the soft-argmax gets 86.3% (82.9, 88.3, 87.7) with 10 and 86.4% (86.7, 85.9, 86.6) with 20 answers, at 1e-3 it was 79% for both. So more answers do help it, from 77% with 5. Dense layers with 20 answers 85.2% (86.7, 85.2, 83.8), at 1e-3 84.8%.
- 1e-2 for steps 1 and 5 and the soft-argmax, because 3e-3 was the highest: open.

## 112. Do ImageNet networks go by texture? The known test, with finished networks

**Written:** December 25, 2026, after the results, so this is a check and no prediction. Geirhos et al. (2019) showed networks 1,280 images with the shape of one thing and the texture of another. Shape bias: how often an answer follows the shape, if it follows one of the two. People: 96%. We ran 20 finished networks of torchvision on
the original images (CC BY 4.0). No training.

| | Shape bias |
|---|---:|
| AlexNet, VGG-16 | 24%, 8% |
| ResNet-50, first and second set of weights | 21.5% (22.1% in the paper), 17% |
| ResNet-152, both | 24%, 23% |
| DenseNet-121, MobileNetV3 large, EfficientNet-B0, V2-S | 21%, 24%, 24%, 32% |
| ConvNeXt tiny, base | 22%, 24% |
| Swin transformer tiny, base | 18%, 20% |
| Vision transformer, patches of 32 px, 16 px, 16 px large | **60%**, 38%, 29% |
| The same with 3.6 billion other images first, 16 px, 16 px large | 33%, 50% |

So networks trained on ImageNet mostly go by texture. "Transformers less so" is true for the plain vision transformer, most of all with large patches, but not for Swin. A newer paper (Burgert et al., 2025) argues that the test asks for a choice, and that CNNs mainly need local shape. That is why 113 asks differently.

**Can it be fixed?** The authors published three more ResNet-50, loaded here so that only numbers are read from the files. Shape bias, and what they see in the five images of a cat with the skin of an elephant:

| Trained on | Shape bias | Published by the authors | Cat with elephant skin |
|---|---:|---:|---|
| Normal photos | 21.5% | 22.1% | 5 of 5 elephant |
| The same photos in random painting styles, so the texture says nothing | **81.4%** | 81.4% | **5 of 5 cat** |
| Both | 34.6% | 34.7% | 1 cat, 4 elephant |
| Both, then normal photos again | 20.5% | 20.5% | 5 of 5 elephant |

So a random texture in the training fixes it, if there are no normal photos in the training. In the five images, the plain vision transformer with 32 px patches says elephant, too.

*Corrected on December 25, 2026:* this said that further training on normal photos undoes the fix completely. Wrong: the last network continues from the third one, trained on both, not from the one that only saw painting styles. So what is measured is 34.6% back to 20.5%. Nobody has shown us yet what happens to the 81.4%.
For the image cat2-elephant1, the best single predictions are, in the order of the table: African elephant 49%, Persian cat 59%, Persian cat 87%, Indian elephant 96%. On normal photos, the four get 76.1, 60.2, 74.6 and 76.7% correct (the paper). The one with the most shape is the worst there.

## 113. Color, texture or shape: what does a network go by if all three give the answer?

**Written:** December 25, 2026, before these trainings started. The question: a network is supposed to learn a shape, but the color gives the answer just as well. Which one does it take, does that depend on the network, and how can it be pushed toward the shape, or toward the texture?

**Test.** 10,000 images of 224 px. Rectangles are dark red and striped, circles yellow and dotted, triangles blue and checkered, always. (Changed from red, green and blue after one training, in which our small network went by color in 100%, because red and green look alike to many people. The new colors also differ clearly in brightness, 58, 197 and 104 of 255, so in gray the brightness gives the shape away completely.) Size, place, angle and background are random. In the test, shape, color and texture say three different things, so every answer goes by exactly one of them (3,000 images). 1,500 steps of 64 images, three trainings.
- *Networks:* our small one from scratch, EfficientNet-B0, ResNet-50, ViT-B/32, ViT-B/16 and Swin-T, from scratch, pretrained on ImageNet, or frozen with only the last layer learning. The same again with random colors, so it is only texture against shape.
- *Remedies*, for the small network, EfficientNet and ViT-B/32 pretrained: gray, gray with random brightness, random color, color with noise and blur, another random texture on the shape, color and texture, 5% of images in which nothing agrees. And in the other direction: the image cut into 49 pieces and mixed, so there is no shape left.

**Prediction.**
- With all three, every network from scratch goes by color in at least 80% of the images. The pretrained ones go more by texture, but color still leads.
- Only texture against shape: EfficientNet and ResNet pretrained go by texture in at least 70%, ViT-B/32 in less than the two.
- Random color alone does not bring the shape, but the texture, in at least 60%. Gray, too. Random color and random texture together bring the shape in at least 90%.
- 5% of images in which nothing agrees bring the shape in at least 60%.
- Mixed pieces bring the shape below 10%.

**Refuted if** random color alone brings the shape in at least 80%. Then the texture is not the next shortcut.

**Result (December 25, 2026): not refuted.** Share of the answers that go by the shape, the color and the texture, when all three disagree, three trainings each:

| Network, color and texture both fit in the training | Shape | Color | Texture |
|---|---:|---:|---:|
| From scratch: our small one, EfficientNet-B0, ResNet-50, ViT-B/32 | 0% | 99 to 100% | 0 to 1% |
| EfficientNet-B0, pretrained | 9% | 42% | 49% |
| ResNet-50, pretrained | 21% | 38% | 41% |
| ViT-B/32, pretrained | 12% | 59% | 29% |
| ViT-B/16, pretrained | 12% | 56% | 31% |
| Swin-T, pretrained | 19% | 47% | 34% |
| The same five, only the last layer learns | 40, 55, 37, 39 and 62% | 9 to 22% | 26 to 51% |

| Remedy | EfficientNet, pretrained | ViT-B/32, pretrained | Our small one, from scratch |
|---|---:|---:|---:|
| Nothing | 9% shape | 12% | 0% |
| Gray | 30% | 18% | 5% |
| Gray, random brightness | 39% | 34% | 14% |
| Random color | 29% (71% texture) | 42% (56% texture) | 4% (93% texture) |
| Color, noise and blur | 41% | 60% | 9% |
| Random texture | 19% (80% color) | 7% (93% color) | 0% (100% color) |
| **Random color and texture** | **100%** | **100%** | 38% |
| **5% of the images in which nothing agrees** | **100%** | **98%** | 12% |
| Cut into 49 pieces and mixed | 10% | 3% | 0% |

- *Every network from scratch goes by color in at least 80%:* yes, 99 to 100%, the vision transformer, too. *Pretrained ones more by texture, but color still leads:* only for the three transformers. In EfficientNet and ResNet, the texture is slightly ahead.
- *Only texture against shape:* EfficientNet 70% and ResNet 75% texture, ViT-B/32 51%. As expected.
- *Random color alone brings the texture in at least 60%:* yes for two of three, ViT-B/32 56%. *Both random bring the shape in at least 90%* and *5% exceptions at least 60%:* yes for the pretrained ones, no for our small network. In 96,000 images shown, it does not learn the shape well enough: with both random, it only gets 86 to 97% where all hints agree.
- *Mixed pieces below 10%:* yes, 0 to 10%.
- **Training the whole network on images with a shortcut takes the shape away.** In all five pretrained networks, going by the shape falls from 37 to 62% with only the last layer learning to 9 to 21%.
- Other learning rates (three times lower and higher, one training each) change the share of the shape by up to 12 points. Color and texture move more: ViT-B/32 goes by color in 99% at one of them, EfficientNet in 61% (texture 33%). So which of the two is ahead in a pretrained network depends on the rate. That the color wins from scratch, and that the
  shape loses in all of them, does not.

## 114. Take one hint away, and the network takes the next one

**Written:** December 25, 2026, before these trainings started. In gray, the network went from the color to the brightness (110). Is that a rule?

**Test.** Color, texture, size and place all give the shape away: rectangles are dark red, striped, large and on the left, circles yellow, dotted, medium and in the middle, triangles blue, checkered, small and on the right. In the test, all of them are random. We see which one the answers follow, make that one random in the training, and train again, until
only the shape is left. Our small network from scratch and EfficientNet-B0 pretrained, three trainings per step.

**Prediction.** At every step but the last, one hint is followed in at least 60% of the images and the shape in less than 50% (guessing: 33%). The order: color, then texture or size, then place. After the last one, the shape is followed in at least 95%.

**Refuted if** the network goes by the shape in more than 60% of the images while a hint is still left.

**Result (December 25, 2026): the rule holds for color, size and texture, and is refuted for the place.** What the answers follow (guessing: 33%), average of three trainings per step:

| Hints that are left | Our small network, from scratch | EfficientNet-B0, pretrained |
|---|---|---|
| All four | color 90%, shape 36% | size 66%, shape 54%, texture 50%, color 47% |
| After the first | size 86%, shape 35% | color 68%, texture 57%, shape 49% |
| After the second | texture 93%, shape 35% | texture 65%, shape 58% |
| Only the place | shape 84%, place 44% | shape 73%, place 55% |
| None | shape 85% | shape 100% |

- *One hint at every step in at least 60%:* yes, until only the place is left. *The shape in less than 50%:* yes for the small one, for EfficientNet 49 to 58%.
- With only the place left, both go by the shape in more than 60%. That was the condition for a refutation. Our small network averages over the whole image and hardly knows where something is, but EfficientNet does.
- The order is not the same: the small one takes the color first, EfficientNet the size. *After the last one at least 95%:* EfficientNet yes, the small one 85%.

## 115. Why does the heatmap go back up to 64 x 64 cells?

**Written:** December 25, 2026, before these trainings started. The question for the video: the heatmap network goes down to 4 x 4 cells and then up to 64 x 64. Why not only to 16 x 16?

**Test.** The network, images and training of 76, but the way back up stops at 32 x 32 or 16 x 16 cells. The peak in the target stays 1.5 cells wide, the search for peaks 3 x 3 cells. Three trainings each. Also on two circles that are 24, 20 and 16 px apart.

**Prediction.** Images with everything correct (64 x 64: 99%):
- *The video session:* 97 to 99% with 32 x 32, 88 to 95% with 16 x 16. The center stays below 1 px, because the offset takes care of it. What gets lost are shapes that are close together: with cells of 16 px, two centers 24 px apart have no valley between their peaks. Less than 20% at 24 px.
- *Mine:* 98 to 99% and 94 to 98%, because in these images the centers are never closer than 24 px and rarely closer than 40. The rest as above.

**Refuted if** 16 x 16 cells get at least 98%.

**Result (December 25, 2026), three trainings each:**

| Cells at the end | 16 x 16 | 32 x 32 | 64 x 64 |
|---|---:|---:|---:|
| Images with everything correct | 98.9% (98.8, 98.9, 98.9) | 99.0% (98.8, 98.7, 99.4) | 99% |
| Two circles of 24 px, 32 px apart, both found | 17% (10, 22, 19) | 89% (82, 96, 90) | 96% (94, 98, 98) |
| The same, 28 px apart | 3% (2, 4, 3) | 49% (30, 68, 50) | 66% (65, 68, 66) |
| The same, 24 px apart | 0% | 5% (2, 12, 2) | 5% (6, 5, 5) |

- **Refuted:** 16 x 16 cells get 98.9%. Both guesses were too low (88 to 95% and 94 to 98%). In these images, the centers are rarely close enough for it to matter.
- *The center stays below 1 px:* yes, 0.63 to 0.71 px with 16 x 16 cells and 0.55 to 0.58 px with 32 x 32.
- *Shapes close together get lost, less than 20% at 24 px:* yes, but the 64 x 64 cells don't find them there either. The difference shows at 28 and 32 px, two cells of 16 px.

So the way back up is there for shapes that are close together, and 32 x 32 cells do most of it. For everything else in these images, 16 x 16 cells would do. The images with two circles are the ones of 75, 400 pairs per distance.

## 116. Where does DETR end up?

**Written:** December 25, 2026, before these trainings started. "DETR gets better with more training" is no conclusion. Known: with up to 5 shapes 93.9% of the images completely correct (20 questions, 109, two trainings), with up to 100 small shapes 27% (three trainings of 15,000 steps) and 50% with four times as many (one). Always three layers, 1e-3
and one loss at the end. The original (Carion et al., 2020) has a loss after every layer, six layers, 1e-4, and a tenth of that for the convolutions.

**Test.**
1. *Settings*, 15,000 steps, chosen on separate images (3,000 and 1,000): 1e-4, 3e-4 and 1e-3, each with and without a loss after every layer. With the best one six layers, and a tenth of the rate for the convolutions.
2. *Length:* with the best settings 30,000, 60,000, 120,000 steps and so on, every length its own training with its own shrinking rate. It is a plateau if two doublings in a row bring less than 1 point each. Three trainings for the last length.
3. *The others:* dense layers, YOLO's grid and the heatmap at the longest length, one training each.

4. *Without self-attention:* the 20 questions cannot see each other, everything else as in 109. The paper says that they look at each other so that two of them do not take the same shape. Three trainings.

**Prediction.**
- *The video session:* with up to 5 shapes, 97 to 98.5%, as good as the grid, not better than the heatmap. With up to 100, a plateau between 75 and 90%, below the 97% of the grid. The losses after every layer bring more than the best learning rate.
- *Mine:* 97 to 99% and 80 to 95%. The losses after every layer bring at least 10 points with up to 100 shapes, and less than 2 with up to 5. The best rate is 3e-4 or less. The dense layers gain less than 5 points with up to 5 shapes.
- *Without self-attention:* the video session expects 5 to 15 points less, and mostly two answers on the same shape. Mine: less than 5 points less. Every question can also learn its own area, like the answers of the dense layers.

**Refuted if** DETR still gains more than 1 point per doubling at 240,000 steps. Then there is no conclusion yet.

**Added on December 25, 2026, before the long trainings (noticed by the session that reviews the videos):** with up to 100 shapes, DETR has exactly 100 questions, and the dense layers have exactly 100 answers. So there are no spare ones, while the grid has 1,024 cells and the heatmap 4,096. In 109, spare answers helped: 79 to 85% for the
dense layers, 92.0 to 94.2% for DETR. The original DETR has many more questions than objects in nearly every photo. *Control:* 200 questions and 200 dense answers, everything else the same, 15,000 steps, one training each, compared on separate images. My guess: DETR 30 to 40% instead of 27, the dense layers less than 6% instead of 2. If DETR gains
more than 3 points, the long trainings use 200 questions.

**Result of the control (December 25, 2026), one training each, 1,000 separate images:** DETR with 200 questions 35.0%, with 100 it was 29.9, 27.5 and 25.7% (test images 32.9 against 28.5, 27.1 and 26.5%). That is more than 3 points, so the long trainings use 200 questions. The dense layers with 200 answers 1.0%, with 100 answers 1.0 to 1.2%: spare
answers do not help them here. My guess of 30 to 40% was correct, the one for the dense layers (under 6%), too.

**The dense layers with fewer shapes (December 25, 2026), one training each, separate images (test images):** each with three rates, 1e-3, 3e-3 and 1e-2, and with as many answers as shapes or twice as many.

| Up to | As many answers as shapes, best rate | Twice as many, best rate |
|---:|---:|---:|
| 3 shapes | 77.6% (76.8), 3e-3 | 77.6% (75.7), 1e-2 |
| 10 | 34.0% (31.8), 3e-3 | **50.3%** (47.8), 1e-3 |
| 30 | 13.5% (15.1), 3e-3 | **20.8%** (22.3), 1e-3 |
| 100 | 1.0 to 1.2%, only 1e-3 so far | 1.0%, only 1e-3 so far |

So higher rates don't help, but spare answers do with 10 and 30 shapes. Twice as many answers is the most tried so far, and 1e-3 is the lowest rate. Before the next trainings: four times as many answers, and 3e-4. I expect less than 10 more points from four times as many answers with 10 shapes, and with 30 shapes the dense layers stay below 40%.
Then three trainings of the best version. The grid had 99 and 98% there.

**Settings, 15,000 steps, one training each:** with up to five shapes and 20 questions on separate images: 1e-3 92.4%, 3e-4 89.3 and 90.3%, 1e-4 69.9%, 3e-3 6.3%. A loss after every layer at 3e-4 89.6%, with six layers 91.4%. With up to 100 shapes at 3e-4 13.2%, with a loss after every layer 15.3%. So the low rate of the paper is too low for
this short training. A loss after every layer at 1e-3 is still running.

**A loss after every layer, up to five shapes, 1e-3 (December 25, 2026):** *detrA_20* 96.0% (separate images 95.3), with five shapes 89%, one training so far. *detr_20* has 94.2% and 84% (three trainings).

**Without self-attention, up to five shapes, three trainings:** *detrN_20* 93.6% (92.7, 94.8, 93.2), only 0.6 points less. My guess (less than 5 points) was correct, the one of the video session (5 to 15 points and mostly double answers) was not.

**Its hypothesis:** with few shapes, every question keeps to its own area, and that is enough. Tested on 4,000 separate images, three trainings each: with self-attention, the shapes of a question are 24.5 px (24.4, 22.3, 26.8) from their common center on average, without it 26.0 px (27.2, 24.3, 26.3). The 25 nearest shapes are found by the same question in
81% (85, 80, 79) and 85% (86, 82, 86). Double answers in 0.4% (0.2, 0.3, 0.7) and 1.0% (0.3, 0.9, 1.8) of the images. So both keep to areas, and the ones without self-attention are not smaller, but they overlap a little less.

**Up to 100 shapes without self-attention, 200 questions, before the start:** the same as the control with 35.0%. The video session expects less than 25% and many double answers. I expect 20 to 32%.

**Settings with up to 100 shapes, 15,000 steps, 1e-3, one training each, 1,000 separate images (December 25, 2026):**

| | 100 questions | 200 questions |
|---|---:|---:|
| Loss only at the end | 29.9, 27.5 and 25.7% | 35.0% |
| Loss after every layer | 29.4% | **52.0%** |
| 200 questions, no self-attention | | 24.8% |

- A loss after every layer brings 17 points, but only with spare questions.
- *Without self-attention:* 10 points less. Both guesses hold (less than 25%, 20 to 32%). With few shapes it cost half a point. Looked at afterwards, on the 1,000 separate images with 49,613 shapes: it misses 4.3 instead of 3.6% of them. Twice as many answers land 6 to 15 px next to a shape that is then missed (379 instead of 181), and a quarter
  more are a second answer for a shape that is already found (814 instead of 654). The additional misses are spread over all distances between the shapes, also for the ones that stand alone (1.7 instead of 1.0%). So the answers are less precise, and there are more double ones. One training each.
- With up to five shapes, the loss after every layer gets 95.5% (96.0, 94.3, 96.2), with five shapes 87%. Without it 94.2 and 84%.

**The long trainings** use 200 questions and a loss after every layer at 1e-3. Running: 30,000, 60,000 and 120,000 steps. Six layers and a ten times lower rate for the body, as in the paper, are tested next to them with 15,000 steps.

**Six layers and the lower rate for the body (December 25, 2026), 15,000 steps, one training each:** six layers 54.6% on the separate images (test images 53.1), a tenth of the rate for the convolutions 51.5% (52.7). Three layers with one rate have 52.0% (49.4). Three trainings of the same settings were up to 4 points apart before, so neither
is a clear improvement, and the long trainings keep three layers and one rate. With up to five shapes, six layers get 96.7% (96.6), three layers 95.5% on average (96.0, 94.3, 96.2).

**The curve, up to 100 shapes, one training for each length:**

| Steps | separate images | test images |
|---:|---:|---:|
| 15,000 | 52.0% | 49.4% |
| 30,000 | 74.3% | 71.7% |
| 60,000 | 86.4% | 86.7% |
| 120,000 | 94.0% | 94.0% |

**Repeats of the settings, 15,000 steps, 200 questions, test images (separate images), so far:** loss only at the end 32.9, 36.1 and 27.1% (35.0, 34.3, 28.7), loss after every layer 49.4 and 45.5% (52.0, 46.4), without self-attention 23.9 and 28.3% (24.8, 28.6). So the loss after every layer still brings about 15 points,
self-attention is worth less than the 10 points of the first pair.

**All repeats are done (December 25, 2026), three trainings each, test images (separate images):**

| 200 questions, 15,000 steps | Average | The three trainings |
|---|---:|---:|
| Loss after every layer | **47.2%** (48.2) | 49.4, 45.5, 46.8 (52.0, 46.4, 46.3) |
| Loss only at the end | 32.0% (32.7) | 32.9, 36.1, 27.1 (35.0, 34.3, 28.7) |
| Loss only at the end, no self-attention | 28.4% (29.1) | 23.9, 28.3, 33.0 (24.8, 28.6, 33.9) |

- A loss after every layer brings 15 points, more than the trainings differ.
- Without self-attention it is 4 points less, but the trainings overlap: the best one without it has 33.0%, the worst one with it 27.1%. Three trainings can't show whether it helps here. The "10 points less" above came from a single pair.

**Dense layers and grid with up to 100 shapes, more rates (December 25, 2026), one training each, test images (separate images):** dense layers with 100 answers 1.4% (1.2) at 3e-3 and 1.2% (1.0) at 1e-2, with 200 answers 1.2% (1.0) at both. The grid 94.9% (95.7) at 3e-3 and 93.8% (92.2) at 1e-2, so its 97% at 1e-3 stays the best. The dense layers fail at every rate.

**Dense layers with up to 10 shapes and four times as many answers, one training:** 55.8% (55.4) at 1e-3, 12.9% (16.5) at 3e-4. Twice as many had 47.8% (50.3). I expected less than 10 more points: 5 to 8, so yes. But four times as many is again the most tried, so the number is doubled until it stops helping, up to 16 answers per shape.

**Dense layers with spare answers, three trainings of the best version so far (December 25, 2026),** test images (separate images). With up to 3 shapes 12 answers: 84.8% (83.0): 85.5, 84.7, 84.1. With up to 10 shapes 40 answers: 54.7% (55.0): 55.8, 52.2, 56.1. With up to 30 shapes 60 answers: 19.3% (17.7): 22.3, 16.4, 19.1; 120 answers are not better there
(19.2%, separate images 17.2 against 20.8), so 60 are final. All at 1e-3, 3e-4 is far worse everywhere. With up to 3 and up to 10 shapes, four times as many is again the most tried, so 24 and 80 answers are next.

**Final (December 26, 2026): spare answers help up to a point.** Everything at 1e-3, 15,000 steps, images with everything correct on the test images (separate images), averages where there are three trainings:

| Answers per shape | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Up to 3 shapes | 77.2% (77.4) | 79.0% (77.4) | **84.8%** (83.0), three | 86.3% (84.5) | |
| Up to 10 | 31.6% (31.9) | 47.8% (50.3) | 54.7% (55.0), three | **53.3%** (55.8), three | 50.7% (51.1) |
| Up to 30 | 12.9% (13.0) | **19.3%** (17.7), three | 19.2% (17.2) | | |
| Up to 100 | about 1% | about 1% | | | |

Chosen on the separate images with seed 1, bold: 12 answers for up to 3 shapes (85.8 against 84.5% with 24), 80 for up to 10 (56.3 against 55.4% with 40, on the test images both are level), 60 for up to 30. The grid has 99, 99, 98 and 95%.

**Correction (December 26, 2026, noticed by the video session): the grid with up to 100 shapes has 95.4%, not 97%.** 97.0% was the first training, the other two have 95.1 and 94.2% (separate images 95.9, 95.1 and 94.5%). Wherever 97% is written for it in 116 and before, this is what it should say. On the separate images,
1e-3 is the best rate for it, too (seed 1: 95.9%, against 95.7% at 3e-3 and 92.2% at 1e-2).

**So far:** 120,000 steps bring 7.6 more points, so there is no plateau yet. Every doubling cuts the images with a mistake in about half: 48, 26, 14, 6%. If that goes on, 240,000 steps reach about 97%, more than the grid after 15,000 steps (95.4%, corrected). My guess of 80 to 95% for the plateau would be too low then, and the video session's 75 to 90% is already refuted.

**240,000 steps, the first of three trainings, and 30,000 steps with three (December 26, 2026),** loss after every layer, 200 questions, images with everything correct:

| Steps | Test images | Separate images | Images with a mistake | Compared with half the steps |
|---:|---:|---:|---:|---:|
| 15,000, three | 47.2% (49.4, 45.5, 46.8) | 48.2% | 52.8% | |
| 30,000, three | 75.1% (71.7, 76.7, 76.9) | 76.5% | 24.9% | 0.47 times |
| 60,000, one | 86.7% | 86.4% | 13.3% | 0.53 |
| 120,000, one | 94.0% | 94.0% | 6.0% | 0.45 |
| 240,000, one so far | **95.5%** | 95.8% | 4.5% | 0.75 |

- The mistakes no longer halve: the last doubling brings 1.5 points. The rule for the plateau (two doublings in a row below 1 point) isn't met yet, but the curve bends.
- It is level with the grid after 15,000 steps (95.4%), which needs a sixteenth of the training. My "about 97%" above was too high for this training.
- *Does it learn the images by heart?* Completely correct on 2,000 training images and on 2,000 new ones, seed 1: 52.1 and 50.7% after 15,000 steps, 78.7 and 74.4, 91.1 and 86.9, 97.9 and 93.7, and 98.9 and 96.0% after 240,000. So the gap is 3 to 4 points from 30,000 steps on, and at the end most of the mistakes that are left on new images
are gone on the training images. The 100,000 images, and not only the number of steps, limit the end of the curve. The question "where does it stop" has the answer "with these 100,000 images".

**240,000 steps, all three trainings (December 26, 2026): 95.6%** (95.5, 96.5, 94.7), separate images 95.8% (95.8, 96.1, 95.4). Images with a mistake: 4.4%, 0.74 times as many as after 120,000 steps (one training).
- So with sixteen times the training, DETR is level with the grid after 15,000 steps (95.4%: 97.0, 95.1, 94.2). The last doubling still brings 1.6 points, so by the rule it isn't the plateau yet.
- *Learned by heart:* 98.9, 99.5 and 98.8% of 2,000 training images are completely correct, 96.0, 97.2 and 96.0% of 2,000 other new ones. So three of the four points that are missing can't come from a longer training with these images. 400,000 images are the next test (123, step 4).
- *My guess at the start, 80 to 95% for the plateau,* is just missed, and "about 97%", the later one, is too high.

**Dense layers with 100 answers at 3e-3, up to 100 shapes, three trainings:** 1.5% (1.4, 1.6, 1.6).

**Result:** open. 240,000 steps with three trainings started early, before the result of 60,000: with 22 points for the first doubling, two doublings in a row below 1 point aren't possible before 240,000 if the second one brings more than a point, too.

## 117. Can a network see the cat in the elephant skin without getting worse on normal photos?

*December 25, 2026, before any training.* Prediction 112 has four ResNet-50 by Geirhos et al. (2019), and none of them gets both. Known before: color distortion, noise, blur and larger crops make networks go by the shape most of the time (Hermann et al., 2020), and random filters (Xu et al., 2021) and
swapped amplitudes (Chen et al., 2021) are published, too. So the single augmentations aren't new. The question is what each of them costs on normal photos, measured in the same way, each with its own learning rate.

**Test:** ResNet-50 from scratch at 160 px, 100 ImageNet categories: 69 that belong to the 16 of the cat test (all of them, but only 10 of the birds and 10 of the dogs), and 31 random others. Arms: normal (random crops and mirroring), whole (larger crops), color, natural (color, noise, blur, larger
crops), random filters, swapped amplitudes, painting styles, and the best two together. Learning rate for each on photos held back from the training. Three trainings each. Measured: correct on 5,000 normal photos, and shape bias on the 1,280 images with a conflict.

**Expected:**
- Normal: shape bias 15 to 30%.
- Color alone: less than 10 points more shape. In 113, the networks went from color to texture.
- Natural: 35 to 55%, and 1 to 4 points worse on normal photos.
- Swapped amplitudes or random filters: 35 to 60%, and between 2 points worse and 1 point better on normal photos.
- Painting styles in half of the images: 35 to 50%, 1 to 3 points worse.

**Counts as "both"** if the shape bias is at least 50% and normal photos are at most 1 point worse than with the normal training, on average of three trainings. I expect that none of the single ones gets there, and give two together 1 in 3. Whatever comes out holds for 100 categories and small images. It isn't
a comparison with the state of the art.

**Changed before any training (December 25, 2026):** first all arms with ResNet-18, 60 epochs, because the machine is only there until tonight. Then ResNet-50 for the normal training and the best arms. The prediction stays the same for both. The painting styles follow when there are paintings that may be used.

**Order for the ResNet-50, fixed before the first result of the ResNet-18 (December 25, 2026):** the machine stays on overnight. First the normal training, then every arm that loses at most 2 points on normal photos, the best one in the cat test first, then the others. 60 epochs, own learning rate, three trainings each.

**Has somebody already done it? (December 25, 2026, from a web search and by reading the papers, so I may have missed something.)** Partly. Hermann et al. (2020, tables 2 and 3) trained ResNet-50 on all of ImageNet for 90 epochs and added one augmentation after the other:

| Added one after the other | Shape bias | Normal photos |
|---|---:|---:|
| Nothing | 19.5% | 76.6% |
| Color distortion | 25.8% | 76.9% |
| Blur | 30.7% | 76.8% |
| Noise | 36.1% | 75.9% |
| Larger crops | 48.7% | 73.5% |
| All of it stronger | 55.2% | 72.0% |
| Three times as long | 62.2% | 71.1% |

So simple augmentations can make a network go by the shape, that isn't new. But it costs 4.6 to 5.5 points on normal photos, and without a loss they stop at 31%. They call it a trade-off. Li et al. (2021) mix shape and texture of two photos with style transfer and gain half a point on normal photos (76.9 instead of 76.4%), but don't
report the shape bias on these images. Golpayegani et al. (2024) compare 39 augmentations on 100 categories, 40 epochs, one learning rate, and give the shape bias only in a figure. I found nobody with at least 50% and at most 1 point less for a ResNet-50 with augmentation. That is the open question here, and what is new is only the comparison:
the same measurement for all, an own learning rate for each, three trainings.

**First results with ResNet-18 (December 25, 2026), 100 categories, 60 epochs, three trainings each:**

| | Learning rate | Normal photos | Shape bias | Cat test, shape correct |
|---|---:|---:|---:|---:|
| Normal | 1 | 78.7% (78.3, 79.0, 78.7) | 35% (34.2, 36.0, 35.3) | 20% (18.4, 20.6, 20.6) |
| Color | 1 | 79.3% (79.1, 79.4, 79.3) | 46% (44.6, 46.1, 47.4) | 26% (25.4, 25.7, 27.3) |
| Swapped amplitudes | 1 | 78.1% (78.2, 78.3, 77.9) | **56%** (57.0, 53.7, 57.2) | 35% (35.5, 34.4, 35.8) |

- *Swapped amplitudes count as "both"* so far: at least 50% shape bias, and 0.5 points less on normal photos. I had expected that no single augmentation gets there. The method is by Chen et al. (2021).
- *Color* is better on normal photos and brings 11 points more shape, a bit more than I expected (less than 10).
- The normal training has 35%, more than I expected (15 to 30%), and more than the finished ResNet-50 (21%). Fewer categories, a smaller network and smaller images, so the numbers can't be compared with the ones of the papers.
- **Not final:** the best learning rate is the highest one tried for all three, so 3 is next. ResNet-50 is missing, and three more arms are running.

**Before the start (December 25, 2026):** color and swapped amplitudes together, one of the two by chance for the changed half of every batch. I expect 52 to 60% shape bias and between 1 point less and half a point more than normal.

**Color and swapped amplitudes together, and larger crops (December 26, 2026), ResNet-18, three trainings each:**

| | Normal photos | Shape bias | Cat test: shape correct | texture correct |
|---|---:|---:|---:|---:|
| Normal | 78.7% (78.3, 79.0, 78.7) | 35% (34.2, 36.0, 35.3) | 20% | 37% |
| Larger crops | 78.3% (78.6, 78.4, 77.9) | 40% (40.3, 39.0, 39.6) | 22% | 34% |
| **Color and amplitudes** | **79.0%** (78.6, 78.7, 79.6) | **54%** (54.1, 54.0, 53.8) | 34% (34.3, 34.5, 33.8) | 29% |

- *Both together count as "both"*, and without losing anything on normal photos. That is inside what I expected (52 to 60%, between 1 point less and half a point more). Its best rate is 1, with 0.3 and 3 below it on the held back photos (80.9, 81.3, 79.1%), so it isn't at the edge.
- *What the numbers mean:* 54% is the share of the shape among the answers that follow one of the two. Of all 1,200 images with a conflict, it names the shape in 34% instead of 20%. So it still misses most of them.
- Swapped amplitudes alone have 56% and 78.1%. The color brings the 0.9 points on normal photos back.

**For the ResNet-50, before its first result:** this arm comes right after the normal training. The rates are 0.3 and 1, then 0.1 or 3, because 1 was the best for every arm of the ResNet-18. I expect 45 to 55% shape bias for color and amplitudes together, 25 to 35% for normal, and at most 1 point less on normal photos.

**All arms with ResNet-18 (December 26, 2026), three trainings each, own learning rate:**

| | Learning rate | Normal photos | Shape bias | Cat test: shape correct | texture correct |
|---|---:|---:|---:|---:|---:|
| Normal | 1 | 78.7% | 35% | 20% | 37% |
| Larger crops | 1 | 78.3% | 40% | 22% | 34% |
| Color | 1 | 79.3% | 46% | 26% | 31% |
| Random filters | 0.3 | 78.0% (77.9, 77.9, 78.2) | 53% (53.5, 53.4, 52.4) | 29% (29.8, 28.4, 27.9) | 25% |
| Color and amplitudes | 1 | **79.0%** | 54% | 34% | 29% |
| Swapped amplitudes | 1 | 78.1% | 56% | 35% | 28% |
| Color, noise, blur and larger crops | 1 | 77.1% (76.9, 76.9, 77.7) | **68%** (66.5, 68.4, 68.2) | **38%** (36.4, 38.7, 38.4) | 18% |

- *Three arms count as "both"* with ResNet-18: random filters (0.7 points less on normal photos), swapped amplitudes (0.5 less), and color with amplitudes (0.3 more). I expected none of the single ones, so that guess is refuted for this network.
- *Color, noise, blur and larger crops* has the most shape by far, and more than I expected (35 to 55%), but loses 1.5 points. That is the trade-off of Hermann et al., only smaller here. In the cat test, it is only 3 points ahead of the two together: a large part of its higher shape bias comes from fewer answers that follow the texture (18 instead of 29%),
not from more cats.
- Even the best one names the shape in 38% of the images only. "Gets the cat right" is true for four in ten.
- Still open for these: the learning rate 3 for the arms with 1 as the best one. Only color and amplitudes had it so far (79.1% on the held back photos, less than with 1).
- The ResNet-50 started, in the order normal, color and amplitudes, color with noise, blur and crops, swapped amplitudes, random filters, color, larger crops.

**The learning rate 3 (December 26, 2026), seed 1, on the held back photos:** worse than 1 for normal (81.5 against 81.8%), color (80.5 against 81.9%) and swapped amplitudes (78.8 against 80.8%). So 1 stays, and these three rows are final. Missing: larger crops, and color with noise, blur and larger crops. Both are queued.

**Color, noise, blur and larger crops with the learning rate 3 (December 26, 2026), three trainings:** 76.7% of the normal photos (76.4, 76.7, 77.0), 65% shape bias (63, 66, 65), 36% shape and 20% texture correct in the cat test. On the held back photos, 3 was ahead by 0.2 points with seed 1 (79.8 against 79.6%),
but behind on average of three (79.5 against 79.7%). So both are level, and the row in the table stays with 1. For larger crops, 3 is worse (80.8 against 81.1%). With that, all arms with ResNet-18 are final.

**ResNet-50, the first three arms (December 27, 2026), three trainings each.** The best learning rate on the held back photos is 1 for all three, with 0.3 and 3 below it:

| | Normal photos | Shape bias | Cat test: shape correct | texture correct |
|---|---:|---:|---:|---:|
| Normal | 81.8% (81.7, 82.2, 81.4) | 36% (34.8, 37.3, 34.8) | 20% (19.6, 21.0, 20.2) | 37% |
| Color and amplitudes | **82.1%** (82.3, 82.0, 82.0) | 49% (48.6, 48.8, 50.3) | 31% (30.6, 30.8, 32.3) | 32% |
| Color, noise, blur and larger crops | 80.1% (80.2, 79.9, 80.0) | **66%** (66.1, 65.4, 68.0) | **38%** (38.2, 36.9, 38.0) | 19% |

- *Color and amplitudes* loses nothing on normal photos again, but with 49.2% it misses the 50% that I had set, by 0.8 points. So it **doesn't count as "both" with ResNet-50**, and only one of its three trainings is above the line. With ResNet-18 it had 54%. It is inside what I expected (45 to 55%, at most 1 point less).
- *Color, noise, blur and larger crops* has the shape, but loses 1.7 points on normal photos (1.5 with ResNet-18). The same trade-off.
- *Normal* is just above what I expected (25 to 35%), and the same as with ResNet-18 (35%). The larger network is 3 points better on normal photos and doesn't go by the shape more.
- What stays true for both networks: color and amplitudes brings 11 to 14 points more of the cats by shape and costs nothing on normal photos. What doesn't: that it passes the line.
- Next: swapped amplitudes alone and random filters. Both passed with ResNet-18, but with 0.5 and 0.7 points less on normal photos.

**ResNet-50, swapped amplitudes and color (December 27, 2026, 10:41 AM), three trainings each.** The best learning rate is 1 for both, with 0.3 and 3 below it on the held back photos (82.8, 84.1, 80.4% and 84.0, 84.8, 82.9%, seed 1):

| | Normal photos | Shape bias | Cat test: shape correct | texture correct |
|---|---:|---:|---:|---:|
| Normal (from above) | 81.8% | 36% | 20% | 37% |
| Swapped amplitudes | 81.4% (81.2, 81.8, 81.3) | **50.4%** (49.1, 50.3, 51.9) | **32%** (32.5, 31.2, 32.9) | 32% |
| Color | **82.1%** (82.0, 82.1, 82.3) | 46% (45.4, 46.2, 46.4) | 26% (25.7, 26.9, 26.5) | 31% |

- *Swapped amplitudes counts as "both" with ResNet-50, too,* by the rule from the start: at least 50% shape bias, 0.3 points less on normal photos. But it is very close, 50.4%, and one of the three trainings is below the line. Color and amplitudes together missed it with 49.2%. So the two are level, and the line runs right between them.
- *Color* alone does not reach the line with either network (46% in both), and costs nothing on normal photos.
- *Random filters:* the rates 0.3 and 1 are level on the held back photos (83.24 and 83.20% with seed 1), so both get three trainings. With seed 1 they have 54 and 57% shape bias, and 80.9 and 80.7% on normal photos, 0.8 and 1.1 points less.
- Larger crops are left out with ResNet-50. They could only have been a control.

**ResNet-50 with random filters (December 27, 2026, 2 PM),** both rates with three trainings. On the held back photos, 1 is ahead of 0.3 on average (83.4 against 82.5%), so it counts:

| Learning rate | Normal photos | Shape bias | Cat test: shape correct | texture correct |
|---:|---:|---:|---:|---:|
| **1** | **80.9%** (80.7, 81.1, 80.8) | **55.7%** (57.4, 53.5, 56.2) | 31% (31.6, 30.2, 30.1) | 24% |
| 0.3 | 80.5% (80.9, 79.5, 80.9) | 55.8% (53.9, 58.8, 54.6) | 30% (29.1, 31.3, 30.3) | 24% |

- *Random filters count as "both" with ResNet-50, too:* 0.9 points less on normal photos, and 1 is allowed. That is close again. With 0.3, the rate that one training had chosen, it would have missed (1.3 less).

**All arms with ResNet-50, each with its best rate (always 1), three trainings:**

| | Normal photos | Shape bias | Cat test: shape correct | texture correct | "Both" |
|---|---:|---:|---:|---:|---|
| Normal | 81.8% | 36% | 20% | 37% | |
| Color | 82.1% | 46% | 26% | 31% | no |
| Color and amplitudes | 82.1% | 49% | 31% | 32% | just missed (49.2%) |
| Swapped amplitudes | 81.4% | 50% | 32% | 32% | just made it (50.4%) |
| Random filters | 80.9% | 56% | 31% | 24% | yes |
| Color, noise, blur and larger crops | 80.1% | 66% | 38% | 19% | no, 1.7 points less |

- The same two single arms pass with both networks, random filters and swapped amplitudes. I had expected none of the single ones.
- In the cat test, the three around the line are level: 31 to 32% of the cats by shape instead of 20%. Random filters only make the network follow the texture less often (24 instead of 32%), not the shape more often. So the shape bias alone looks better than what the network can really do.
- More than two out of three cats with another skin are still not called a cat by any of them, except for the last one with 38%, and that one pays with normal photos.

**Result:** finished, except for the painting styles, which still need paintings that may be used.

## 118. ImageNet or COCO: do the photos decide what a network goes by?

*December 25, 2026, before any training.* Everybody says that networks trained on ImageNet go by the texture. Is that ImageNet, or any photos? COCO has all 16 categories of the cat test, too.

**Test:** the same ResNet-50 as in 117, from scratch, with exactly the 16 categories of the cat test, and the same number of photos for every category in both datasets. ImageNet: the photos as they are, with the finer categories put together. COCO: a square cut out around every object, 1.3 times as wide as
its longer side, only objects of at least 100 px. A second version of COCO with 2.5 times the width shows whether the surroundings matter. Normal training without any trick, own learning rate for each, three trainings each. Measured: shape bias on the cat test, and how many are correct on new photos of BOTH
datasets.

**Expected:**
- Shape bias: ImageNet 15 to 30%, COCO 5 to 15 points higher. Objects in COCO are smaller, partly covered, and seen from more directions, so the fine texture is often blurred by the enlargement, and the outline is what's left.
- With more surroundings, COCO goes back toward ImageNet, because the background is another easy hint.
- On new photos, each network is best on its own dataset. ImageNet to COCO loses more (10 to 25 points) than COCO to ImageNet (5 to 15 points).

**Refuted if** the shape bias of the two is less than 5 points apart, or ImageNet is ahead. Then it's not special to ImageNet.

**One weakness, known before:** the enlargement of small objects blurs them. So if COCO is ahead, ImageNet photos with the same blur need a test, too, before anybody says that it's the choice of photos.

**Details, fixed before any training:** 1,000 photos for every category and dataset, 150 epochs, 50 other photos per category for choosing the rate, 50 for the test. No COCO photo is in both.

**Result (December 25, 2026): refuted, it's not special to ImageNet.** ResNet-50 from scratch, 16,000 photos, three trainings each, 1,200 cat test images. Guessing would be 6% for each:

| Photos | Correct by shape | By texture | Shape bias | New photos, own dataset | ImageNet photos | COCO photos |
|---|---:|---:|---:|---:|---:|---:|
| ImageNet | 19.3% | 23.9% | 44.8% (40.5, 49.7, 44.1) | 81.6% | 81.6% | 55.1% |
| COCO, cut out closely | 21.9% | 23.6% | 48.3% (50.9, 47.8, 46.1) | 72.7% | 67.0% | 72.7% |
| COCO with more surroundings | 13.2% | 32.9% | **28.7%** (28.1, 26.1, 32.0) | 64.3% | 64.8% | 69.6% |

- ImageNet and COCO are 3.5 points apart, less than two trainings with the same photos. So the test with blurred ImageNet photos isn't needed.
- *ImageNet 15 to 30%:* no, 45%. The finished ResNet-50 with 1,000 categories and 1.3 million photos has 21% (112). So the number of photos or categories does matter, that wasn't tested here.
- *With more surroundings, COCO goes back toward ImageNet:* it goes much further, 20 points lower, with the same objects from the same photos.
- *Each is best on its own dataset:* yes. *ImageNet to COCO loses more:* 26.5 points against 5.7, but COCO photos are harder for every network. On the same photos, the stranger is 17.6 points behind on COCO and 14.6 on ImageNet, so it's about the same.
- The best rate for COCO with more surroundings was the highest one tried (1.0 with 64.4%, 0.3 with 64.2%). 3.0 follows.
- These networks are weak in the cat test: more than half of the images are correct neither by shape nor by texture.

**Why do the surroundings matter so much? Written before these trainings:** either the background gives hints (sky, grass and water are surfaces), or the objects are just smaller and sharper there. *Test:* the same two COCO sets, the same objects in the same photos, but everything outside of the object is gray, with the outlines from COCO.
Own learning rate, three trainings each. *Expected:* the background is the reason, so without it the wide version gets at least 40%. The close one changes by less than 8 points. *Refuted if* the wide version stays below 35%. *A weakness:* some random crops of the wide version only show gray.

## 119. Why is a weight of 10 not the same as showing the images 10 times as often?

*December 25, 2026, before any of these trainings.* The question comes from the video session. With 1,000 diverse and 99,000 similar images (108), the weight of 10 for the diverse ones gets 52%, showing them 10 times as often 84%. On average, both give the same gradient: the diverse images are 9.2% of the loss. The weighted loss is divided by the average weight of
the whole set, always the same number, not by the weights in the batch.

**Its two ideas:** A, 37% of the batches contain no diverse image at all, and those steps only teach the shortcut. B, with the weight, the network sees 15,000 diverse images in the whole training, with the repetition 138,000.

**Known already (without a weight):** exactly one diverse image in every batch gets 44%, the same as one on average.

**Test,** weight 10, 1e-2, one training each: exactly one diverse image in every batch; batches of 1,000 for 15,000 steps, so ten times as many views; the same without a weight, as a control; batches of 1,000 for only 1,500 steps, so the same number of views as before, but with ten in every batch; and batches of 100 for 150,000 steps, ten times the
views with one noisy image at a time.

**The video session expects** less than 60% for one in every batch and more than 75% for batches of 1,000. **I expect** less than 60%, 80 to 95%, 45 to 65% for the control, 45 to 60% for the short one, and 60 to 80% for the long one.

**What it would mean:** if the short one gets to 80%, it is the noise of a single image, if the long one does, it is the number of views. If the control without a weight gets there, too, the weight has nothing to do with it.

**First result (December 25, 2026), 1e-2, one training each,** shapes with random colors correct:

| | Correct | Expected |
|---|---:|---:|
| Weight 10, batches of 100, 15,000 steps | 53.3% | |
| Exactly one diverse image in every batch | 58.9% | less than 60% |
| Batches of 1,000, 15,000 steps | **83.9%** | 80 to 95% |
| The same without a weight | **78.3%** | 45 to 65% |
| Batches of 1,000, only 1,500 steps | 40.5% | 45 to 60% |
| Batches of 100, 150,000 steps | 89.2% | 60 to 80% |

So it isn't the noise of a single image (the short one is no better), it is the number of views: with ten times as many, both ways get far. And the control without a weight, which I had expected at 45 to 65%, gets nearly as far. So most of it comes from seeing the diverse images more often, and the weight adds little.

**Written on December 26, 2026, before the next trainings, asked by the video session:** three trainings for one in every batch and for batches of 1,000 with a weight of 10, and own learning rates for batches of 1,000, with and without the weight (1e-2 was chosen with batches of 100). The rate is chosen with seed 2 on 3,000 separate images.
I expect 55 to 62% for one in every batch, 80 to 88% with the weight and 76 to 86% without it, and less than 8 points between the two. **Refuted if** the weight brings 10 points or more. Then it does more than make one look count more.

**The repeats (December 27, 2026, 9 AM), three trainings each,** shapes with random colors correct:

| | Rate | Correct | Expected |
|---|---:|---:|---:|
| Exactly one diverse image in every batch, weight 10 | 1e-2 | 54.0% (58.9, 51.0, 52.2) | 55 to 62% |
| Batches of 1,000, weight 10 | 1e-2 | **87.0%** (83.9, 87.8, 89.4) | 80 to 88% |
| Batches of 1,000, no weight | 3e-2 | 68.0% (72.3, 76.6, 55.1) | 76 to 86% |
| | 1e-2 | 78.0% (78.3, 77.6, one is missing) | |

- One diverse image in every batch brings nothing (52% with one on average, 108). So the batches without any diverse image aren't the reason.
- *Without a weight, not final:* with seed 2, 3e-2 was ahead of 1e-2 by 0.6 points on the separate images, and it turned out much worse with the other two. So 1e-2 gets its third training. So far the weight brings about 9 points, between the 8 I expected and the 10 that would refute it.

**The last training (December 27, 2026, 11:31 AM):** batches of 1,000 without a weight at 1e-2 get 70.0%, so on average **75.3%** (78.3, 77.6, 70.0), against 87.0% with a weight of 10 (83.9, 87.8, 89.4). The three trainings of each don't overlap.
- The weight brings 12 points, and I had set 10 as the limit. **So "less than 8 points" is refuted:** in large batches that are seen ten times as often, a weight does more than just make one look count more.
- What stays: most of the way comes from seeing the images more often. Batches of 100 with a weight of 10 get 51.7%, batches of 1,000 without any weight 75.3%, and with it 87.0%.
- The first two trainings without a weight (78.3 and 77.6%) had looked like 9 points, below the limit. The third one changed that.

**Result:** finished.

## 120. The learning rate in the videos about boxes

**Written:** December 25, 2026, before these trainings started, asked by the video session. Experiments 31, 32 and 44 used 1e-3 for every version. Known so far: the three heads from scratch with 1,500 epochs were trained once at 3e-4 and 3e-3, but not scored on the boxes, and with 44, the first four ways at 3e-4 are not better than at 1e-3.
Seen while testing the script: the dense layers with 1,500 epochs get 0.967 at 3e-3 and 0.959 at 1e-3 on 100 separate images per size.

**Test.**
1. *One box (31, 32):* every version gets 3e-4, 1e-3, 3e-3 and 1e-2 with seed 1. The best average overlap (IoU) on 4,000 separate images decides. If it is the highest or lowest rate, the next one is tried, too. Then three trainings, scored on the test images of 31. Versions: from scratch and already trained on the center, each with 30, 100 and 300 epochs,
for all three heads. The frozen one and the one that was never trained with one new layer. 1,500 epochs with a weight of 1 for the box, and 0.1 for width and height and for the four sides.
2. *Four ways to write a box (44):* all six at 3e-4 and 3e-3, further if the best one is at the edge, three trainings at the best rate. The same with blurry images. And "it is only faster" gets its own test: trainings of 1,000 steps with a rate that shrinks over these 1,000 steps, each with its own best rate. Before, it was the state of the long
training after 1,000 steps.

**Prediction.** One box: from scratch, the short trainings gain more than the ones that already know the center, so the lead after 30 epochs shrinks from 0.24 to 0.10 to 0.18, but stays. The frozen network keeps a lead of at least 0.10 over the one that was never trained. Four sides against width and height stay within 0.01 of each other.
Four ways: within 0.005 of each other after 15,000 steps. After 1,000 steps of their own, best and worst are 0.02 to 0.06 apart, less than the 0.089 before.

**Refuted if** a version that lost at 1e-3 wins clearly (more than 0.01) with its own rate.

**Result for the ways to write a box (December 25, 2026), seed 1, chosen on 500 separate images (average of the last three scores in training).** Average overlap (IoU) on 3,000 test images:

| | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---:|---:|---:|---:|
| *15,000 steps:* center and size | 0.974 | 0.973 | 0.974 | |
| One template | 0.974 | **0.975** | 0.972 | |
| Three templates | 0.971 | **0.974** | 0.973 | |
| Four sides | 0.974 | **0.976** | 0.974 | |
| Bins | 0.975 | **0.978** | 0.975 | |
| Bins with DFL | 0.974 | **0.976** | 0.974 | |
| *1,000 steps of their own:* center and size | 0.900 | **0.904** | 0.878 | 0.853 |
| One template | 0.913 | **0.929** | 0.919 | 0.921 |
| Three templates | 0.909 | **0.922** | 0.915 | 0.916 |
| Four sides | 0.910 | **0.929** | 0.923 | 0.917 |
| Bins | 0.917 | **0.936** | 0.931 | 0.920 |
| Bins with DFL | 0.925 | **0.938** | 0.932 | 0.923 |

- 1e-3 is the best rate on the separate images, too, with one exception: center and size with 15,000 steps gets 0.975 at 3e-3 and 0.974 at 1e-3, and both have the same score on the test images. So the three trainings of 44 at 1e-3 stay as they are.
- *Within 0.005 of each other after 15,000 steps:* yes, 0.974 to 0.977 with three trainings each.
- *0.02 to 0.06 apart after 1,000 steps of their own:* yes, 0.036 with three trainings each at 1e-3: center and size **0.901** (0.904, 0.896, 0.904), three templates 0.925 (0.922, 0.928, 0.924), one template 0.928 (0.929, 0.927, 0.927), four sides 0.929 (0.929, 0.927, 0.929),
bins 0.937 (0.936, 0.936, 0.937), bins with DFL **0.938** (0.938, 0.937, 0.938). Overlap above 0.9: 69% for center and size, 86% for bins with DFL. So the better ways do learn faster, but the 0.089 of 44 came mostly from looking at a long training after 1,000 steps, while its rate was still high.
- Nothing is refuted: no version that lost at 1e-3 wins with its own rate.

**Result for one box (31, 32; December 26, 2026).** Every version with its own rate, chosen on 4,000 separate images, average overlap on the test images, three trainings each:

| | From scratch | Already trained on the center | Lead |
|---|---:|---:|---:|
| *Dense layers:* 30 epochs | 0.675 | **0.890** | 0.215 |
| 100 epochs | 0.782 | **0.932** | 0.150 |
| 300 epochs | 0.902 | **0.952** | 0.050 |
| *Soft-argmax, width and height:* 30 epochs | 0.603 | **0.774** | 0.171 |
| 100 epochs | 0.784 | **0.882** | 0.098 |
| 300 epochs | 0.860 | **0.928** | 0.068 |
| *Soft-argmax, four sides:* 30 epochs | 0.636 | **0.721** | 0.085 |
| 100 epochs | 0.751 | **0.865** | 0.114 |
| 300 epochs | 0.861 | **0.936** | 0.075 |

| | Best rate | Overlap |
|---|---:|---:|
| Frozen after the center, only one new layer, 30 / 100 / 300 epochs | 1e-2 | 0.702 / 0.763 / 0.784 |
| Frozen and never trained, 300 epochs | 1e-1 | 0.616 (0.623, 0.603, 0.622) |
| From scratch, 1,500 epochs: dense layers | 1e-2 | 0.968 (0.968, 0.969, 0.967) |
| Soft-argmax, width and height | 3e-3 | 0.940 (0.950, 0.937, 0.935) |
| Soft-argmax, four sides | 3e-3 | **0.969** (0.967, 0.970, 0.970) |
| Box counting a tenth: width and height | 3e-3 | 0.956 (0.956, 0.958, 0.955) |
| Box counting a tenth: four sides | 3e-3 | 0.955 (0.957, 0.953, 0.956) |

- *The lead after 30 epochs shrinks from 0.24 to 0.10 to 0.18, but stays:* it stays everywhere, but for the dense layers it is still 0.215.
- *The frozen network keeps at least 0.10:* yes, 0.784 (0.803, 0.778, 0.770) against 0.616, both with the box around the true center, as in 34. *Correction (December 26, 2026, noticed by the video session):* first I had 0.136 here. That was the box around the predicted center, which a network that was never trained can't find, so it said nothing about
the size, and the rate was chosen with it. Around the true center, 1e-3 gives the numbers of 34 again (0.591 and 0.764). For the untrained network, 1e-1 is 0.0006 better than 3e-2 on the separate images, so it got its missing trainings, too: 0.616 again (0.623, 0.603, 0.622). 3e-1 is worse (0.6161 against 0.6202 on the separate images).
- *Four sides and width and height within 0.01:* only when the box counts a tenth (0.955 and 0.956). When it counts fully, the four sides are 0.03 ahead (0.969 against 0.940). At 1e-3 it was 0.955 against 0.937.
- *Refuted if a version that lost at 1e-3 wins clearly with its own rate:* not refuted. The four sides with a tenth lost by 0.009 at 1e-3, now both are level.

**Blurry images (a blur of 4 px), 15,000 steps (December 26, 2026).** Chosen on 500 separate images with seed 1, 1e-3 is the best rate for all five ways (center and size is level at 3e-4). Test images at 3e-4 / 1e-3 / 3e-3, seed 1: center and size 0.970 / 0.971 / 0.960, one template 0.971 / 0.973 / 0.971, four sides 0.971 / 0.974 / 0.971,
bins 0.972 / 0.975 / 0.972, bins with DFL 0.970 / 0.974 / 0.971. So the trainings of 44 stay the final ones: one template 0.973 (0.973, 0.973, 0.972), four sides 0.973 (0.974, 0.973, 0.973), bins 0.974 (0.975, 0.975, 0.974), bins with DFL 0.973 (0.974, 0.974, 0.973). Center and size 0.970 (0.971, 0.971, 0.969). So with blur all five are within 0.005, too.

## 121. The tricks from famous papers, each with its own learning rate

**Written:** December 25, 2026, before these trainings started. Four of the comparisons for the video about tricks were only made at one rate for both sides.

**Test.** One training per rate, the best one on separate images gets three:
- *Convolutions instead of patches* in the small transformer (30, 35): 1e-4 to 3e-3, new images and 10,000 images. The long training with patches at 1e-4 and 1e-3, too.
- *A shrinking learning rate* against a steady one (report 5): the heatmap network with 1,500 epochs, 1e-4 to 1e-2.
- *Residual connections* (part of 64): 12, 20 and 36 layers with and without them, 3e-4 to 1e-2.
- *Label smoothing* (58): 0, 5 and 10%, both networks and all three sets, 3e-4 to 1e-2.

**Prediction.**
- Convolutions still win by a lot: with patches, no rate names more than 70% of the shapes after 1,500 epochs, with convolutions at least 99%.
- A steady rate gets better with a lower rate, but stays behind: the best steady one is at least 1.3 times as far off as the best shrinking one. At 1e-3 it was 1.6 times.
- Residual connections let the 36 layers use a higher rate than without them. With 12 layers, they bring nothing.
- Label smoothing changes less than 2 points with correct labels at the best rate.

**Refuted if** one of these comparisons turns around with its own rates.

**Result:** open.

## 122. Is the gap between the dense layers and DETR with five shapes final?

**Written:** December 25, 2026, before these trainings started, asked by the video session. The video about transformers opens with the test images with five shapes: 65% completely correct for the dense layers (64 answers, 3e-3: 61.4, 69.2, 63.6) and 84% for DETR (20 questions, 1e-3: 81.2, 84.6, 86.5). Not tested yet: a higher rate
for 64 answers, more answers, more questions, and longer trainings.

**Test,** everything else as in 109 and 111, one training each at first: 64 answers at 1e-2, 128 answers at 3e-3, 40 questions at 1e-3, and both networks of the video with four times the training (60,000 steps). If one of them is more than 3 points better on the separate images, it gets three trainings.

**Prediction,** images with five shapes: 64 answers at 1e-2 less than 55% (with 20 answers, 1e-2 cost 20 points). 128 answers 60 to 70%, 40 questions 80 to 90%, so neither changes the story. With four times the training, the dense layers get 70 to 80% and DETR 92 to 97%, so the gap stays between 12 and 25 points.

**Refuted if** the gap with four times the training is less than 10 points.

**First results (December 25, 2026), one training each,** images with five shapes (all images; separate images):

| | Five shapes | All | Separate |
|---|---:|---:|---:|
| 64 answers, 3e-3 (the video, three trainings) | 65% | 86.9% | 86.2% |
| 64 answers, 1e-2 | 60% | 85.2% | 84.5% |
| 128 answers, 3e-3 | 62% | 86.2% | 85.3% |
| 20 questions, 1e-3 (the video, three trainings) | 84% | 94.2% | |
| 40 questions, 1e-3 | 78% | 91.7% | 91.3% |

None of them is better, so the settings of the video stay. My guess of less than 55% for 1e-2 was too low, the other two were correct at the lower end.

**Four times the training (60,000 steps), one training each (December 25, 2026):**

| | Five shapes | All | Separate |
|---|---:|---:|---:|
| DETR, 20 questions | 92% instead of 84% | 97.6% instead of 94.2% | 97.3% |
| Dense layers, 64 answers | **53%** instead of 65% | 82.7% instead of 86.9% | 81.6% instead of 86.2% |

- DETR as expected (92 to 97%). The dense layers not at all: I expected 70 to 80%, and they get worse. So the gap doesn't stay, it doubles, from 19 to 39 points.
- *Do the dense layers learn the 100,000 training images by heart?* Completely correct on 3,000 training images and on 3,000 new ones: with 15,000 steps 93.1% (91.7, 94.0, 93.6) and 86.2% (85.2, 87.7, 85.6), with 60,000 steps 91.1% and 81.5%. The center: 0.99 and 1.35 px, then 0.89 and 1.54 px. So the gap grows, and the center gets better only
on images it has seen. But the training images aren't completely correct more often, so this explains only a part. DETR: 94.3 and 92.5% (one of three), then 98.5 and 97.3%.
- More than 3 points in both cases, so both get their second and third training.

**Second and third training (December 26, 2026): the first long training of the dense layers was an unlucky one, and two sentences above are wrong.** 60,000 steps, three trainings each, the first one in front:

| | Five shapes | All | Separate |
|---|---:|---:|---:|
| DETR, 15,000 steps | 84% (81.2, 84.6, 86.5) | 94.2% | |
| DETR, 60,000 steps | **92.2%** (92.5, 92.3, 91.7) | 97.4% (97.6, 97.3, 97.4) | 97.3% (97.3, 97.3, 97.2) |
| Dense layers, 15,000 steps | 65% (61.4, 69.2, 63.6) | 86.9% | 86.2% |
| Dense layers, 60,000 steps | **64.8%** (53.1, 71.5, 69.8) | 87.5% (82.7, 90.1, 89.6) | 86.7% (81.6, 90.1, 88.5) |

- They don't get worse with four times the training, they stay where they were. The first one got off to a slow start (25% correct after 8,000 steps, the others 73 and 75%) and never caught up. The gap doesn't double, it grows from 19 to 27 points. I expected 12 to 25, and 70 to 80% for the dense layers, so both guesses missed.
- *Learning by heart explains it after all.* Completely correct on 3,000 training images and on 3,000 new ones: the second and third training have 99.3 and 99.0% on the training images, but only 90.1 and 88.5% on new ones (five shapes: 97 and 97% against 71 and 67%). The center is 0.31 px off on the training images and 1.04 px on new ones.
"This explains only a part" came from the unlucky first one (91.1 and 81.5%). DETR: 98.4 and 98.3% against 97.3 and 97.2%, so it hardly learns by heart.

**The test of that, written before the start:** the dense layers with 60,000 steps on 400,000 images instead of 100,000, so every image is seen 15 times instead of 60, three trainings. DETR once, as a control. If learning by heart holds the dense layers back, they get clearly better: I expect 78 to 88% with five shapes, and less than 5 points between training images
and new ones. DETR 92 to 95%. Refuted if the dense layers stay below 72% on average.

**400,000 images (December 26, 2026): it was the images.** Dense layers, 60,000 steps, three trainings each, test images (separate images):

| | Five shapes | All | Center |
|---|---:|---:|---:|
| 100,000 images | 64.8% (53.1, 71.5, 69.8) | 87.5% (82.7, 90.1, 89.6) | 1.21 px |
| **400,000 images** | **80.7%** (84.4, 74.7, 83.1) | **93.5%** (94.4, 91.0, 95.1) | 0.80 px |
| Separate images | 80.0% (83.3, 73.6, 83.1) | 93.5% (94.3, 91.3, 94.9) | |

16 points more with five shapes, inside what I expected (78 to 88%), and no overlap. So the dense layers need more images to use a longer training. DETR gets 92% from 100,000 images. DETR with 400,000 is running.

**The same with the length of the video, 15,000 steps,** three trainings each for both, written while they were loading, before any result: every image is seen about four times instead of 15. I expect 66 to 74% with five shapes for the dense layers (65% with 100,000 images) and 83 to 87% for DETR (84%), so the opening of the video stays true.

**All of it (December 26, 2026),** test images, everything correct (images with five shapes), three trainings each except where it says one. "Seen" is the score on 3,000 of its own training images, next to 3,000 new ones:

| | 100,000 images | 400,000 images | Seen and new, 400,000 images |
|---|---:|---:|---:|
| Dense layers, 15,000 steps | 86.9% (65%) | 88.5% (69%) | 89.3 and 88.0% |
| Dense layers, 60,000 steps | 87.5% (65%) | **93.5% (81%)** | 96.3 and 93.5% |
| DETR, 15,000 steps | 94.2% (84%) | 94.4% (85%) | 94.4 and 94.4% |
| DETR, 60,000 steps | **97.4% (92%)** | 96.9% (91%), one | 96.4 and 96.5%, one |

**Result: the two are held back by different things.** DETR gets nothing from more images here, only from a longer training. The dense layers get almost nothing from either alone (0 to 4 points with five shapes), but 16 points from both together.
- With 15,000 steps and 400,000 images, the dense layers hardly know their own training images better than new ones (89 and 88%), so there the training is too short. With 60,000 steps and 100,000 images, they know them by heart (99 and 89%), so there the images are too few.
- *My guesses:* dense layers 78 to 88%: yes, 81. DETR 92 to 95% with 400,000 images: no, 91 (one training). With 15,000 steps 66 to 74 and 83 to 87%: yes, 69 and 85.
- *Refuted if the gap with four times the training is below 10 points:* with 100,000 images it is 27, with 400,000 it is 11. So not refuted, but close. The broad sweep (128) goes on from here.

## 123. When does self-attention help DETR?

**Written:** December 25, 2026, before these trainings started, asked by the video session. Without self-attention, DETR's questions cannot see each other. Known, three trainings each: with one to five shapes 93.6% of the images completely correct instead of 94.2%, with up to 100 shapes 28.4 instead of 32.0%, and there the trainings overlap (116).
The idea of the video session: self-attention can only prevent two questions from taking the same shape, or none from taking it. After 15,000 steps, most mistakes are something else, so the difference drowns.

**Test.** Everything with 1e-3. Always counted: images completely correct, missed shapes, and second answers for a shape that is already found.
- *A. Longer training, up to 100 shapes:* 200 questions, a loss after every layer, without self-attention, 15,000 and 60,000 steps. With self-attention it is 47.2% (three trainings) and 86.7% (one). One training each first.
- *B. All shapes in one group:* one to five shapes of 16 to 32 px that lie in one square of 96 px, which is somewhere else in every image. The control: the same shapes anywhere in the image. 20 questions, three trainings each with and without self-attention. In 109, the questions kept to their own areas, and that was enough. With a group, several shapes often lie in the area of one question.
- *C. In between:* up to 10 shapes with 20 questions and up to 30 with 60, a loss after every layer, one training each first.

**Prediction.**

| Points lost without self-attention | The video session | Mine |
|---|---:|---:|
| A, 15,000 steps | less than 5 | 0 to 10 |
| A, 60,000 steps | 5 to 15 | 3 to 12 |
| B, in a group | 10 or more | 5 to 25 |
| B, control anywhere in the image | | less than 2 |
| C, up to 10 shapes | less than 3 | less than 3 |
| C, up to 30 shapes | | 0 to 6 |

In B, I expect more second answers and more missed shapes without self-attention, not a worse center. But the questions could also learn something else than areas, for example "the leftmost shape", because each of them can look at the whole image. Then B shows less than 5 points.

**Refuted if** B costs less than 5 points in a group, or if the control loses as much as the group.

**Added on December 25, 2026, before the first result:** the session that reviews the videos looked at the finished networks with one to five shapes, 2,400 new images, three trainings each, with / without self-attention. Mistakes (missed shapes plus second answers): 0.7 / 0.6% for a shape alone in the area of one question,
2.8 / 5.2% for a shape between two areas, 15.0 / 12.1% for two shapes in the area of one question. So with several shapes in one area it doesn't help so far, and B may show less than I guessed. My guess above stays as it is.

- *D. The loss after every layer, one to five shapes, without self-attention:* three trainings. With self-attention it is 95.5% (96.0, 94.3, 96.2). I expect 0 to 2 points less without it.

**B, all shapes in one group, 15,000 steps, three trainings each (December 25, 2026): completely correct images can't answer the question here.** They are 12, 75 and 14% with self-attention and 14, 47 and 29% without. The reason is the shape category: with these small shapes, the networks name only 37, 93 and 38% (with) and 39, 75 and 58% (without) of the
shapes they find, instead of 99% in 109. In the training curves, the category suddenly starts to work in some trainings and not yet in others. So the training is too short for it, and which one makes it is chance. Without the category:

| Test images | With self-attention | Without |
|---|---:|---:|
| Missed shapes | 3.5% (3.3, 4.4, 2.9) | 3.9% (3.6, 4.5, 3.5) |
| Second answers | 0.03% (0.07, 0.01, 0.02) | 0.12% (0.10, 0.06, 0.20) |
| Images with the correct number of answers | **98.9%** (98.9, 98.2, 99.6) | **96.4%** (96.5, 96.1, 96.5) |

The number of answers is the first sign of what self-attention does: without it, three times as many images have one answer too many or too few, and the trainings don't overlap. In the images of 109 it is 97.6% (97.0, 98.2, 97.7) and 96.4% (95.9, 97.2, 96.1), a smaller difference that overlaps. But I chose this number after looking at the results, so it is
only a hypothesis so far.

**The test for it, written before the start:** the same again with 60,000 steps, for the group and for shapes anywhere in the image, three trainings each. The number of answers is what counts now. I expect 99 to 99.8% with self-attention and 97 to 99% without it in a group, without an overlap, and a smaller difference for shapes anywhere. Refuted if the trainings
overlap in a group.

**D, the loss after every layer, one to five shapes, three trainings each (December 25, 2026).** They ended after the hypothesis about the number of answers above was written and pushed.

| Test images (separate images) | With self-attention | Without |
|---|---:|---:|
| Everything correct | 95.5% (96.0, 94.3, 96.2) | 93.3% (93.7, 94.2, 91.9) |
| Separate images | 94.8% (95.3, 93.4, 95.6) | 93.0% (92.5, 94.4, 92.2) |
| **Correct number of answers** | **98.7%** (98.9, 98.3, 98.8) | **95.9%** (96.5, 96.9, 94.3) |
| Separate images | 98.2% (98.5, 97.8, 98.4) | 95.6% (95.3, 97.1, 94.5) |
| Missed shapes | 1.3% (1.2, 1.4, 1.2) | 2.1% (1.9, 1.5, 2.7) |
| Second answers | 0.07% (0.00, 0.20, 0.00) | 0.20% (0.20, 0.23, 0.17) |

- I expected 0 to 2 points less, it is 2.2 on the test images and 1.8 on the separate ones.
- The number of answers doesn't overlap, on both sets of images: without self-attention, about three times as many test images have one answer too many or too few (4.1 instead of 1.3%). That is what the hypothesis said, on other networks than the ones it came from. More of it are missed shapes than second answers.

**A, up to 100 shapes, 15,000 steps (December 26, 2026), one training:** 46.4% without self-attention (separate images 47.7), with it 47.2% (49.4, 45.5, 46.8; separate 48.2). No difference, less than 5 points as both of us expected.

**The control of B, the same small shapes anywhere in the image, 15,000 steps:** correct number of answers 99.1, 99.3 and 90.5% with self-attention, 98.2, 98.3 and 95.8% without. In the third training of both, the category never got going (34 and 35% named correctly), and the rest is worse there, too, so this doesn't answer anything yet. In the four trainings that worked,
everything is correct in 96.7 and 97.2% with and 96.8 and 96.5% without it.

**The hypothesis about the number of answers, 60,000 steps, three trainings each (December 26, 2026): it holds, but the difference is small.**

| Test images | Group, with self-attention | Group, without | Anywhere, with | Anywhere, without |
|---|---:|---:|---:|---:|
| **Correct number of answers** | **99.8%** (99.8, 99.8, 99.8) | **98.8%** (99.0, 99.5, 98.0) | 98.8% (99.1, 99.3, 98.1) | 98.6% (99.1, 98.7, 97.9) |
| Separate images | 99.8% (99.7, 99.8, 99.8) | 99.0% (99.4, 99.4, 98.1) | 98.8% (99.1, 99.2, 98.2) | 98.5% (99.2, 98.4, 97.8) |
| Everything correct | 97.3% (96.7, 97.7, 97.4) | 95.8% (95.1, 96.6, 95.9) | 97.4% (97.9, 98.3, 96.0) | 97.1% (98.2, 97.6, 95.6) |
| Missed shapes | 0.48% | 0.71% | 0.61% | 0.65% |
| Second answers | 0.02% (0.01, 0.03, 0.03) | 0.14% (0.14, 0.14, 0.14) | 0.07% (0.03, 0.08, 0.11) | 0.11% (0.01, 0.25, 0.08) |

- As expected: 99 to 99.8% with and 97 to 99% without it in a group (on average, one training has 99.5%), no overlap, and no clear difference for shapes anywhere. The category works in all twelve trainings now (at least 99.2% named correctly).
- The guess for B above is refuted: 1.5 points less in a group, not 5 to 25, and not the 10 or more of the video session.

**C, 15,000 steps, one training each (December 26, 2026): much more than any of us expected.**

| Test images (separate images) | With self-attention | Without | Missed shapes | Second answers |
|---|---:|---:|---:|---:|
| Up to 10 shapes, 20 questions | 89.8% (88.7) | 71.6% (73.3) | 1.6 and 6.0% | 0.5 and 1.5% |
| Up to 30 shapes, 60 questions | 73.2% (72.6) | 52.4% (52.8) | 2.6 and 4.0% | 0.1 and 2.1% |

We expected less than 3 and 0 to 6 points, it is 18 and 21. In the training curves, the distance is there from the first third of the training to the end. But these are single trainings, both with the rate that was chosen for the version with self-attention.

**The next tests, written before their start:**
- *Repeats:* both, with two more trainings each. I expect at least 10 points on average and no overlap.
- *Own learning rate:* both versions at 3e-4 and 3e-3, seed 1, chosen on separate images. I expect 1e-3 for both.
- *Four times the training* (60,000 steps) with up to 10 shapes. If self-attention only makes the training faster, the distance is below 3 points then. I expect 3 to 10.
- *More spare questions:* up to 10 shapes with 100 questions. With up to five shapes, there are four questions for every shape, here only two. If a question without self-attention gets into trouble because its area often has several shapes, more and smaller areas help it: I expect less than 6 points.

**Which shapes are missed (December 26, 2026), a look at these first four trainings, on new images.** Almost all missed shapes have another shape close by: with up to 10 shapes and the next one 28 to 40 px away, 11% are missed without self-attention and 2.5% with it, and 1% or less in both when the next one is more than 60 px away.
To see why, every shape was also shown alone, in the same image without the others. The question that answers then is the shape's own question. Alone, almost nothing is missed (up to 10 shapes: 0.0% with and 0.8% without self-attention, up to 30: 0.2 and 0.7%).

| Missed shapes, all shapes together in the image | Up to 10, with | Up to 10, without | Up to 30, with | Up to 30, without |
|---|---:|---:|---:|---:|
| Has a question for itself | 0.4% | 1.3% | 0.6% | 1.7% |
| Shares its question with one other shape | 5.2% | **22.4%** | 12.2% | 16.5% |
| The same, the next shape is 20 to 40 px away | 5.7% | 22.5% | 12.1% | 16.3% |
| Not shared, the next shape is 20 to 40 px away | 0.9% | 2.8% | 0.8% | 2.2% |

So it isn't the distance: at the same distance, the shapes with their own question are found. A question gives one answer, so when two shapes belong to the same question, another one has to take over. With self-attention, the questions can agree on that, without it that fails far more often. My first guess was wrong, by the way: missed shapes with two half-sure
questions next to them are the exception (20%), most have none or one.
What is left at a missed shape without self-attention (903 shapes, up to 10): in 54% of the cases a question that points almost at the center (1.7 px off, median) but isn't sure enough (between 0.1 and the cutoff of 0.6), in 31% none over 0.1 within 16 px, and in 15% one that is sure enough but more than 6 px off.

This is a hypothesis from one training each. **The test, written before the second and third trainings are done:** the same on their networks. I expect with up to 10 shapes at least twice as many missed shapes among the shared ones without self-attention as with it, in both, and less than 4% missed among those with a question for themselves. Refuted if the shared ones
are missed equally often (within a factor of 1.3) in one of them.

**C, up to 10 shapes with 20 questions, now three trainings each (December 26, 2026): self-attention helps clearly, without an overlap.**

| Test images | With self-attention | Without |
|---|---:|---:|
| **Everything correct** | **88.0%** (89.8, 83.8, 90.5) | **69.9%** (71.6, 70.0, 68.0) |
| Separate images | 88.3% (88.7, 84.5, 91.6) | 70.7% (73.3, 70.1, 68.7) |
| Missed shapes | 2.3% (1.6, 3.5, 1.7) | 6.4% (6.0, 5.5, 7.6) |
| Second answers | 0.4% (0.5, 0.2, 0.4) | 1.9% (1.5, 2.9, 1.4) |

18 points, as I expected after the first training (at least 10, no overlap). Before it, all of us had expected less than 3. The learning rate is still the one chosen with self-attention.

**The shared question, second and third training:** the direction holds, the size I expected holds only in one of the two. Missed shapes that share their question with one other shape: 11.4% with and 15.8% without self-attention in the second (1.4 times as many), 5.0 and 23.0% in the third (4.6 times). I expected at least twice as many in both.
Not refuted (the limit was 1.3), but the second one comes close. All three together: 7.2% (5.2, 11.4, 5.0) with and 20.4% (22.4, 15.8, 23.0) without. Shapes with a question for themselves: 0.6 and 1.5%, all below 4% as expected. In all six networks, 71 to 82% of the missed shapes share their question, but only 21 to 27% of all shapes do.
What is left at a missed shape without self-attention: 54, 55 and 66% have a question that points there but isn't sure enough, 31, 33 and 24% have none.

**C, up to 30 shapes with 60 questions, three trainings each (December 26, 2026): the same clear picture.**

| Test images | With self-attention | Without |
|---|---:|---:|
| **Everything correct** | **74.5%** (73.2, 74.5, 75.7) | **53.0%** (52.4, 52.4, 54.1) |
| Separate images | 73.6% (72.6, 72.2, 76.0) | 51.6% (52.8, 50.3, 51.8) |
| Missed shapes | 2.5% (2.6, 2.5, 2.4) | 4.4% (4.0, 4.7, 4.5) |
| Second answers | 0.1% (0.1, 0.2, 0.1) | 1.9% (2.1, 1.6, 1.9) |

21 points and no overlap, as expected after the first training (at least 10).

**The learning rate, up to 10 shapes, seed 1 (December 26, 2026):** 1e-3 is the best one for both, as expected. Separate images (test images):

| | 3e-4 | 1e-3 | 3e-3 |
|---|---:|---:|---:|
| With self-attention | 81.7% (79.7) | **88.7%** (89.8) | 69.8% (70.7) |
| Without | 62.1% (65.9) | **73.3%** (71.6) | 61.8% (57.5) |

So the comparison is fair in this, and self-attention is ahead at every rate, by 8 to 20 points on the separate images.

**Why is there no difference with up to 100 shapes?** Written on December 26, 2026, before looking, asked for by the project's owner and planned with the session that reviews the videos. After 15,000 steps, it is 47.2% with (three trainings) and 46.4% without self-attention (one). With up to 10 and up to 30 shapes, it brings about 20 points.
1. *The shared question,* on the two finished networks (seed 1). I expect that 20 to 35% of the shapes share their question, about as many as with up to 10. If self-attention doesn't help yet, the shared ones are missed about equally often in both (within a factor of 1.5), and at least half of all missed shapes have a question for themselves.
2. *Three against three:* without self-attention two more trainings with 15,000 steps and two more with 60,000, with it two more with 60,000. I expect no difference after 15,000 (less than 5 points) and 5 to 15 points after 60,000, because the other mistakes are gone by then.
3. *240,000 steps without it,* one training, to compare with 95.5%. I expect 80 to 90%.
4. *More images:* 400,000 with 240,000 steps, with and without it, one training each. With it I expect 97 to 98.5%, without it 2 to 6 points more than with 100,000.

Self-attention doesn't matter with up to 100 shapes if the difference after 60,000 steps stays below 3 points with three trainings each.

**Step 1, the shared question with up to 100 shapes (December 26, 2026),** 200 new images with about 10,000 shapes, 15,000 steps, one training each. Two of my three guesses were wrong:

| | With self-attention | Without |
|---|---:|---:|
| Shapes that share their question | 13% | 14% |
| Missed: shares its question with one other shape | 7.2% | 8.1% |
| Missed: has a question for itself | 0.8% | 1.0% |
| Missed shapes that share their question | 59% | 58% |

- Only 13 to 14% share, not 20 to 35%. With up to 10 shapes it is 21 to 27%. And less than half of the missed ones have a question for themselves (41 and 42%), not at least half.
- The shared ones are missed about equally often (1.1 times), as expected. So most mistakes do come from shared questions here, too, but the self-attention doesn't make them fewer yet. Without it, the network handles them far better than with up to 10 shapes (8.1 against 20.4% missed).
- *A possible reason, not tested:* one image with up to 100 shapes shows ten times as many shapes as one with up to 10. So after the same 15,000 steps, the network without self-attention had ten times as much practice, and may have learned another rule for who takes what. The long training with up to 10 shapes, which is running, tests that: the distance should then become much smaller after 60,000 steps.


**A, up to 100 shapes, 60,000 steps (December 26, 2026), one training each: now there is a difference.** Test images (separate images):

| | With self-attention | Without |
|---|---:|---:|
| 15,000 steps | 47.2% (48.2), three trainings: 49.4, 45.5, 46.8 | 45.3% (45.7), three trainings: 46.4, 44.6, 44.8 |
| 60,000 steps | **86.7%** (86.4), one | **72.8%** (70.8), one |

14 points, inside both guesses (the video session: 5 to 15, mine at first 3 to 12 and this morning 5 to 15). So the training was too short to see it (after 15,000 steps, it is 2 points with three trainings each, and they overlap). It also speaks against my idea that self-attention only makes the learning faster: here the distance grows with the training. Two more trainings each follow.

**Up to five shapes, for comparison (December 26, 2026),** loss after every layer, three trainings each, 2,000 new images. The video session's limit, set before: with more than about 15% that share their question, its sentence "with up to five, two shapes rarely share one" is wrong. It is 6.5% (6.0, 7.1, 6.4) with and 9.8% (7.6, 13.5, 8.2) without self-attention.
The shared ones are missed equally often there: 11.2% (10.5, 13.2, 9.8) and 11.3% (12.5, 7.0, 14.5).

**Four times the training with up to 10 shapes, 20 questions (December 26, 2026), one training each: the distance stays.** Test images (separate images):

| | With self-attention | Without |
|---|---:|---:|
| 15,000 steps, three trainings | 88.0% (88.3) | 69.9% (70.7) |
| 60,000 steps, one training | 86.0% (86.1) | 67.0% (69.4) |

19 points, not the 3 to 10 I expected. So self-attention doesn't only make the learning faster, and my idea about the practice (step 1 above) is refuted by this training, too: four times the practice changes nothing. Neither version gains anything from the longer training, and it isn't learned by heart:
with self-attention 86.2% of 2,000 training images and 86.3% of 2,000 new ones are completely correct, without it 72.7 and 69.7%. Two more trainings each are running.

**More spare questions, up to 10 shapes with 100 questions, 15,000 steps, one training each:** 82.7% (separate images 82.5) with self-attention and 85.1% (83.4) without. Less than 6 points, as expected, and even no distance at all. With 20 questions it is 18 points. Missed shapes 3.3 and 2.8%, second answers 0.6 and 0.8%.

**The learning rate with up to 30 shapes, 60 questions, seed 1:** 1e-3 is not the best one, against my guess. Separate images (test images):

| | 3e-4 | 1e-3 | 3e-3 |
|---|---:|---:|---:|
| With self-attention | 56.3% (58.9) | 72.6% (73.2) | **87.0%** (88.0) |
| Without | 40.3% (43.5) | 52.8% (52.4) | **62.4%** (64.1) |

So 74.5 and 53.0% above are not the best these networks can do, although the comparison was fair (the same rate is the best tried one for both). 3e-3 is the highest rate tried, so 1e-2 has to follow. And with up to 100 shapes and 200 questions, no rate above 1e-3 was ever tried.

**The next tests, written on December 26, 2026, before their start:**
- *Up to 30 shapes:* 1e-2 for both, seed 1, and two more trainings each with 3e-3. I expect 1e-2 to be worse for both, and 15 to 30 points between them at 3e-3 without an overlap.
- *Up to 10 shapes with 100 questions:* two more trainings each. I expect less than 6 points on average.
- *Up to 100 shapes, 200 questions, 3e-3,* 15,000 steps, one training each. I expect 3e-3 to be better there, too, by 5 to 20 points for both. If it is, the long trainings with 1e-3 don't show where DETR ends up, and the best length is repeated with 3e-3.
- *The shared question,* on the networks with 100 questions: if spare questions replace self-attention, fewer than 10% of the shapes share their question there (with 20 questions 21 to 27%). Refuted if it is more than 20%.

**The shared question with 100 questions, up to 10 shapes (December 26, 2026),** one training each, 2,000 new images:

| | With self-attention | Without |
|---|---:|---:|
| Shapes that share their question, 100 questions | **47%** | **7%** |
| The same with 20 questions, three trainings | 21 to 27% | 21 to 27% |
| Missed, 100 questions: shares it with one other shape | 5.3% | 23.1% |
| Missed, 100 questions: has a question for itself | 1.1% | 1.1% |

- Without self-attention, fewer than 10% share their question, as expected, so the spare questions give each one a smaller area of its own. A shape that still shares one is missed as often as before (23.1%, with 20 questions 20.4%).
- With self-attention it is the opposite of what I expected: far more shapes share one, 47%. The network can hand shapes over to other questions, so it doesn't need to keep them apart.
- So there may be two ways to give every shape its own answer: many questions that each keep to a small area, or questions that see each other. That comes from one training each, the repeats follow.

**How large are the areas? (December 26, 2026),** measured by the video session on the same four networks (seed 1, 1e-3, up to 10 shapes, 2,000 other new images). It wrote down before that the areas should only shrink clearly without self-attention, and that's what happens:

| | Questions that find shapes | Radius of an area |
|---|---:|---:|
| Without self-attention, 20 questions | 20 | 25.1 px |
| Without, 100 questions | 47 | **15.7 px** |
| With self-attention, 20 questions | 20 | 31.5 px |
| With, 100 questions | 26 | **35.0 px** |

A question counts when it finds at least 30 shapes, and the radius is the average distance to the middle of the area (root mean square). Without self-attention, 100 questions divide the image into small areas that hardly overlap. With it, most of the spare questions are never used, and the areas overlap a lot. It is measured again on the final networks.

**Own learning rates for the tests above, added on December 26, 2026, before their start,** because the video session and the session that reviews the videos both noticed the gap: 1e-3 was chosen with 20 questions, and with 100 questions nobody knows the best rate. So with 100 questions (up to 10 shapes) and with 60 (up to 30), each version now
gets its own rate, chosen with seed 1 on separate images. The rates go up or down until the best one isn't the last one tried, then seeds 2 and 3 follow with it. This replaces the repeats at 1e-3. I expect 1e-3 to stay the best with 100 questions for both, and less than 6 points between the two versions with the best rates.
With up to 100 shapes and 3e-3, two more trainings with self-attention start right away, and one with a loss only at the end. The three trainings with 240,000 steps at 1e-3 (without self-attention, and both with 400,000 images) are paused until it's known which rate is better.

**The learning rate with up to 100 shapes, 200 questions, 15,000 steps, seed 1 (December 26, 2026).** Separate images (test images):

| | 1e-3 | 3e-3 |
|---|---:|---:|
| With self-attention | 52.0% (49.4) | **55.0%** (53.2) |
| Without | 47.7% (46.4) | **59.5%** (56.2) |
| With it, a loss only at the end | **35.0%** (32.9) | 31.2% (30.7) |

3e-3 is better for the first two, but only by 3 points with self-attention, less than the 5 to 20 I expected, and by 12 without it. With a loss only at the end, 1e-3 stays the best. After this short training, the version without self-attention isn't behind at all. Seeds 2 and 3 with self-attention at 3e-3 are running, and 1e-2 follows for both.

**Two more rates (December 26, 2026):** with up to 30 shapes, 1e-2 fails (separate images 2.6% with and 8.9% without self-attention), so 3e-3 is the best one for both. With 100 questions and up to 10 shapes, 3e-3 fails for both (nothing is found at all), so 3e-4 comes next.

**What changes because of this:** the two long trainings without self-attention at 1e-3 (240,000 steps, with 100,000 and with 400,000 images) are stopped, because 1e-3 isn't a fair rate for that version. The one with self-attention and 400,000 images goes on, it can be compared with the three trainings with 240,000 steps at 1e-3. New: 60,000 steps at 3e-3, both versions, seed 1.
I expect 88 to 93% with self-attention (86.7% at 1e-3) and 78 to 88% without it (72.8% at 1e-3).

**With self-attention at 3e-3, up to 100 shapes, 15,000 steps, now three trainings (December 26, 2026): 58.9%** (53.2, 54.2, 69.3), separate images 59.9% (55.0, 52.4, 72.3). At 1e-3 it was 47.2% (49.4, 45.5, 46.8). So 3e-3 is clearly better without an overlap, by 12 points, but the third training is far ahead of the other two. With a loss only at the end, it stays at 32.0%
(32.9, 36.1, 27.1) with its best rate, 1e-3. The loss after every layer therefore brings 27 points and not 15. 1e-2 is running, and two more trainings without self-attention at 3e-3 follow.

**Up to 30 shapes, 60 questions, 15,000 steps, each version with its best rate (3e-3 for both), now three trainings each (December 26, 2026):**

| Everything correct | Test images | Separate images |
|---|---:|---:|
| With self-attention | **84.0%** (88.0, 88.3, 75.8) | 82.3% (87.0, 85.3, 74.5) |
| Without | **58.6%** (64.1, 57.3, 54.4) | 57.5% (62.4, 58.2, 52.0) |

25 points without an overlap, and 1e-2 is worse for both, as expected. At 1e-3 it was 74.5 and 53.0%, so the better rate helped both, and the distance even grew from 21 to 25 points.

**100 questions, up to 10 shapes, more rates (December 26, 2026), seed 1,** separate images (test images):

| | 3e-4 | 1e-3 | 3e-3 |
|---|---:|---:|---:|
| With self-attention | **87.7%** (87.4) | 82.5% (82.7) | nothing found |
| Without | 70.3% (70.0) | **83.4%** (85.1) | nothing found |

With self-attention, 3e-4 is the best rate so far, so 1e-4 follows there. I had expected 1e-3 to stay the best for both. The 47% of shared questions and the areas with a radius of 35.0 px above came from the network with 1e-3, so they aren't the ones that count.
The video session measured the areas again (the same 2,000 new images as before, only the processor):

| | Learning rate | Questions that find shapes | Radius of an area |
|---|---:|---:|---:|
| With self-attention, 20 questions, three trainings | 1e-3 | 20, 19, 20 | 31.5, 32.4, 30.9 px |
| Without, 20 questions, three trainings | 1e-3 | 20 | 25.1, 26.3, 24.5 px |
| With, 100 questions, one training | 1e-3 | 26 | 35.0 px |
| With, 100 questions, one training | 3e-4 | 51 | **17.5 px** |
| Without, 100 questions, one training | 1e-3 | 47 | 15.7 px |

So with its best rate, the version with self-attention divides the image into small areas, too. "Two ways to give every shape its own answer" above is refuted, at least with one training each.

**Four times the training (60,000 steps), up to 10 shapes, 20 questions, 1e-3, now three trainings each (December 26, 2026):**

| Everything correct | 15,000 steps | 60,000 steps | 60,000, separate images |
|---|---:|---:|---:|
| With self-attention | 88.0% | **89.8%** (86.0, 89.0, 94.5) | 90.2% (86.1, 88.6, 96.0) |
| Without | 69.9% | **73.8%** (67.0, 74.4, 80.1) | 74.2% (69.4, 72.6, 80.6) |

The distance is 16 points instead of 18, without an overlap. I had expected 3 to 10, so self-attention doesn't only make the training faster here. Both gain little from the longer training, and the three trainings of each version differ by 9 to 13 points. The rate 1e-3 was chosen for 15,000 steps, not for 60,000.

**The shared question with up to 30 shapes and the best rate (3e-3), 60 questions, 15,000 steps, three trainings each (December 26, 2026),** 2,000 new images with about 30,000 shapes. It wasn't predicted, only repeated, because the first test here used networks with 1e-3:

| | With self-attention | Without |
|---|---:|---:|
| Shapes that share their question | 17% (17, 16, 17) | 16% (16, 15, 18) |
| Missed: shares it with one other shape | **6.7%** (3.3, 4.7, 12.0) | **12.8%** (11.8, 10.9, 15.6) |
| Missed: has a question for itself | **0.3%** (0.1, 0.2, 0.6) | **1.4%** (1.4, 1.1, 1.7) |
| Missed shapes that share their question | 82% (84, 83, 80) | 63% (60, 64, 66) |

So the same as with up to 10 shapes: without self-attention, a shape that shares its question is missed about twice as often (1.9 times, with up to 10 shapes 2.8 times). The third training with self-attention is the weak one (75.8% completely correct), and it misses as many shared ones as the networks without.
But shapes with a question for themselves are missed more often without it, too. Without self-attention, 2.0% more of all shapes are missed, and only half of that (1.0%) are shapes that share their question. So with up to 30 shapes, the shared question explains half of the distance. What the other half is, I don't know yet.

**1e-2 with up to 100 shapes, 200 questions, 15,000 steps (December 26, 2026):** nothing is found, with and without self-attention. So 3e-3 is the best rate for both, and 58.9% (53.2, 54.2, 69.3) with self-attention is final. Without it, two more trainings at 3e-3 are still missing.

**Step 2, up to 100 shapes, 200 questions, 60,000 steps, 1e-3, now three trainings each (December 26, 2026):**

| Everything correct | Test images | Separate images |
|---|---:|---:|
| With self-attention | **86.6%** (86.7, 86.6, 86.6) | 85.4% (86.4, 83.8, 86.1) |
| Without | **70.2%** (72.8, 70.4, 67.4) | 70.1% (70.8, 71.7, 67.9) |

So self-attention matters with up to 100 shapes, too, by 16 points without an overlap, a bit more than the 5 to 15 I expected. After 15,000 steps, nothing of that is visible yet (47.2 and 45.3% at 1e-3). The other mistakes have to be gone first.
The reason I had guessed in step 1, ten times as much practice for the network without self-attention, is refuted: with up to 10 shapes, four times the training only shrinks the distance from 18 to 16 points.
Both versions have 1e-3 here, but 3e-3 is the better rate after 15,000 steps. 60,000 steps with 3e-3 are running, one training each.

**The shared question on the networks with four times the training, up to 100 shapes (December 26, 2026),** 200 new images with about 10,000 shapes, three trainings each: 11% of the shapes share their question with self-attention and 13% without. Missed when shared with one other shape: 1.5 and 2.1%, with a question for itself: 0.2 and 0.3%.
All of that is small, and half of the distance in missed shapes comes from shared questions, as with up to 30 shapes.

**What makes an image wrong? (December 26, 2026)** Counted on the test images, three trainings each, share of all images. An image can have both:

| | A shape is missed | A second answer for a shape |
|---|---:|---:|
| Up to 10 shapes, 20 questions, 15,000 steps, with | 10% (8, 14, 8) | 2% (4, 1, 2) |
| Up to 10 shapes, 20 questions, 15,000 steps, without | 25% (24, 22, 28) | 9% (7, 14, 7) |
| Up to 30 shapes, 60 questions, 15,000 steps, 3e-3, with | 14% (7, 10, 24) | 2% (4, 2, 1) |
| Up to 30 shapes, 60 questions, 15,000 steps, 3e-3, without | 33% (31, 30, 39) | 18% (11, 25, 17) |
| Up to 100 shapes, 200 questions, 60,000 steps, with | 10% (11, 9, 12) | 4% (3, 6, 3) |
| Up to 100 shapes, 200 questions, 60,000 steps, without | 22% (21, 23, 22) | 13% (10, 11, 17) |

- *Without self-attention, many more images have a second answer for the same shape.* That is the usual explanation of what self-attention does in DETR, and it is there: 3 to 8 times as many images.
- *But missed shapes cost more.* If all second answers are ignored in both versions, the distance only shrinks from 18 to 15 points with up to 10 shapes, from 26 to 19 with up to 30, and from 16 to 12 with up to 100.
- The cutoff of each network is chosen for the most correct images, so it trades missed shapes against second answers. That is why single trainings differ so much in both.

**100 questions, up to 10 shapes, without self-attention, final (December 26, 2026):** with its best rate, 1e-3, three trainings get 78.3% (85.1, 70.0, 79.7), separate images 77.9% (83.4, 72.0, 78.2). So the first training was the best of the three, and "82.7 against 85.1%" above came from it. With 20 questions it was 69.9%, so 100 questions bring 8 points, but the trainings differ by 15.
The version with self-attention is still open (87.4% with 3e-4, one training, 1e-4 is running).

**What do 100 questions change without self-attention? (December 26, 2026)** Up to 10 shapes, 1e-3, three trainings each, measured by the video session. It had expected more second answers with 100 questions:

| Without self-attention | 20 questions | 100 questions |
|---|---:|---:|
| Images with a missed shape | 25.1% (24.2, 22.5, 28.5) | **14.8%** (12.3, 18.3, 13.9) |
| Images with a second answer for a shape | 9.3% (7.2, 13.5, 7.1) | 9.3% (3.8, 16.1, 8.0) |
| Radius of an area | 25.1, 26.3, 24.5 px | 15.7, 17.0, 14.8 px |
| Shapes that share their question | 21 to 27% | 6.9, 10.4, 6.2% |

So more questions make the areas smaller and fewer shapes are missed, but the second answers stay. With self-attention and 100 questions (3e-4, one training so far), 9.7% of the images have a missed shape and 3.3% a second answer.

*Are second answers hidden among the "made up" ones?* An answer counts as a second one only within 6 px of the center. If answers up to 16 px away from a shape that is already found count, too (measured by the video session, 3,000 test images), then with 20 questions 3.0% of the images have a second answer with self-attention (4.4, 2.1, 2.5) and 10.3% without it (8.7, 14.7, 7.6), without an overlap.
With 100 questions, it's 4.4% with (one training) and 9.9% without (4.1, 17.1, 8.4). So the pattern stays, and with 100 questions it still needs the repeats.

**100 questions, up to 10 shapes, final (December 26, 2026),** 15,000 steps, each version with its best rate, three trainings each:

| Everything correct | 20 questions | 100 questions | 100, separate images |
|---|---:|---:|---:|
| With self-attention | 88.0% | **88.4%** (87.4, 90.0, 87.7), 3e-4 | 88.2% (87.7, 89.4, 87.5) |
| Without | 69.9% | **78.3%** (85.1, 70.0, 79.7), 1e-3 | 77.9% (83.4, 72.0, 78.2) |

1e-4 is worse with self-attention (70.0% on the separate images), so 3e-4 is the best rate. The distance is 10 points without an overlap, and I had expected less than 6. So five times as many questions replace half of what self-attention brings, but not all of it. With self-attention, 20 questions are enough, 80 more bring nothing.
Both versions with the same rate and one training each had said the opposite (82.7 and 85.1%).

**Up to 100 shapes, 60,000 steps, the higher learning rate 3e-3 (December 26, 2026), one training each:**

| Everything correct | 1e-3, three trainings each | 3e-3, one training each | 3e-3, separate images |
|---|---:|---:|---:|
| With self-attention | 86.6% | **91.1%** | 93.0% |
| Without | 70.2% | **79.5%** | 79.8% |

3e-3 is the better rate for both, and I had expected 88 to 93% and 78 to 88%. The distance shrinks from 16 to 12 points, but stays. Two more trainings each are running. After 15,000 steps with 3e-3, three trainings without self-attention get 55.2% (56.2, 54.7, 54.8), against 58.9% (53.2, 54.2, 69.3) with it: no clear difference that early.

**Added on December 26, 2026, before the start, asked by the session that reviews the videos:** up to 10 shapes, 20 questions, 60,000 steps with 3e-4, one training of each version. So far, the long trainings there only have 1e-3 (89.8 and 73.8%, three each), and with up to 100 shapes the other rate moved the version without self-attention by 9 points. After 15,000 steps, 3e-3 was clearly worse for both, and 3e-4 was 6 points behind without self-attention.
If 3e-4 is better for one of them on the separate images, that version gets seeds 2 and 3. I expect 87 to 93% with self-attention and 70 to 79% without, so that the distance stays above 10 points.

**Up to 100 shapes, 200 questions, 60,000 steps, final (December 26, 2026, 10:38 PM),** each version with its best rate, 3e-3, three trainings each:

| Everything correct | Test images | Separate images |
|---|---:|---:|
| With self-attention | **92.3%** (91.1, 91.4, 94.4) | 92.5% (93.0, 92.2, 92.2) |
| Without | **79.9%** (79.5, 80.5, 79.6) | 78.4% (79.8, 77.6, 77.7) |

So self-attention is worth 12 points with up to 100 shapes, without an overlap. With 1e-3 it had looked like 16. With the short training it is 4 points (58.9 and 55.2%), and there the trainings overlap. So here, longer training makes the difference larger, not smaller: the short training leaves so many other mistakes that the ones from missing self-attention don't show.

**Up to 10 shapes, 60,000 steps with 3e-4 (December 26, 2026, 11:01 PM), seed 1:** 92.8% with self-attention (separate images 94.0), 72.3% without (72.8). With 1e-3, seed 1 had 86.0 (86.1) and 67.0% (69.4), and all three trainings on average 89.8 (90.2) and 73.8% (74.2, *corrected on December 27, it said 75.3 here*). So with the same seed, 3e-4 is ahead for both, but against the average of three only with self-attention.
In 129, one lucky training had just chosen the wrong rate for us. So both versions get seeds 2 and 3 with 3e-4, not only the better one, and the average of three on the separate images decides. *Written before the start:* I expect 90 to 94% with self-attention and 71 to 77% without.

**Up to 10 shapes, 60,000 steps, final (December 27, 2026, 4:50 AM),** three trainings each:

| Everything correct | 3e-4, test images | 3e-4, separate images | 1e-3, test images | 1e-3, separate images |
|---|---:|---:|---:|---:|
| With self-attention | **94.0%** (92.8, 96.2, 93.0) | 94.4% | 89.8% (86.0, 89.0, 94.5) | 90.2% |
| Without | **75.8%** (72.3, 77.7, 77.4) | 76.5% | 73.8% (67.0, 74.4, 80.1) | 74.2% |

3e-4 is ahead for both on the separate images, so it counts. Both averages are inside what I expected (90 to 94% and 71 to 77%). Self-attention is worth 18 points after four times the training, exactly as after 15,000 steps (88.0 and 69.9%), without an overlap. With 1e-3 it had looked like 16.
So longer training doesn't replace self-attention here: both versions gain 6 points. Without it, 1.6% of the answers are second ones for the same shape (0.4% with it), and 4.4% of the shapes are missed (0.9%).

**How exact are the centers? (December 27, 2026, after the owner of the project asked for a finer score than "completely correct").** 3,000 new images (up to 10 shapes) and 1,000 (up to 30), three trainings each. A center counts within 1 to 6 px, 6 is the usual limit. The last column only takes the shapes that both networks of a pair found:

| Self-attention | 1 px | 2 px | 3 px | 4 px | 6 px | Center off, median | the same shapes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Up to 10, 15,000 steps, with | 61.2% | 79.1% | 83.8% | 86.0% | 87.9% | 0.39 px | 0.38 px |
| Up to 10, 15,000 steps, without | 60.7% | 67.9% | 69.4% | 70.0% | 70.7% | 0.29 px | 0.29 px |
| Up to 10, 60,000 steps, with | 79.8% | 89.5% | 91.7% | 93.0% | 94.2% | 0.22 px | 0.21 px |
| Up to 10, 60,000 steps, without | 65.8% | 73.0% | 74.6% | 75.2% | 75.9% | 0.23 px | 0.23 px |
| Up to 30, 15,000 steps, with | 49.0% | 70.4% | 76.8% | 80.0% | 82.6% | 0.30 px | 0.29 px |
| Up to 30, 15,000 steps, without | 46.5% | 54.8% | 56.7% | 57.8% | 58.6% | 0.24 px | 0.24 px |

- Self-attention doesn't make the centers more exact. After the normal training they are even further off with it, also for the same shapes. So if a center has to be within 1 px, there is no difference left with up to 10 shapes after the normal training (61 and 61%). After four times the training it is 80 against 66%.
- So what it brings is that fewer shapes are missed or found twice, as described above, and not a better position. The video session measured the same with its own script on 500 other images.

**Four times the images, up to 100 shapes, with self-attention, 240,000 steps at 1e-3 (December 27, 2026, 9:38 AM), one training:**

| | 100,000 images, three trainings | 400,000 images, one training |
|---|---:|---:|
| Test images | 95.6% (95.5, 96.5, 94.7) | 94.9% |
| Separate images | 95.8% (95.8, 96.1, 95.4) | 95.4% |
| Its own training images | 99.1% (98.9, 99.5, 98.8) | 97.0% |
| Images with 60 to 100 shapes | 90.3% (90.2, 92.5, 88.3) | 89.0% |

- Four times the images bring nothing here, as far as one training can show it. Both trainings are equally long, so each image is shown 60 times instead of 240 times.
- The network knows its own images less by heart (1.6 points between them and the separate ones instead of about 3), but that doesn't make it better on new ones. So what I wrote after the 240,000 steps, that the 100,000 images limit the end of the curve, is not confirmed. If more images help here at all, they need an even longer training.
- With one to five shapes it was similar: from 100,000 to 1,600,000 images, DETR gained 2 to 3 points and the dense layers about 20 (128).

**Result:** finished. Up to 10, 30 and 100 shapes have three trainings each with their best rates, and the training with 400,000 images is there. The version without self-attention and 240,000 steps runs in 138.

## 124. Does the square root help the first YOLO on its own?

**Written:** December 26, 2026, before these trainings started, asked by the video session. Without the square root, the paper's version gets more images completely correct (71 instead of 67%, 87), but finds far fewer small shapes. The session that reviews the videos saw that two things change at once: at 3e-3 without the square root,
the network practically stops using its second box (0.4% of the shapes have two confident boxes, 98% with the square root at 1e-3).

**Test.** One box per cell without the square root, at 1e-3 and 3e-3, the next rate if the best one is at the edge, then three trainings. With the square root it is 92.8% (93.4, 92.8, 92.1) at 1e-3.

**Prediction.** *The video session:* 1 to 5 points less, and clearly fewer shapes found below 24 px. *Mine:* 2 to 8 points less, because small boxes fall below an overlap of a half more often and then count as missed. Below 24 px at least 20 points less.

**Refuted if** it gets within 1 point of the version with the square root, or finds as many shapes below 24 px (within 5 points).

**Result:** open.

## 125. Does a distribution help when a side of the shape is hidden?

**Written:** December 26, 2026, before these trainings started, asked by the video session. Distributions over bins (GFL, YOLOv8) are explained with sides that are hard to see: a blurry image, or something in front of the shape. In 44 and 120, blur doesn't make a difference between the ways to write a box. The session that reviews the videos measured why:
the distributions are as wide on blurry images as on sharp ones (9.0 px, 6.8 px with DFL), so the network was never less sure. The middle of a blurry edge is still exactly where the side is.

**Test.** Everything as in 44, plus one gray bar in every image. In about three of four images it covers one side of one shape, 16 to 48 px wide and at most 60% of the shape. The side lies anywhere under the bar, so the bar doesn't tell where. In the other images it covers nothing. The correct box is that of the whole shape. Center and size, one template,
four sides, bins, and bins with DFL, each at 3e-4, 1e-3 and 3e-3 (further at the edge), chosen on 3,000 separate images, then three trainings. Measured on 3,000 test images, separately for shapes with a covered side and for the others, and for rectangles on their own, because a covered circle or triangle gives its side away:
overlap, the error of the covered and of the visible sides, and the width of the distribution (standard deviation in px).

**Prediction.**
- *The video session:* the distributions are ahead on the covered shapes, but by less than 0.01.
- *Mine:* less than 0.005, and no clear winner. All of them are read as one number, the average, and the loss for the overlap trains the best single guess for every way. So a distribution has no advantage in the box itself.
- *Mine:* the width is where it shows. For rectangles, the distribution of the covered side is at least 1.3 times as wide as those of the visible ones with DFL, and less clearly without it.

**Refuted if** a distribution is ahead by more than 0.01 on covered rectangles, or if the covered sides are not wider (less than 1.1 times) with DFL. In the second case, the explanation of the video doesn't hold for these networks.

**Result (December 26, 2026; the overlaps and errors on covered shapes in this table are too good, see the correction below), three trainings each with the best rate for each way, 3,000 test images, 2,269 shapes with a covered side, 718 of them rectangles:** the distributions know that a covered side is less certain, but it doesn't help the box.

| Way, learning rate | Overlap, covered shapes | Overlap, covered rectangles | Overlap, all other shapes | Error of the covered and the visible sides, rectangles | Width of the distribution, the same sides |
|---|---:|---:|---:|---:|---:|
| Center and size, 0.001 | 0.906 | **0.897** (0.899, 0.896, 0.895) | 0.964 | 4.7 and 0.5 px |  |
| One template, 0.003 | 0.906 | **0.896** (0.896, 0.895, 0.896) | 0.965 | 4.8 and 0.5 px |  |
| Four sides, 0.001 | 0.907 | **0.897** (0.896, 0.898, 0.896) | 0.965 | 4.8 and 0.5 px |  |
| Distributions, 0.003 | 0.910 | **0.900** (0.899, 0.899, 0.901) | 0.967 | 4.7 and 0.4 px | 13.8 and 8.9 px |
| Distributions with DFL, 0.003 | 0.908 | **0.898** (0.899, 0.897, 0.898) | 0.965 | 4.8 and 0.4 px | 8.9 and 6.7 px |

- *The box:* on covered rectangles, all five are between 0.896 and 0.900. The best distribution is 0.003 ahead of the best other way, less than the 0.01 of the video session and the 0.005 I expected. The covered side is about 4.7 px off for every way, the visible ones about half a pixel. What is hidden can only be guessed.
- *The width:* the covered side of a rectangle gets a wider distribution than its visible sides, 1.3 times as wide with DFL and 1.6 times without it. I expected at least 1.3 with DFL. But without DFL it is clearer and not less clear, I was wrong about that.
- *A weak sign only:* how wide the distribution is and how far off the covered side is have a correlation of only 0.24 to 0.29 for rectangles. So the network knows that a side is covered, but hardly how wrong its guess is.
- So the explanation of the video holds for hidden sides, but not for blurry ones (9.0 px, the same as sharp ones).

**Correction (December 26, 2026): the hidden side is about 7.4 px off, not 4.7.** The script reads the box from the cell of the true center. With a hidden side, that cell tells how long the shape is. It came out because the video session asked how good the best guess could be: always the same share of the bar (53%, chosen on separate images) is 6.7 px off on the same 718 rectangles,
and a small network that learned from 45,000 other covered rectangles, with the bar, the visible part and the place in the image, is 6.3 px off. So 4.7 px can't be reached honestly. The session that reviews the videos found the same mistake independently.
Measured again with the box that the network is most certain about, among those that overlap the shape by more than 0.2, as a real detector would answer (in brackets the three trainings):

| Way | Overlap, covered rectangles | As measured before | Hidden side, rectangles | As measured before | Visible sides | Overlap without a bar, now and before | The hidden side has the widest distribution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Center and size | **0.864** (0.865, 0.864, 0.862) | 0.897 | **7.3 px** (7.2, 7.3, 7.3) | 4.7 px | 0.5 px | 0.964 and 0.964 |  |
| One template | **0.864** (0.865, 0.864, 0.864) | 0.896 | **7.2 px** (7.1, 7.2, 7.2) | 4.8 px | 0.5 px | 0.964 and 0.965 |  |
| Four sides | **0.862** (0.863, 0.865, 0.860) | 0.897 | **7.4 px** (7.4, 7.3, 7.6) | 4.8 px | 0.5 px | 0.965 and 0.965 |  |
| Distributions | **0.864** (0.863, 0.865, 0.864) | 0.900 | **7.4 px** (7.4, 7.3, 7.4) | 4.7 px | 0.4 px | 0.966 and 0.967 | 94% |
| Distributions with DFL | **0.864** (0.867, 0.862, 0.863) | 0.898 | **7.4 px** (7.2, 7.4, 7.5) | 4.8 px | 0.4 px | 0.965 and 0.965 | 81% |

- What stays: no way of writing the box is better on a hidden side. The networks are about 1 px worse than the best guess.
- For shapes without a bar, both ways of measuring give the same overlap within 0.001, so 44, 120 and 126 are fine.
- Added after the result, asked by the video session: in how many covered rectangles is the hidden side the one with the widest of the four distributions? See the last column, chance would be 25%. So the network does show which side it can't see.

## 126. Four sides, or just more maps?

**Written:** December 26, 2026, before these trainings started, asked by the video session. In 120, the soft-argmax with four sides beats the one with width and height when the box counts fully (0.969 against 0.940). The video session noticed that two things differ. With width and height, one map does everything: its average position is the
center, and the size is read from the features averaged with the same map. With four sides, every side has its own map and a linear correction of its position. And the center of the box is off by 3.05 px for triangles with width and height, only by 0.55 for rectangles and 0.37 for circles (four sides: 0.63, 0.38, 0.24). For a triangle,
the middle of the box isn't the center of the shape, so there the map has the hardest job.

**Test.** Width and height, 1,500 epochs, the box counting fully, own rate, three trainings each:
- *A, own map:* width and height are read with a map of their own, the center keeps its map.
- *B, own map and correction:* the same, and the center gets a linear correction like the sides have.
- *C, correction only:* one map as before, but with the correction. My addition, so that the map and the correction can be told apart.
- *D, four distances* (added on December 26, 2026, before the start of all four, an idea of the session that reviews the videos): one map as before, no correction, but left, top, right and bottom as distances from the average position, read from the same averaged features. The center that is answered and trained is the middle of this box, so
the map doesn't have to be in the middle anymore. It is the only one that changes nothing but the way to write down the box.

Also known: the dense layers predict width and height with the box counting fully, too, and their center is off by only 0.46, 0.35 and 0.77 px (rectangles, circles, triangles). So width and height alone can't be the reason.

**Prediction.**
- *The video session:* A brings the center error for triangles from 3 px to below 1, and the overlap to at least 0.955. B is within 0.005 of the four sides (0.969). If A changes nothing, its explanation is wrong.
- *Mine:* the same direction. A 0.950 to 0.965, triangles 0.8 to 1.5 px. B 0.960 to 0.970. C helps the center of triangles too, because the correction can move the center away from where the map looks, and lands at 0.945 to 0.960.
- *D:* the video session expects 0.955 to 0.968, and below 1 px for triangles. Mine: 0.950 to 0.965, and 0.6 to 1.2 px.

**Refuted if** neither A nor B gets within 0.01 of the four sides. If D does and A, B and C don't, describing the box by its sides is really the better way for this network.

**Result (December 26, 2026): it was mostly the one map with two jobs, not width and height.** 1,500 epochs, three trainings each, test images. The two old versions came out as before in the same run (0.940 and 0.969).

| | Learning rate | Overlap (IoU) | Center | Center of triangles |
|---|---:|---:|---:|---:|
| Width and height, one map (120) | 3e-3 | 0.940 (0.950, 0.937, 0.935) | 1.32 px | 3.05 px |
| C, one map and a correction | 3e-3 | 0.954 (0.964, 0.940, 0.958) | 0.72 px | 1.22 px |
| D, one map, four distances | 3e-3 | 0.963 (0.962, 0.967, 0.959) | 0.46 px | 0.79 px |
| A, own map for width and height | 1e-2 | 0.963 (0.966, 0.964, 0.958) | 0.73 px | 1.26 px |
| B, own map and a correction | 3e-3 | 0.965 (0.965, 0.967, 0.964) | 0.60 px | 1.03 px |
| Four sides, a map for each (120) | 3e-3 | **0.969** (0.967, 0.970, 0.970) | 0.42 px | 0.63 px |

- Not refuted: A and B get within 0.01 of the four sides (0.007 and 0.004), and so does D (0.007). Only the correction alone doesn't (0.015), and its trainings are far apart.
- So width and height work almost as well when they get their own map, or when the box is written as four distances from a place that doesn't have to be the middle. The four sides stay a little ahead: their worst training is better than the best one of A and D, and level with the best one of B.
- *The guesses:* A brings triangles to 1.26 px, not below 1 as the video session thought, but inside mine (0.8 to 1.5), and the overlap is inside both. B is within 0.005 of the four sides, as the video session thought. C is inside mine. D is inside both guesses.
- For the video: "four sides are better than width and height" would be wrong. "One map shouldn't have to find the center and the size" is what the numbers say, for this network with soft-argmax.

**Why it works, measured by the video session after the results, so it explains them and tests nothing.** 1,275 triangles of the test images whose own center is more than 2 px from the middle of the box, three trainings each. The task asks for the middle of the box.
- *One map:* the predicted center is 20, 36 and 39% of the way from the middle of the box to the triangle's own center. The map is pulled to where the shape is.
- *A, own map for the size:* only 5, 5 and 7% of the way. The center's map has 98 to 99% of its weight in the cells that touch the box. The size's own map has only 5, 6 and 8% there, an even map would have 13%: it reads the size mostly from the background around the shape, in all three trainings.
- *D, four distances:* the average position of the map goes 93, 83 and 90% of the way to the triangle's own center, once it doesn't have to be the middle of the box. The predicted middle is only 2% off that way.

## 127. Why does the paper's version of the first YOLO lose so much?

**Written:** December 26, 2026, before the trainings below started. Known (87): 66.6% of the images completely correct for the paper's version, 98.4% (98.7, 97.8, 98.6) for the best one (one box per cell, a convolution at the end, cross-entropy). The question of the project: do we understand this difference, and would longer training or more images close it?

**Measured first, with the finished networks (three trainings each, 3,000 new images):**
- *It isn't learned by heart.* The paper's version gets only 70, 69 and 69% of its own training images completely correct (new ones 67, 66, 65%). The best one: 99.6% of the training images, 98.9, 98.5 and 98.8% of new ones.
- *Half of the extra boxes are the second box of a cell that already answered.* In 14 to 15% of all images, everything is found and named correctly, and only such a box too many is wrong. All others hit the shape, but overlap it by less than half, nine out of ten missed shapes have such a box.
- *How doubles are removed matters a lot.* We removed a box if it overlaps a more certain one by more than half. With 0.1 to 0.3 instead, and an own cutoff, both chosen on separate images, the paper's version gets **77.8%** (78.3, 77.7, 77.3) instead of 66%. One box per cell 93.3%, cross-entropy 89.4%, no square root 73.0%, convolution at the end 99.0%, the best one 99.3%: they gain a point at most.
So about a third of the difference comes from how we count. The rest are boxes that aren't precise enough.

**Test.** The paper's version and the best one with 15,000, 60,000 and 240,000 steps and with 100,000 and 400,000 images. For the paper's version at 400,000 images and 60,000 steps: 256 and 4,096 instead of 1,024 hidden units, no dropout, and learning rates 3e-4 and 3e-3. One training each first, three for everything that gets into a video. Always with both ways of counting.

**Prediction** (doubles removed in the best way for each): the paper's version gets 84 to 90% with four times the training, 88 to 95% with sixteen times, and four times the images bring less than 3 points. No dropout brings 2 to 8 points, more hidden units less than 4. The best one stays above 99%.

**Refuted if** the paper's version gets within 2 points of the best one in any of these. Then it was only the training, and not the design.

**Added on December 26, 2026, before these started, after the box weights in 87:** the box counting 20 times (seeds 2 and 3), 50 and 100 times, and 20 and 50 times with 400,000 images and 60,000 steps. With 15,000 steps I expect 76 to 80% for 20 on average and less than 5 points more for 50. With a weight of 100, the certainty suffers, and the number of boxes is wrong more often.

**The weight of the box (December 26, 2026),** 100,000 images, 15,000 steps, one training each except for x 5, everything correct (with doubles removed in the best way for each):

| The box counts | 5 times | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| Everything correct | 66.6% (77.8), three trainings | 71.7% | 78.4% | 73.9% (79.9) | 57.5% (60.3) |

So the best weight is around 20, not 5, and more than that hurts, more than I expected for 50. With 100, it is worse than the paper's version. The number for 20 with the best removal of doubles comes with seeds 2 and 3.

**Four times the training, 100,000 images (December 26, 2026), one training each,** everything correct (with doubles removed in the best way for each):

| | 15,000 steps, three trainings | 60,000 steps | Its own training images, 60,000 steps |
|---|---:|---:|---:|
| Paper's version | 66.6% (77.8) | **83.1% (85.5)** | 86.8% |
| Best version | 98.4% (99.3) | 99.1% (99.2) | 99.7% |

The paper's version gains 16 points, 8 with the better way of counting. 84 to 90% was my guess, so yes. The distance shrinks from 32 points (as first counted, 15,000 steps) to 14 (60,000 steps, better counted).

**The box counting 20 times, now three trainings (December 26, 2026):** 74.6% (78.4, 74.2, 71.3). With the best way of removing doubles 82.7 and 81.6% in the second and third. So the first training was a lucky one, and I expected 76 to 80%. Compared with 66.6% (77.8) for the paper's weight of 5, it still helps.

**Four times the images, 400,000, with 15,000 steps (December 26, 2026), one training each:** paper's version 66.2% (79.2), best version 98.9% (99.2). With 100,000 it was 66.6% (77.8) and 98.4% (99.3), so more images change nothing after this short training, less than 3 points as expected.

**Four times the images and four times the training, 400,000 images, 60,000 steps (December 26, 2026), one training each,** everything correct (with doubles removed in the best way for each):

| | 100,000 images, 60,000 steps | 400,000 images, 60,000 steps | Its own training images, 400,000 |
|---|---:|---:|---:|
| Paper's version | 83.1% (85.5) | 85.2% (88.0) | 85.6% |
| Paper's version, the box counts 20 times | | **89.5% (91.3)** | 90.4% |
| Best version | 99.1% (99.2) | 99.4% (99.4) | 99.7% |

- Four times the images bring the paper's version 2 points, less than 3 as expected. With them, it gets as many of its own training images correct as new ones, so it isn't held back by the number of images.
- The weight of the box still helps after the longer training, by 4 points (3 with the better way of counting).
- The distance to the best version is now 8 to 14 points instead of 32. So more than half of it came from too little training, the weight of the box and how doubles are removed. The rest is still there.

**Which change matters after the longer training? Written on December 26, 2026, before the start, asked by the video session.** Everything with 400,000 images and 60,000 steps: as in the paper, the box counting 20 times, only one box per cell, only the convolution at the end, and the best version (all three changes). Each with its own learning rate, chosen with seed 1 on
separate images, then two more trainings with it. With 15,000 steps and 100,000 images it was 66.6, 74.6, 93.3, 98.1 and 98.4%. I expect only the convolution within 1 point of the best version, one box per cell at 95 to 98%, the box counting 20 times at 88 to 92%, and the paper's version at 84 to 87%, all of them on average.

**Result:** open.

## 128. The broad sweep: does one network learn faster, need more images, or need more parameters?

**Written:** December 26, 2026, before the trainings below started, asked for by the project's owner. Until now, the dense layers and DETR were compared after the same training (15,000 steps, 100,000 images). That may be unfair to one of them. In 122, both turned out to need different things: longer training helps DETR, but the dense layers only with more images.
Known, three trainings each, images with five shapes completely correct:

| | Dense layers | DETR (20 questions) |
|---|---:|---:|
| 100,000 images, 15,000 steps | 65% | 84% |
| 100,000 images, 60,000 steps | 65% | 92% |
| 400,000 images, 15,000 steps | 69% (69, 67, 71) | 85% (81, 86, 89) |
| 400,000 images, 60,000 steps | 81% | running |

So 400,000 images alone change little after 15,000 steps, as expected in 122 (66 to 74 and 83 to 87%), and the opening of the video stays true.

**Test,** one to five shapes. One training each first, then two more for every number that is used:
1. *Images and length:* 100,000, 400,000 and 1,600,000 images, 15,000, 60,000 and 240,000 steps.
2. *Learning rate:* a third and three times (DETR: twice) the usual one with 1,600,000 images and 60,000 steps, chosen on separate images.
3. *Size,* there too, each with two rates: dense layers with 64, 256 and 1,024 hidden units (4, 17 and 67 million parameters), DETR with 64, 128 and 256 numbers per question and with 3 and 6 layers.
4. *Seen images:* the score on 3,000 of its own training images, for each one. It separates "hasn't learned it yet" from "learned it by heart".
5. The same for up to 10 shapes afterwards, where the distance is larger (53 against 88%).

**Prediction,** images with five shapes:
- Dense layers: 60 to 68% with 100,000 images and 240,000 steps, however long it trains. 83 to 88% with 1,600,000 images and 60,000 steps, 89 to 94% with 240,000.
- DETR: 94 to 96% with 100,000 images and 240,000 steps, 97 to 98.5% with 1,600,000.
- So DETR stays ahead everywhere, but with the most of everything only by 4 to 9 points. The dense layers need at least four times the images and four times the steps to get where DETR is after 15,000.
- Size: 1,024 hidden units bring 1 to 4 points with many images and nothing with 100,000. A larger DETR brings less than 1.5 points, a smaller one costs 1 to 4.

**Refuted if** the dense layers get within 2 points of DETR anywhere with the same images and steps.

**The dense layers with 100,000 images and 240,000 steps (December 26, 2026), one training:** 70.4% of the images with five shapes completely correct (separate images 69.4), 89.8% of all test images. Of its own training images with five shapes, 99.1%. I expected 60 to 68%, so it is slightly more. But it has learned its images by heart, and sixteen times the training
brings 5 points over 15,000 steps (65%, three trainings). What the dense layers need here are more images, not more training.

**Four more (December 26, 2026), one training each,** images with five shapes completely correct (separate images; its own training images):

| | Dense layers | DETR (20 questions) |
|---|---:|---:|
| 100,000 images, 240,000 steps | 70.4% (69.4; 99.1) | **95.5%** (94.2; 99.1) |
| 1,600,000 images, 15,000 steps | 64.0% (67.1; 65.3) | 85.9% (84.5; 83.6) |
| 1,600,000 images, 60,000 steps | **85.4%** (83.0; 86.9) | **93.1%** (91.9; 92.7) |

- DETR with sixteen times the training: 94 to 96% expected, so yes. It gets nearly all of its own training images correct, just like the dense layers, but new ones, too.
- After 15,000 steps, sixteen times the images change nothing for either. There, the training is too short, not the images too few.
- Dense layers with the most images and 60,000 steps: 83 to 88% expected, so yes. That is where DETR is with 100,000 images and 15,000 steps (84%). So they need four times the training and more than four times the images for the same result.

**The learning rate of the dense layers with 1,600,000 images and 60,000 steps (December 26, 2026), seed 1,** five shapes: 83.7% with 1e-3 (separate images 80.8), 85.4% with 3e-3 (83.0). With 1e-2 nothing is learned (0%), so 3e-3 is the best.

**The learning rate of DETR there (December 26, 2026), seed 1,** five shapes: 94.4% with 3e-4 (separate images 92.3), 93.1% with 1e-3 (91.9), 90.4% with 2e-3 (89.6). 3e-4 and 1e-3 are level, and 1e-4 wasn't tried.

**The size of the dense layers there (December 26, 2026), 3e-3, seed 1:**

| Hidden units | Parameters | Five shapes (separate images) |
|---:|---:|---:|
| 64 | 4.4 million | 70.2% (69.6) |
| 256 | 17.1 million | **85.4%** (83.0) |
| 1,024 | 67.8 million | 80.9% (80.3) |

So more units bring nothing with this learning rate, and I had expected 1 to 4 points. 64 units cost 15 points. The other learning rates for these two sizes follow (64 with 1e-2, 1,024 with 1e-3).
*Both are there now:* 1,024 units get 84.6% with 1e-3 (separate images 84.9), so with their own rate they are level with 256 units (85.4, 83.0), and four times the parameters still bring nothing. 64 units learn nothing with 1e-2 (0%).
With only 100,000 images and 60,000 steps: 41.1% with 64 units and 60.2% with 1,024, against 65% with 256. There, 1,024 units get 97.1% of their own training images correct, so they have learned them by heart.

**The size of DETR there (December 26, 2026), 1e-3, seed 1,** 1,600,000 images and 60,000 steps:

| Numbers per question | Parameters | Five shapes (separate images) |
|---:|---:|---:|
| 64 | 0.37 million | **94.6%** (94.4) |
| 128 | 0.85 million | 93.1% (91.9) |
| 256 | 2.70 million | 93.4% (93.2) |

So the size hardly matters for DETR either, and the smallest one isn't worse. I had expected that it costs 1 to 4 points. The smallest DETR has 12 times fewer parameters than the smallest network with dense layers (4.4 million) and is 24 points ahead of it.
*The second learning rate is there now, and six layers instead of three:*

| Numbers per question | Layers | Parameters | Usual rate, 1e-3 | Second rate |
|---:|---:|---:|---:|---:|
| 64 | 3 | 0.37 million | **94.6%** (94.4) | 2e-3: 93.6% (92.6) |
| 128 | 3 | 0.85 million | 93.1% (91.9) | 3e-4: 94.4% (92.3) |
| 256 | 3 | 2.70 million | 93.4% (93.2) | 3e-4: 93.6% (93.8) |
| 128 | 6 | 1.45 million | 87.2% (85.1) | 3e-4: **95.1%** (94.0) |

With its own rate, each of the four gets 93.6 to 95.1%. So neither more numbers nor more layers bring anything that one training could show. With the usual rate, six layers would have looked 6 points worse than three. That is only the learning rate.

**A loss after every layer (December 26, 2026), seed 1,** also 1,600,000 images, 60,000 steps and 1e-3, 128 numbers and three layers: **96.1%** (separate images 96.3), against 93.1% (91.9) when only the last layer is scored. That is the largest gain of everything tried here for DETR, without a single parameter more. One training.

**The YOLO grid with 16 x 16 cells there (December 26, 2026), 3e-3, 0.19 million parameters, one training each,** 60,000 steps: 93.1% with 100,000 images, 90.1% with 1,600,000. With 100,000, it gets 99.8% of its own training images with five shapes correct. That more images make it worse is one training each and not explained yet; with 1,600,000 it gives 1.5% of the shapes two answers, with 100,000 only 0.6%.

DETR with 1,600,000 images and 60,000 steps gets 93.1%, and with 100,000 images it was 92% (three trainings). So sixteen times the images bring DETR nothing yet, and it gets no more of its own training images correct than new ones: it needs longer training. The dense layers gain 20 points from the same step (65 to 85%). The distance is 8 points there instead of 19 after the normal training.

**The dense layers with the most of everything (December 26, 2026, 10:29 PM), one training:** 1,600,000 images and 240,000 steps, 91.2% of the images with five shapes completely correct (separate images 89.6, own training images 94.2). I expected 89 to 94%. So with sixteen times the images and sixteen times the training they go from 65 to 91%, still 4 points behind what DETR gets with 100,000 images and the same training (95.5%, one training).

**DETR with the most of everything, and the dense layers in between (December 27, 2026), one training each,** 240,000 steps, images with five shapes completely correct (separate images; its own training images):

| Images | Dense layers | DETR (20 questions) |
|---:|---:|---:|
| 100,000 | 70.4% (69.4; 99.1) | 95.5% (94.2; 99.1) |
| 400,000 | 87.1% (83.1; 97.6) | **97.4%** (95.2; 96.7) |
| 1,600,000 | 91.2% (89.6; 94.2) | 97.2% (96.7; 98.0) |

- DETR: 97 to 98.5% expected, so yes, at the lower end. Of all test images, it gets 99.1% completely correct, the dense layers 96.9%.
- The distance shrinks from 25 points with 100,000 images to 10 with 400,000 and 6 with 1,600,000 (4 to 9 expected). DETR stays ahead everywhere so far, and never by less than 2 points.
- With 240,000 steps, sixteen times the images bring the dense layers 21 points, and DETR 2. So the dense layers need the images a lot more.
- One training each, and the learning rates were chosen with 60,000 steps. The repeats for 100,000 images are running.

**The repeats (December 27, 2026, 5:40 AM), three trainings each,** images with five shapes completely correct:

| | Dense layers | DETR (20 questions) | Distance |
|---|---:|---:|---:|
| 100,000 images, 15,000 steps (known) | 65% | 84% | 19 |
| 100,000 images, 240,000 steps | 68.9% (70.4, 64.9, 71.3) | **93.8%** (95.5, 93.2, 92.5) | 25 |
| 1,600,000 images, 60,000 steps, own best rates | 85.6% (85.4, 85.4, 85.9), 3e-3 | **94.7%** (94.4, 95.5, 94.4), 3e-4 | 9 |

- With 100,000 images, sixteen times the training: 60 to 68% expected for the dense layers, so slightly more, and 94 to 96% for DETR, so slightly less. The first training of DETR had been the best one of the three.
- So both halves of the answer hold with three trainings: the dense layers don't profit from longer training (4 points), they need more images (from 65 to 86% with sixteen times the images and four times the training). DETR needs longer training: 10 points with the same images.
- DETR with four times the training and 100,000 images already has 92% (three trainings). Sixteen times the images add about 3 points to that, sixteen times the training 2.
- *The YOLO grid with 16 x 16 cells and 400,000 images, 60,000 steps, one training:* 95.5% (separate images 94.9), after 93.1% with 100,000 and 90.1% with 1,600,000. So the drop with the most images isn't a trend, one of the three was probably just unlucky. The repeats with 100,000 are running.

**Result:** the main comparison is finished. DETR stays ahead with the same images and steps everywhere (6 to 25 points), so nothing is refuted. Open: 400,000 and 1,600,000 images with 240,000 steps have one training each, and the sizes, too.

## 129. Was it the dropout? The paper's dense layer is four times as wide as ours

**Written:** December 26, 2026, after the first training of each of the two networks below, and before all others. In 127, two versions with 400,000 images and 60,000 steps came out completely different from what I expected (no dropout 2 to 8 points, more hidden units less than 4):

| Everything correct (doubles removed in the best way) | Test images | Overlap of the boxes |
|---|---:|---:|
| Our "paper's version": 1,024 hidden units, 50% dropout | 85.2% (88.0) | 0.79 |
| 4,096 hidden units, 50% dropout, both as in the paper | **99.1%** (99.1) | 0.89 |
| 1,024 hidden units, no dropout | **99.4%** (99.4) | 0.96 |
| Best version, no dense layers | 99.4% (99.4) | 0.96 |

So the condition in 127 that refutes our explanation is met: both are within 2 points of the best version. When we built the paper's network smaller, we took a quarter of its hidden units, but kept its dropout. What we called the paper's version was never the paper's. With one training each, this is a first sign, but 14 points are far more than two trainings of the same network ever differed here. The version with 4,096 units isn't the original either: it also has fewer convolutions (9 instead of 24), a smaller last feature map (8,192 instead of 50,176 numbers go into the dense layer), smaller images, GroupNorm, Adam, and no pretraining. So it's a small copy of the first YOLO, and none of these numbers is a result of the original.

**Why it may be so.** Dropout switches off half of the hidden units at random in every training step, so the numbers for a box wobble. The name of a shape survives that, a position in pixels doesn't. With four times the units, the wobble averages out to about half. Without dropout there is none.

**Test 1, the normal training** (100,000 images, 15,000 steps, three trainings each, and the learning rates 3e-4, 1e-3 and 3e-3 with seed 1 for each): 4,096 hidden units with 50% dropout, and 1,024 without dropout. One training each with 1,024 units and 10 or 25% dropout, and with 4,096 units without it.
**Test 2, the whole table of 87 again on the paper's real dense layer** (4,096 units, 50% dropout), each with its own rate and three trainings: no weights, no square root, one box per cell, cross-entropy, and the box counting 20 times.
**Test 3, the wobble:** in the trained networks, dropout stays on for 50 answers to the same image. How far do the edges of a box move (standard deviation in pixels)?

**Prediction,** everything correct, on average:
- Test 1: 88 to 95% with 4,096 units and 50% dropout, 96 to 98.5% with 1,024 and none, against 66.6% before and 98.4% for the best version. 10% dropout lands at 92 to 97%, 25% at 80 to 91%.
- Test 2: every change brings less than 5 points on the paper's real layer, except for no weights, which costs 5 to 20. The square root is within 2 points of no square root.
- Test 3: the edges move at least 1.6 times as far with 1,024 units as with 4,096.

**Refuted if** 1,024 units without dropout get less than 90% after the normal training. Then the long training closed the distance, and not the missing dropout.

**What it means until this is measured:** 66.6% isn't the result of the first YOLO, and none of the differences in 87 between the versions with dense layers can be used, because all of them were measured with too few hidden units for that much dropout.

**Test 3, the wobble (December 26, 2026),** on the finished networks (400,000 images, 60,000 steps, one training each), 600 new images with 3,210 shapes:

| | Edges move with dropout on | Edges off without it (root mean square) | Slope of the size | Overlap |
|---|---:|---:|---:|---:|
| 1,024 hidden units, 50% dropout | 4.1 px | 3.7 px | 0.78 | 0.77 |
| 4,096, 50% dropout | 2.8 px | 1.9 px | 0.93 | 0.88 |
| 1,024, no dropout | | 0.8 px | 1.00 | 0.96 |
| Best version, no dense layers | | 0.8 px | 1.00 | 0.96 |

- The edges move 1.5 times as far with 1,024 units, and I expected at least 1.6 times. So a bit less than expected.
- The slope wasn't written down as an expectation, I found it here: when a shape is 10 px larger, the network with 1,024 units makes its size only 7.8 px larger (measured on the numbers it really learns, the square roots). Small shapes get boxes that are too large, and large shapes too small ones. A network that has to keep the wobble small can do that by pulling all its numbers towards the average.
- *Can it be undone without training?* A straight line for each of the four numbers, fitted on 1,500 separate images: with doubles removed in the best way, 88.0% becomes 92.9%, and the overlap 0.79 becomes 0.83 (3,000 test images). With the usual limit of 0.5, it gets worse (85.2 to 61.7%), and I don't know why yet. With 4,096 units and without dropout, the line changes nothing.
So the pull towards the average is real, but it is only a part of the loss.

**Test 1, the normal training (December 26, 2026),** 100,000 images, 15,000 steps, 1e-3, three trainings each:

| Everything correct | Test images | Doubles removed in the best way | Overlap | Its own training images |
|---|---:|---:|---:|---:|
| 1,024 hidden units, 50% dropout (what we had called the paper's version) | 66.6% (67.4, 66.1, 66.3) | 77.8% | 0.77 | 69% |
| 4,096 hidden units, 50% dropout, both as in the paper | **96.1%** (96.3, 95.9, 96.1) | 97.3% | 0.86 | 98.0% |
| 1,024 hidden units, no dropout | **98.5%** (98.4, 98.6, 98.4) | 98.9% | 0.93 | 99.6% |
| Best version: one box, a convolution at the end, cross-entropy | 98.4% (98.7, 97.8, 98.6) | 99.3% | | 99.6% |

- The dropout it is, not the length of the training: without it, the first YOLO with 1,024 units is as good as our best version, after the same normal training. I expected 96 to 98.5%.
- With the paper's 4,096 units, the dropout costs only 2 points, better than the 88 to 95% I expected.
- So on these images, neither the dense layers, nor the two boxes, nor the squared errors hold the first YOLO back, when all of them are together. The learning rates 3e-4 and 3e-3 are still running, they can only make these numbers better.
- Dropout is there against learning by heart, and our 100,000 images don't need that: even without it, 99.6% of the training images and 98.5% of new ones are correct. With few real photos that can be different. The first YOLO was trained on those, and a version without dropout is added to the trainings on PASCAL VOC.

**Test 4, real photos, written on December 26, 2026, before the start:** the same network on PASCAL VOC (16,551 photos, 20 categories, ResNet-18 as the first layers, 4,096 hidden units), with 50% dropout and without it, once starting from ImageNet and once from scratch, one training each first. I expect that dropout helps there: 1 to 4 points mAP from scratch,
and between 1 point less and 2 points more when starting from ImageNet. If it costs 2 points or more in both, the paper would have been better off without it, at least in our small copy.

**Test 5, few images, asked by the video session, written on December 26, 2026, before the start:** only 10,000 images instead of 100,000, 15,000 steps, own learning rate each, three trainings: 4,096 units with 50% dropout, 4,096 without, and the convolution at the end. If the network learns its images by heart there, dropout should help it, and that would be the reason why the paper has it.
The video session expects that dropout helps the version with dense layers, and that the convolution stays clearly ahead of both. I expect the same: 2 to 8 points for the dropout, and the convolution at least 3 points ahead of the better one of the two.

**Learning rates for test 1 (December 26, 2026), seed 1, 1,500 separate images:** 4,096 units with 50% dropout get 95.1, 96.6 and 90.9% with 3e-4, 1e-3 and 3e-3, so 1e-3 is the best and 96.1% is final. 1,024 units without dropout: 99.3% with 3e-4 and 98.4% with 1e-3, 3e-3 is running.

**How wide does a layer with 50% dropout have to be? (December 26, 2026),** 400,000 images, 60,000 steps, 1e-3, one training each. The first line was planned in 127:

| Hidden units, 50% dropout | Everything correct (doubles removed in the best way) |
|---|---:|
| 256 | **14.0%** (25.2) |
| 1,024 | 85.2% (88.0) |
| 4,096, as in the paper | **99.1%** (99.1) |
| 1,024, no dropout | 99.4% (99.4) |

In 127, I had expected less than 4 points from more units. With 256, the network gets only 13.9% of its own training images completely correct, so it can't learn the positions, however long it trains. With 1,024 units and 3e-3 instead of 1e-3 it is 75.3%, so the learning rate wasn't the reason either.
*10% dropout* with 1,024 units after the normal training: 97.3% (98.2), one training. I expected 92 to 97%.

**Test 6, asked by the video session, written on December 26, 2026, before the start:** the same after the normal training (100,000 images, 15,000 steps), with 256 units, with 50% dropout and without any, own learning rate each, three trainings. The version without dropout shows whether 256 units are simply too few. I expect less than 15% with dropout, and 94 to 98% without it. If the version without it stays below 80%, the units themselves are the problem.

**Test 4, the first four trainings on real photos (December 26, 2026),** 15,000 steps (90 times through the photos), the same learning rate (5e-4), one training each, mAP on the 4,952 test photos:

| | 50% dropout, as in the paper | No dropout |
|---|---:|---:|
| Starting from ImageNet | 58.9 | 59.1 |
| From scratch | 39.5 | 41.0 |

From scratch, I had expected that dropout helps by 1 to 4 points. So far it doesn't, the network without it is 1.5 ahead. That can be the short training: dropout slows a network down, and it only helps once the photos are learned by heart. So this is not a result yet.
*Written before the next trainings:* the learning rates 1.7e-4 and 1.5e-3 for both versions, further at the edge, chosen on the first 1,000 test photos and then measured on the other 3,952, three trainings each. From scratch also 45,000 steps, with the score on their own training photos. I expect less than 1.5 points between the two when starting from ImageNet, and that dropout is 1 to 4 points ahead from scratch after 45,000 steps, because the version without it knows its photos by heart by then.

**The best rate without dropout, and less dropout (December 26, 2026),** 1,024 units, seed 1, separate images: 98.1, 99.3, 98.4 and 98.8% with 1e-4, 3e-4, 1e-3 and 3e-3. So 3e-4 is the best, and the three trainings of the table above get repeated with it. 98.5% above is with 1e-3. All four are within 1.2 points, so the rate hardly matters without dropout.
With 1,024 units and 25% dropout: 92.7% (95.0 with doubles removed in the best way), one training. I expected 80 to 91%, so it costs less than I thought: 98.4, 97.3, 92.7 and 66.6% with 0, 10, 25 and 50%, all with 1e-3.

*The four networks of test 4 again (December 26, 2026),* on the 3,952 test photos that no learning rate is chosen on, and on 2,000 of their own training photos, mAP, one training each: starting from ImageNet 58.5 with dropout (own photos 77.1) and 59.2 without (78.7), from scratch 39.3 (48.4) and 40.7 (51.8). So from scratch, neither of them knows its own photos well after 15,000 steps. They need the longer training that is planned.

**Taken out of the plan of 127 (December 26, 2026, 7 PM):** the version with 1,024 units and 50% dropout with 240,000 steps. It would have taken eight more hours, and it only shows how far our own mistake can be trained away. I stopped it after two hours, without having seen a score. The best version with 240,000 steps waits until there is room.

**Test 2, the whole table on the paper's real dense layer (December 26, 2026, 8:48 PM),** 4,096 units, 50% dropout, 100,000 images, 15,000 steps, three trainings each, own learning rate chosen with seed 1 on 1,500 separate images:

| Version | Rate | Everything correct, test images | Doubles removed in the best way | Overlap |
|---|---:|---:|---:|---:|
| All of the paper's choices | 1e-3 | **96.1%** (96.3, 95.9, 96.1) | 97.3% | 0.86 |
| No weights in the error | 1e-3 | **89.3%** (90.3, 88.8, 88.8) | 92.0% | 0.81 |
| No square root | 1e-3 | 94.4% (93.5, 95.1, 94.6) | 96.1% | 0.86 |
| Cross-entropy | 1e-3 | 96.3% (95.7, 96.2, 97.1) | 97.1% | 0.87 |
| The box counts 20 times instead of 5 | 1e-3 | 98.0% (98.0, 97.8, 98.1) | 98.1% | 0.88 |
| One box per cell | 3e-4 | 98.2% (98.2, 98.1, 98.3) | 98.3% | 0.88 |
| No dropout | 1e-3 | 98.2% (98.3, 98.1, 98.2) | 98.3% | 0.90 |
| *1,024 units, no dropout* | 3e-4 | 98.6% (98.5, 98.7, 98.7) | 98.8% | 0.93 |
| *Only the convolution at the end, no dense layers (87)* | 3e-3 | 98.1% (98.1, 97.1, 99.2) | | |
| *Best version: one box, a convolution at the end, cross-entropy (87)* | 3e-4 | 98.4% (98.7, 97.8, 98.6) | 99.3% | 0.94 |

- *No weights* costs 7 points (5 to 20 expected). Of the paper's choices, it matters by far the most here.
- *Cross-entropy* changes nothing (0.2 points). With too few units, it had looked like 15 to 22.
- *One box, a larger weight for the box, and no dropout* bring 2 points each (less than 5 expected). With too few units, one box had looked like 26 points and the larger weight like 8.
- *No square root* costs 1.7 points (within 2 expected), and the three trainings don't overlap with the paper's version. At first I had chosen 3e-3 for it, because seed 1 was ahead by one point on the separate images (94.3 against 93.2). But that training was lucky: with 3e-3, the three get 93.6, 88.4 and 90.0%, on average 90.7. So both rates got three trainings, and 1e-3 is clearly better on the separate images, too (96.4 against 91.1, doubles removed in the best way). With only the first choice, the square root would have looked worth 5 points.
- 1,024 units without dropout are as good with 3e-4 (98.6%) as with 1e-3 (98.5%).
So as a whole, the small copy of the first YOLO is within 2.5 points of our best version. The three changes that bring something each bring about the same 2 points, so they probably repair the same thing, the boxes that don't fit well enough. That is a guess, and it isn't tested.

**What happens to the second box? Measured by the session that reviews the videos (December 26, 2026),** 20,365 shapes in new images, 100,000 training images, 15,000 steps, 1e-3, three trainings unless noted:

| | Both boxes of the cell confident (above 0.3) | The cell alone tells which of its two boxes is used |
|---|---:|---:|
| 4,096 units, 50% dropout | 92% (92, 92, 93) of the shapes | 58 to 60%, hardly more than guessing |
| 4,096 units, no dropout | 0.7, 0.0, 2.2% | 98.6, 100, 98.4% |
| 1,024 units, 10% dropout, one training | 94% | 57% |
| 1,024 units, no dropout, 3e-4 | 0% in all three | at least 99.9% |

Expected there before looking: below 5% confident twice (yes), and the cell decides for more than 99% of the shapes (missed in two of three trainings).
- With dropout, both boxes draw nearly the same box (width to height differs by a factor of 1.09), and both are sure about it. That is where the double answers come from that one box per cell can't give.
- Without dropout, every cell settles on one of its two boxes and never uses the other one. So neither network does what the two boxes were meant for, one for tall and one for wide shapes.
- It isn't a rule: without the square root, the second box is used less in spite of 50% dropout. Both are confident for only 42, 26 and 26% of the shapes (4,096 units, 1e-3), and with 3e-3, the rate that turned out to be the wrong one, the second box was gone.
- Without the weights, most of the additional mistakes are boxes that don't fit, mostly around small shapes.

**Which shapes need the square root? Measured there, too,** 3,000 other new images, three trainings each, share of the shapes that are found:

| Longer side of the shape | With the square root | Without |
|---|---:|---:|
| Below 24 px (178 shapes) | **91%** (92, 91, 89) | 80% (83, 80, 78) |
| 24 to 40 px (1,581) | 98.8% | 96.8% |
| 40 to 64 px (4,933) | 99.7% | 99.2% |
| 64 px and more (8,743) | 99.8% | 99.6% |

So it does what the paper made it for: it helps the small shapes, 11 points for the smallest. For the large ones it hardly matters. In 87, with too few hidden units and 3e-3 without the square root, it had looked like 45 points for the smallest.

**Test 4, own learning rates and three trainings each (December 27, 2026, 2:10 AM),** 15,000 steps, mAP on the 3,952 test photos that no rate was chosen on, and on 2,000 of its own training photos:

| | Rate | New photos | Its own training photos |
|---|---:|---:|---:|
| Starting from ImageNet, 50% dropout | 5e-4 | 56.9 (58.5, 55.9, 56.2) | 74.5 |
| Starting from ImageNet, no dropout | 1.7e-4 | **60.1** (59.7, 60.5, 60.2) | 80.3 |
| From scratch, 50% dropout | 1.5e-3 | 35.1 (38.9, 30.0, 36.5) | 41.9 |
| From scratch, no dropout | 5e-4 | **38.6** (40.7, 38.6, 36.4) | 49.2 |

- So far, the version without dropout is 3 points ahead in both, and I had expected less than 1.5 points of difference when starting from ImageNet. That guess is refuted if it stays like this.
- **Not final:** for the version with dropout, the rates were chosen with one training, and the second best was close (first 1,000 photos: 42.6 against 41.0 from scratch, 61.2 against 59.6 from ImageNet). From scratch, the three trainings at 1.5e-3 have only 38.4 on average there, less than the one with 5e-4. So the second rate gets three trainings, too, and the average decides.
- After 15,000 steps, none of the networks from scratch knows its own photos well (42 to 49). So this doesn't answer yet if dropout helps once they do. That is what the training with 45,000 steps is for, and it waits for the new choice of the rate.

**Test 4 with the second rate (December 27, 2026, 1:06 PM):** both rates of the version with dropout have three trainings now, and the average on the first 1,000 photos decides (from scratch 41.8 at 5e-4 against 38.4 at 1.5e-3, from ImageNet 60.4 at 1.7e-4 against 60.1 at 5e-4). mAP on the other 3,952 photos:

| | Rate | New photos | Its own training photos |
|---|---:|---:|---:|
| Starting from ImageNet, 50% dropout | 1.7e-4 | 58.2 (58.3, 57.8, 58.5) | 76.8 |
| Starting from ImageNet, no dropout | 1.7e-4 | **60.1** (59.7, 60.5, 60.2) | 80.4 |
| From scratch, 50% dropout | 5e-4 | **39.5** (39.3, 40.0, 39.3) | 50.0 |
| From scratch, no dropout | 5e-4 | 38.6 (40.7, 38.6, 36.4) | 49.2 |

- *From scratch, the order turned around:* no longer 3 points behind, but 1 point ahead, with trainings that overlap. So they are level after 15,000 steps. The first choice of the rate was one lucky training again (42.6 on the first 1,000 photos, the two others brought the average to 38.4).
- *From ImageNet, dropout still costs 2 points,* without an overlap. I had expected less than 1.5, so that guess is just missed.
- Three times as long from scratch (45,000 steps) starts now, with these rates. One training with 5.6e-5 checks whether 1.7e-4 is at the edge.

**Test 6, 256 units (December 27, 2026, 3 AM), final,** 100,000 images, 15,000 steps, three trainings each:

| 256 units | Rate | Everything correct, test images | Doubles removed in the best way | Overlap |
|---|---:|---:|---:|---:|
| 50% dropout | 1e-4 | 8.8% (9.1, 8.4, 8.8) | 18.9% | 0.68 |
| No dropout | 1e-3 | **98.2%** (98.1, 98.2, 98.4) | 98.4% | 0.92 |

- Confirmed: less than 15% with dropout. Without it, 256 units are even a bit better than the 94 to 98% I expected, and as good as 1,024 units (98.6%) and 4,096 (98.2%). So the number of units isn't the problem, only the dropout in front of so few of them.
- With dropout, all five rates from 3e-5 to 3e-3 give 7 to 9%, so the rate isn't the reason.

**Test 5, only 10,000 images (December 27, 2026, 4:14 AM), the two versions with dense layers are final,** 15,000 steps, three trainings each, own learning rate:

| 4,096 units | Rate | Everything correct, test images | Its own training images |
|---|---:|---:|---:|
| 50% dropout | 3e-4 | **67.3%** (67.0, 67.0, 68.0) | 90.7% (91.5, 90.2, 90.4) |
| No dropout | 3e-4 | 60.7% (59.8, 61.0, 61.3) | 99.8% in all three |

- Confirmed: with few images, dropout helps, by 6.7 points (2 to 8 expected). Without it, the network knows its own images by heart. With 100,000 images, it was the other way around (96.1% with, 98.2% without).
- The convolution at the end is far ahead of both, much more than the 3 points I expected: **97.2%** (97.2, 97.6, 96.7) with 3e-4. *Final (6:10 AM).* With seed 1, three rates had been level on the separate images (97.1, 96.5 and 97.1% with 3e-4, 1e-3 and 3e-3), so all of them got three trainings: 97.2, 97.0 and 95.8% there, and 97.2, 97.3 and 95.5% on the test images. With only the first training, 3e-3 would have been chosen, and the number would have been almost 2 points too low.
  It is also ahead with the stricter limit of 134: with an overlap of 0.7 it still gets 93%, the dense layers 31% with dropout and 25% without.

**Test 7, the same number of epochs, asked by the project's owner, written on December 27, 2026, before the start.** Test 5 has the same number of steps as the trainings with 100,000 images (15,000 steps of 100 images), not the same number of epochs. So each of the 10,000 images is shown 150 times, and each of the 100,000 only 15 times. Many would expect the same number of epochs. That would be 1,500 steps with 10,000 images.
Known from the scores during the trainings of test 5 (500 images, average of three): they still go up until about 10,000 steps, and none of them falls again. So the long training doesn't hurt the small set. After 1,500 of the 15,000 steps, it is 36% without dropout, 29% with it and 92% with the convolution, but there the learning rate is still high.
*Test:* the three versions of test 5 with 10,000 images and 1,500 steps, the learning rate falls to zero by then. Own rates, three trainings each.
*I expect* 35 to 55% without dropout, 25 to 45% with it, and 91 to 96% with the convolution. So with the same number of epochs, dropout doesn't help anymore, because the images haven't been learned by heart yet. Refuted if dropout is still ahead.

**Test 7, the same number of epochs (December 27, 2026, 8:50 AM):** 10,000 images, 1,500 steps, so each image is shown 15 times as with 100,000 images. Three trainings for every rate:

| | Best rate | Everything correct, test images | Its own training images | With 150 times (test 5) |
|---|---:|---:|---:|---:|
| 4,096 units, 50% dropout | 3e-4 | 21.6% (20.0, 22.9, 22.0) | 30.0% | 67.3% |
| 4,096 units, no dropout | 1e-3 | **28.3%** (28.3, 31.0, 25.7) | **90.3%** | 60.7% |
| A convolution at the end | 1e-3 | **94.1%** (93.8, 94.0, 94.4) | 97.6% | 97.2% |

- As expected, dropout doesn't help with the same number of epochs, it costs 7 points. But the reason I gave is wrong. I thought the images wouldn't be learned by heart after 15 epochs. Without dropout, the network already knows 90% of them, and only gets 28% of the new ones. Dropout prevents that, but with it, the network learns too slowly to be any better.
- Both dense versions are lower than I expected (35 to 55 and 25 to 45%). The convolution is inside 91 to 96%.
- So "with few images, dropout helps" is only true with enough training: 150 times each image, not 15.
- With dropout, 3e-4 was the lowest rate at first. 1e-4 is clearly worse (12.4%: 12.9, 12.1, 12.1), so 3e-4 stays.

**Result:** tests 1, 2, 3, 5 and 6 are done. Test 7, too. Open: test 4.

## 130. Does the dropout in EfficientNet's head cost it the center?

**Written:** December 26, 2026, before the start, asked by the session that reviews the videos after 129. EfficientNet-B0 with ImageNet weights and 1,000 images places the center 0.9 px off with its usual head (average pooling, then x, y and the shape from one layer) and 0.5 px with our averaging head. We say the reason is the average over the feature map. But its usual head also has 20% dropout in front of the last layer, and ours has none.
Known from the saved answers: there is no pull towards the average (slope 0.99 to 1.00), different from 129.

**Test.** The usual head without dropout, the same training otherwise, own learning rate chosen on development images, then three trainings.

**Prediction:** 0.75 to 0.95 px, so the average over the feature map stays the main reason. **Refuted if** it gets to 0.65 px or less.

**Result (December 26, 2026): no.** Without the dropout, the usual head places the center 1.00 px off (1.02, 0.98, 1.01, median distance, average over the four sizes), with it 0.92 px (0.94, 0.92, 0.92), and our averaging head 0.47 px. The best rate without dropout is 3e-3, by 100.0 against 99.9% correct shapes on the development images. With 1e-2, it was 0.94 px there, so the rate doesn't change the answer.
It lands a little above the 0.75 to 0.95 px I expected, and far from the 0.65 px that would have refuted our explanation. So the average over the feature map stays the main reason. 20% dropout in front of 1,280 numbers costs nothing here, different from 50% in front of 1,024 in 129.

## 131. EfficientNet's center with the learning rate chosen by the distance

**Written:** December 26, 2026, before the start, asked by the session that reviews the videos. In 103 and 130, the best learning rate was the one with the most correct shapes, and only then the distance decided. But the comparison (0.9 px with the usual head, 0.5 px with our averaging head) is about the distance, and nearly every rate gets 99.9% of the shapes correct. Our head was only tried up to 3e-3, where it had 0.29 px instead of 0.49 px on the development images (seed 1).

**Test.** The same three heads (ours, the usual one, the usual one without dropout), pretrained, 1,000 images. The rate is now the one with the smallest distance among those with at least 99% correct shapes, further up until the best isn't the highest one tried. Three trainings each.

**Prediction:** our head gets 0.25 to 0.4 px, the usual one stays at 0.85 to 1.05 px with and without dropout. So the distance between them grows from two times to about three times. **Refuted if** the usual head gets below 0.6 px.

**Result (December 26, 2026): the distance between them is larger than expected.** Three trainings each, median distance of the center, average over the four sizes:

| Head | Best rate by distance | Test images |
|---|---:|---:|
| Ours | 1e-2 | **0.22 px** (0.23, 0.22, 0.22), it was 0.47 px with 1e-3 |
| Usual one | 3e-2 | 1.31 px (1.36, 1.10, 1.48) |
| Usual one, 1e-2 | second best | **0.92 px** (0.94, 0.92, 0.92) |
| Usual one without dropout | 1e-2 | 0.99 px (1.05, 0.98, 0.95) |

- Our head gets twice as precise with the higher learning rate, a bit better than the 0.25 to 0.4 px I expected. 3e-2 was tried, too, and is no better (0.227 against 0.218 px on the development images).
- For the usual head, 3e-2 and 1e-2 were level on the development images (1.00 and 1.02 px, one training each), but on average 3e-2 is clearly worse. One training was too little to choose between them. 0.92 px is the best this head reaches with any rate, so that is the fair number for it.
- So with the same convolutions, the usual head is about four times as far off as ours, not two times. The usual head never gets below 0.6 px.

## 132. YOLO26n without enlarging the images, and three times with 10,000 images

**Written:** December 26, 2026, before the start, asked by the session that reviews the videos.

**Known** (YOLO26n, our images are 256 px): it enlarges them to 640 px by default. From scratch with 1,000 images, it names 100.0% of the shapes correctly and places the center 0.44 px off (0.41, 0.51, 0.40). Without its augmentations, one training each: 98.6% and 0.52 px with 640 px, 91.5% and 1.47 px with 256 px. Pretrained with 10,000 images, one training: 0.075 px, against 0.062, 0.062 and 0.069 px for our small network with 1.5 million images.

**Test.**
1. Pretrained, 10,000 images, two more trainings.
2. From scratch, 1,000 images, 256 px, with all its augmentations, three trainings. Later the same pretrained.

**Prediction.** The review session expects for 2: 93 to 99% of the shapes, nearly all mistakes between 20 and 40 px, and the center 0.7 to 1.5 px off. I expect 97 to 99.8% and 0.6 to 1.0 px, because the augmentations alone brought more with 640 px than I would have thought. For 1, I expect 0.06 to 0.10 px in both, so that ours stays as good or a little better.

**Refuted if** YOLO gets 99.5% or more and stays below 0.6 px with 256 px. Then enlarging the images isn't how it gets both.

**Result (December 26, 2026): enlarging the images isn't how it gets both.** Median distance of the center and correct shapes on the 20,000 test images, average over the four sizes, three trainings each:

| YOLO26n | Shapes | Center |
|---|---:|---:|
| From scratch, 1,000 images, all augmentations, 640 px (known) | 100.0% (99.99, 99.94, 99.98) | 0.44 px (0.41, 0.51, 0.40) |
| The same with 256 px | **99.8%** (99.75, 99.83, 99.70) | **0.58 px** (0.59, 0.55, 0.61) |
| Pretrained, 10,000 images, 640 px | 100.0% in all three | **0.076 px** (0.075, 0.075, 0.079) |

- *Test 2:* both limits that refute the explanation are met on average (99.5% or more, and below 0.6 px, though one training is at 0.61). Enlarging helps YOLO a little, mostly with the center, but it isn't its secret. The review session expected 93 to 99%, I expected 97 to 99.8% and 0.6 to 1.0 px.
  Nearly all mistakes are between 20 and 40 px, as expected (99.1, 99.3 and 98.8% there, at least 99.9% above).
- The augmentations matter more for YOLO: without them, it was 91.5% and 1.47 px with 256 px (one training).
- *Why it fits what we found in our own network:* there, the larger image only helped because it gave more cells (4 x 4 became 10 x 10), and 16 x 16 cells on the normal image did the same. YOLO26n makes its finest predictions on a map 8 times smaller than the image, so it has 32 x 32 cells even with 256 px. That the cells are the reason for YOLO, too, isn't tested, it only fits.
- *Test 1:* as expected (0.06 to 0.10 px). Our small network with 1.5 million images is at 0.064 px (0.062, 0.062, 0.069), so it's level or a little better.

## 133. How close does EfficientNet get with 10,000 images, if its learning rate is chosen by the distance?

**Written:** December 26, 2026, before the start, asked by the session that reviews the videos. YOLO26n, pretrained with 10,000 images, is at 0.076 px (132), and our small network with 1.5 million images at 0.064 px (0.062, 0.062, 0.069). So we say that ours is as good as the best result of the large ones. But EfficientNet-B0 with our averaging head was only trained once with 10,000 images, with 1e-3: 0.15 px (55).
With 1,000 images, a rate of 1e-2 made the same network twice as close (131).

**Test.** EfficientNet-B0, pretrained, our averaging head, 10,000 images, only mirrored, 306,000 images shown, exactly as many as YOLO26n (55 had 300,000). 3e-3, 1e-2 and 3e-2 with seed 1, further at the edge, the smallest distance on the development images among the rates with at least 99% correct shapes. Then three trainings, also with the second-best rate if it is within 10%.

**Prediction:** 0.065 to 0.095 px, about level with YOLO26n and a little behind ours. **Refuted if** it is below 0.06 px. Then the sentence in the video has to go.

**Result (December 26, 2026, 8:38 PM), confirmed.** On the development images, 1e-2 was best (0.081 px; 3e-3 0.098, 3e-2 0.084). On the test images, three trainings each, 100.0% correct shapes in all six:

| Rate | Average of the four sizes | Each training |
|---|---|---|
| **1e-2** | **0.075 px** | 0.077, 0.073, 0.077 |
| 3e-2 | 0.086 px | 0.090, 0.091, 0.079 |

So with 10,000 images, EfficientNet-B0 is level with YOLO26n (0.076 px). With 1e-3 it was 0.15 px (55): half of that was the learning rate. Our small network with 1.5 million images stays a little ahead (0.064 px), but its three trainings go from 0.062 to 0.069, so a difference of 0.01 px between two networks is hardly more than the spread. The two large ones make their mistakes in different places: EfficientNet is further off with the smallest shapes (0.126 px against 0.069), YOLO26n with the largest (0.095 against 0.051).

## 134. Why does the dropout hurt the boxes, and how much of it can the first YOLO take?

**Written:** December 26, 2026, before the trainings and measurements below started, asked for by the video session and the session that reviews the videos. All with our small copy of the first YOLO, 100,000 images, 15,000 steps, 1,024 hidden units if nothing else is said.
Known (129): with 50% dropout it gets 66.6% of the images completely correct, without any 98.5%. With 10 and 25% it is 97.3 and 92.7%, one training each. In the finished networks of the long training, one each, small shapes got boxes that are too large and large shapes too small ones: when a shape is 10 px larger, its box only gets 7.8 px larger. That was found while measuring something else, so it needs its own test.

**The idea.** Dropout makes every number that comes out of the dense layer wobble during the training. For a category, that hardly matters: the correct score only has to stay the highest one. The four numbers of a box are positions, so the whole wobble goes into the squared error. The network can only make it smaller by using smaller weights, and then its boxes move towards the average.

**Test 1, the curve:** 10 and 25% dropout, seeds 2 and 3 with 1e-3, and their own rates (3e-4, 1e-3, 3e-3, further at the edge), three trainings with the best one. If their own rate changes less than the trainings differ among each other, the curve shows all four points with 1e-3 and says so.
**Test 2, the pull towards the average:** the same measurement as before (600 images, 3,210 shapes) for three trainings each: 1,024 units with 50% and without dropout, 4,096 units with 50% and without. For 10 and 25% as soon as their trainings are there.
**Test 3, where it does the damage:** 50% dropout again, but only in front of some of the outputs. All of them share the same dense layer. *Only the boxes:* the four numbers of every box get their values from half of the units, the certainties and the categories from all of them. *Only the rest:* the other way around. Own rates, three trainings each.

**Prediction:**
- Test 1: 96.5 to 98% with 10%, 90 to 94% with 25%. The best rates change them by less than 2 points.
- Test 2: the size follows with a slope of 0.70 to 0.82 with 1,024 units and 50% dropout, 0.88 to 0.95 with 4,096 units, and 0.97 to 1.01 without dropout.
- Test 3: with dropout only in front of the boxes 60 to 75% completely correct, nearly as bad as with dropout everywhere. Only in front of the rest 95 to 98.5%.

**Refuted if** dropout only in front of the rest costs more than dropout only in front of the boxes. Then the boxes aren't the reason. The pull is refuted if the slopes with and without dropout overlap in test 2.

**Test 2, the pull towards the average (December 26, 2026, 10:18 PM), confirmed.** Three trainings each:

| | Slope of the size | Edges move with dropout on | Edges off without it (root mean square) |
|---|---:|---:|---:|
| 1,024 hidden units, 50% dropout | **0.73** (0.74, 0.73, 0.73) | 4.4 px | 4.3 px |
| 4,096, 50% dropout | **0.90** (0.90, 0.90, 0.90) | 3.0 px | 2.5 px |
| 4,096, no dropout | 0.97 (0.97, 0.97, 0.97) | | 1.8 px |
| 1,024, no dropout | 0.99 (0.99, 0.99, 0.99) | | 1.7 px |
| *1,024, 10% dropout, one training* | 0.93 | 2.2 px | 2.4 px |
| *1,024, 25% dropout, one training* | 0.87 | 3.2 px | 3.2 px |

So when a shape is 10 px larger, the box only gets 7.3 px larger with 1,024 units and 50% dropout, and 9.9 px without dropout. All three trainings of each network agree to within 0.01, and nothing overlaps. More dropout means more wobble and a stronger pull, in exactly this order. (The size is measured on the square roots that the network learns, so the 7.3 px are only roughly right for a shape of average size.)

**Test 3, where it does the damage (December 27, 2026, 4:14 AM), the numbers I expected are refuted for the boxes.** 1,024 units, 100,000 images, 15,000 steps, three trainings each, own learning rate:

| 50% dropout in front of | Rate | Everything correct | Overlap | Slope of the size | Edges off (root mean square) |
|---|---:|---:|---:|---:|---:|
| nothing | 3e-4 | 98.6% | 0.93 | 0.99 | 1.7 px |
| only the certainties and the categories | 3e-3 | **96.3%** (95.7, 97.1, 96.0) | 0.84 | 0.94 | 3.0 px |
| only the boxes | 1e-3 | **94.1%** (94.3, 94.9, 93.0) | 0.83 | 0.85 | 3.0 px |
| everything | 1e-3 | **66.6%** | 0.75 | 0.73 | 4.3 px |

(The overlap is measured on the test images, the slope and the edges on the 600 images of test 2. In the first line, slope and edges come from the trainings with 1e-3.)

- Dropout only in front of the rest: 96.3%, as expected (95 to 98.5%). Only in front of the boxes: 94.1%, and I had expected 60 to 75%. It costs more there than in front of the rest, but only 2 points more, and by far not everything. So "the dropout only hurts because of the boxes" is wrong.
- Each half alone costs 2 to 5 points, both together 32. Neither of them explains the loss alone.
- Dropout in front of the certainties and the categories makes the *boxes* worse, too, although they don't get any dropout themselves: the edges are off by 3.0 px instead of 1.7. All outputs share the dense layer and the convolutions in front of it.
- *Noticed afterwards, not tested:* in the squared error of the edges, the two halves nearly add up. Without dropout it is 3 px², each half adds about 6, and both together add 16. An image only counts as correct if every one of its boxes fits well enough, so the last few pixels cost far more images than the first ones. That would explain why both together look so much worse than the sum.
- With dropout only in front of the boxes, their numbers wobble almost as much as with dropout everywhere (4.1 against 4.4 px), but they are pulled to the average much less (0.85 against 0.73). So the wobble alone doesn't decide how strong the pull is.

**Test 2, now also three trainings with 10 and 25%,** all with 1e-3: the slope of the size is 0.93 (0.93, 0.93, 0.93) with 10% and 0.87 (0.87, 0.87, 0.87) with 25%, the edges are off by 2.4 and 3.2 px. So 0, 10, 25 and 50% give 0.99, 0.93, 0.87 and 0.73.

**Test 4, is it the limit? Proposed by the session that reviews the videos, written on December 27, 2026, 4:16 AM, before anybody looked.** The four networks of test 3, three trainings each, nothing trained again. A box counts as found from an overlap of 0.5 on. Now the same finished answers are counted with 0.3, 0.4, 0.5, 0.6 and 0.7. The certainty from which an answer counts and the way doubles get removed stay the same for all limits, so only the limit changes. If the jump from 2 and 5 points to 32 only comes from the limit, both together look much less special with another one.
*The review session expects:* with 0.7, each half alone drops below 85%, and with 0.3, dropout everywhere gets above 80%. If it stays below 75% there, the limit isn't the main reason. *I expect* the same for 0.7, but only 72 to 82% for dropout everywhere with 0.3, because some of its mistakes are second answers for the same shape, and no limit takes those away.

**Test 4, result (December 27, 2026, 4:22 AM): the limit is only part of it, second answers are the other part.** Share of the images that are completely correct, 3,000 test images, three trainings each:

| 50% dropout in front of | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 |
|---|---:|---:|---:|---:|---:|
| nothing | 99.1% | 98.9% | **98.6%** | 98.1% | 96.2% |
| only the certainties and the categories | 98.6% | 98.1% | **96.3%** | 89.7% | 71.2% |
| only the boxes | 97.1% | 96.5% | **94.1%** | 85.6% | 65.4% |
| everything | 78.3% | 76.2% | **66.6%** | 49.5% | 30.5% |

- With 0.7, both halves drop below 85%, as expected. With 0.3, dropout everywhere gets 78.3% (79.2, 77.7, 78.0): less than the 80% the review session expected, inside my 72 to 82%, and above the 75% that would have refuted the limit as the main reason.
- With 0.7, the halves cost 25 and 31 points and both together 66, so close to their sum. With 0.5, they cost 2 and 5, and both together 32. So how special both together look does depend on the limit.
- What is left with 0.3: in 19.3% of the images, dropout everywhere gives a second answer for the same shape (0.2% without dropout, 0.3 and 1.5% with half of it). No limit for the shapes takes those away.
- *Noticed afterwards, not predicted:* the second answers have the same reason. A double is removed when it overlaps the more certain answer by more than 0.5. If both boxes are too far off, they don't overlap each other enough, and both stay. With 0.3 for both, for the shapes and for removing doubles, dropout everywhere gets 96.3% (95.9, 97.2, 96.0), only the boxes 98.5%, only the rest 98.8%, and without dropout it is 99.2%. The 32 points become 3.
  So nearly every mistake is a box that is roughly in the correct place, but not precise enough. The categories and the number of shapes are hardly touched.

**The same for the networks of 129 (not predicted):**

| | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 |
|---|---:|---:|---:|---:|---:|
| 4,096 units, 50% dropout, as in the paper | 97.8% | 97.5% | **96.1%** | 91.4% | 78.7% |
| 4,096 units, no dropout | 98.8% | 98.7% | **98.2%** | 96.9% | 91.8% |
| 1,024 units, 10% dropout, 1e-3 | 97.9% | 97.7% | **96.9%** | 93.7% | 82.0% |
| 1,024 units, 25% dropout, 1e-3 | 95.7% | 95.1% | **92.6%** | 83.5% | 60.9% |
| 10,000 images, 4,096 units, 50% dropout | 89.6% | 82.6% | **67.3%** | 47.9% | 30.9% |
| 10,000 images, 4,096 units, no dropout | 81.9% | 75.2% | **60.7%** | 41.1% | 25.2% |

- The dropout of the paper costs 2 points with the usual limit, but 13 with 0.7. So "it only costs 2 points" is only true for boxes that may be off by a lot.
- With 10,000 images, dropout helps with every limit, by 6 to 8 points. That answer doesn't depend on it.

**Test 5, how strong is the pull with 256 units? By the video session, which wrote down its expectation at 4:17 AM on December 27, 2026, before it measured.** The wobble of a sum gets smaller with more units. If the pull only depends on that, the slope is 1 / (1 + c * p / (1 - p) / units), with p as the share that dropout switches off. With c from a single network (1,024 units, 50%: 0.73), it gives 0.89 for 25%, 0.96 for 10% and 0.92 for 4,096 units. Those three were known (0.87, 0.93, 0.90). For 256 units with 50% dropout it predicts 0.40, expected were 0.33 to 0.50, refuted above 0.60.
*Result:* 0.34 and 0.34 in the first two trainings, 0.98 without dropout. So the prediction holds, at its lower end. It does not explain test 3, where the boxes wobble the same and are pulled less.
*The same directly in pixels,* three trainings each, the more confident box of the cell: when a shape is 10 px larger, its box gets 3.3, 7.8 and 9.0 px larger with 256, 1,024 and 4,096 units and 50% dropout, and 9.7 to 9.9 px without dropout.
*Checked on 15,045 shapes in the 3,000 test images:* 3.3, 7.8 and 9.1 px, the same. One thing comes on top of the pull: the two boxes of a cell differ in size, and the network is mostly more confident in the wrong one when the shape is small.

| 50% dropout | Shape is 10 px larger, one box of the cell gets larger by | Smallest fifth (31 px): average of both boxes | the more confident one | it is the better one, small shapes | large shapes |
|---|---:|---:|---:|---:|---:|
| 256 units | 3.0 px | 42 px | 51 px | 10% | 100% |
| 1,024 units | 7.4 px | 35 px | 38 px | 28% | 89% |
| 4,096 units | 9.0 px | 33 px | 33 px | 56% | 62% |

So the pull is there in every single box. But small shapes get boxes that are even larger than the pull alone makes them.

**Test 1, the curve (December 27, 2026, 4:55 AM), confirmed.** 1,024 units, three trainings each:

| Dropout | With 1e-3 | With its own best rate |
|---|---:|---:|
| 0% | 98.5% (98.4, 98.6, 98.4) | 98.6% (98.5, 98.7, 98.7), 3e-4 |
| 10% | 96.9% (97.3, 97.2, 96.1) | 98.0% (98.1, 98.1, 97.8), 3e-3 |
| 25% | 92.6% (92.7, 92.6, 92.4) | 92.6% (92.9, 92.1, 92.9), 3e-3 |
| 50% | 66.6% (67.4, 66.1, 66.3) | the same, 1e-3 |

- 10% lands inside 96.5 to 98% and 25% inside 90 to 94% with both rates, and the own rate changes them by at most 1.1 points. That is less than the three trainings with 10% differ (1.2), so a curve may show all four points with 1e-3.
- The loss grows much faster than the dropout: 10% costs 1 to 2 points, 25% costs 6, 50% costs 32. Test 4 shows why, the limit makes a jump out of a gradual loss.
- The pull hardly depends on the rate either: 0.94 with 10% and 0.87 with 25% at 3e-3, against 0.93 and 0.87.

**Result:** all five tests are done. Dropout makes the numbers of the boxes wobble, the network answers with boxes that are pulled towards a medium size, and the fewer units there are, the stronger it gets. Dropout in front of only some of the outputs costs little (2 and 5 points), in front of all of them 32, because then many boxes fall below the limit of 0.5, and doubles don't get removed anymore.

## 135. Does DETR need two matrices for the key and the value?

**Written:** December 26, 2026, before the trainings below started, asked by the session that reviews the videos, because of a question from the project's owner: what is the difference between the key and the value, if both are only a learned matrix times the cell?

**Test.** DETR with 20 questions, a loss after every layer, one to five shapes, 100,000 images, 15,000 steps (*detrA_20*). In the cross-attention of all three layers, key and value come from one shared matrix instead of two. Everything else is the same, also the matrix after the attention and the self-attention. It starts with the same random numbers. 1e-3 with three trainings, 3e-4 and 2e-3 with seed 1, and the best rate gets three. Also the normal network with 2e-3, which was never tried.
Known, normal, 1e-3: 95.5% of the images completely correct (96.0, 94.3, 96.2), on separate images 94.8%.

**Prediction:** the reviewing session: less than 2 points worse, more than 5 would refute that. Mine: within 1.5 points, in either direction. The matrix after the attention can pick out whatever the answer needs, so the two matrices are a freedom, not a must. **Refuted if** it is more than 3 points worse with its best rate.

**Result (December 27, 2026): one shared matrix is just as good.** Images completely correct, with one to five shapes:

| Key and value | Learning rate | Test images | Separate images | Learned numbers |
|---|---:|---:|---:|---:|
| Two matrices (normal) | 1e-3 | 95.5% (96.0, 94.3, 96.2) | 94.8% | 849,848 |
| One shared matrix | 1e-3 | 95.4% (96.3, 95.2, 94.5) | 95.3% | 800,312 |

- Confirmed: 0.1 points of difference, less than between two trainings of the same network. The shared matrix has 49,536 fewer learned numbers.
- The best rate of the shared matrix is 1e-3 (3e-4: 90.5% on the separate images, 2e-3: 92.0%, one training each).
- The normal network with 2e-3: 95.8% on the test images and 95.3% on the separate ones, one training, the same as seed 1 with 1e-3 (95.3%). So it got two more trainings, too: 93.2% on the test images (95.8, 90.3, 93.5) and 92.5% on the separate ones (95.3, 89.7, 92.4). So 1e-3 stays, and the table is final. The first training alone would have called both rates level.
- What it says: this task doesn't need two matrices. What it doesn't say: that the key and the value do the same thing. They still get used differently, and the matrix after the attention can still pick out of the shared vector what the answer needs. It's only tested with this small network, with up to five shapes.

**How one vector does both jobs (December 27, 2026, test by the video session, checked again with a second way of filling the gap).** For every head, the 32 numbers get turned so that the first directions are the ones the queries read the most. Then 8 of the 32 get taken out of the value only, in all three layers, and set to the average of what the queries normally get. 1,500 separate images, completely correct, three trainings:

| Taken out of the value | Completely correct |
|---|---:|
| Nothing | 96.0% (96.9, 96.1, 95.2) |
| The 8 least read | 92.7% (92.5, 92.0, 93.6) |
| 8 random ones | 7.1% (8.3, 8.7, 4.3) |
| The 8 most read | 0.1% (0.1, 0.3, 0.0) |

So the numbers that the queries read to find a cell are the same ones that the value needs the most. There aren't two separate parts. My reason above, that the matrix after the attention picks out the other part, is not what happens here. It's the trained network with a part taken out, so it shows what it uses, not what it would need if it were trained that way.

## 136. Do dense layers and DETR without self-attention lose because of more shapes, or because the shapes are smaller?

**Written:** December 27, 2026, before the trainings below started. The question comes from the project's owner, about the transformer video.

**Measured on the finished networks first (three trainings each):**

*Dense layers against DETR, one to five shapes.* The size is not the reason. The shapes are drawn from the same 20 to 90 px, however many there are: on average 52.7 px with one shape in the image and 52.0 px with five (12,000 new images). Shapes that are missed or get the wrong category:

| Size | Dense layers, one shape | five shapes | DETR, one shape | five shapes |
|---|---:|---:|---:|---:|
| 20 to 35 px | 0.1% | 19.8% | 0.1% | 11.3% |
| 35 to 50 px | 0.3% | 13.5% | 0.0% | 5.2% |
| 50 to 65 px | 0.5% | 8.0% | 0.1% | 1.6% |
| 65 to 90 px | 0.3% | 5.2% | 0.2% | 0.5% |

So with one shape, both get even the smallest ones. With five, the dense layers lose shapes of every size, also the largest. The small ones suffer the most in both networks.

*DETR with and without self-attention.* There the size does change: the images with up to five shapes have 20 to 90 px, the ones with up to 10, 30 and 100 have 12 to 20 px. In images with exactly five shapes, 86.8% are completely correct with self-attention and 83.1% without it when the shapes are large, but 95.1 and 74.0% when they are small. So the step from 4 to 18 points between "up to five" and "up to 10" can't come from the number of shapes alone.
Within the small shapes, where the size is always the same, the distance also grows with the number: 2 points with one shape, 21 with five, 31 with ten (6,000 new images).

**Test.** The two steps apart from each other: up to five shapes with 12 to 20 px, up to five with 24 to 40 px, and up to 10 with 24 to 40 px. Everything else as with up to 10 shapes before: 20 questions, 100,000 images, 15,000 steps, 1e-3, a center at most 6 px off, with and without self-attention, three trainings each.
**Known:** up to 10 shapes with 12 to 20 px, 88.0 and 69.9%, so 18 points.

**Prediction,** the distance between with and without, all test images: 5 to 12 points for up to five small shapes, 10 to 18 for up to 10 large ones, and 2 to 6 for up to five large ones. So both matter, and the number more than the size.
**Refuted if** up to five small shapes have a distance of 15 points or more. Then it's mostly the size.

**Added before any result, asked by the video session:** its explanation in the video is that without self-attention, shapes get lost when two of them share a question. That happens for 6.5 and 9.8% of the shapes with up to five large ones (with and without self-attention), and for 23.1 and 23.4% with up to 10 small ones. So the sharing should predict the result: if small shapes share their questions as rarely as large ones do, the distance should stay small. If the distance is large although hardly any of them share, the explanation isn't enough. The share of shared questions gets counted in the new networks, too.

**Learning rates, added before any result, asked by the video session and the session that reviews the videos:** 1e-3 is the best rate for up to 10 small shapes, but nobody knows that for the three new sets. So each version also gets 3e-4 and 3e-3 with seed 1, and the separate images decide. If another rate wins or is within 3 points, it gets three trainings, too.

**Up to five small shapes, 12 to 20 px (December 27, 2026, 9:20 AM),** 1e-3, three trainings each, 1,000 test images:

| Completely correct | With self-attention | Without | Distance |
|---|---:|---:|---:|
| Up to 5 shapes, 20 to 90 px (known, a center within 8 px) | 95.5% | 93.3% | 2 |
| Up to 5 shapes, 12 to 20 px (within 6 px) | **94.6%** (94.6, 94.0, 95.3) | **85.5%** (88.1, 83.4, 85.1) | **9** |
| Up to 10 shapes, 12 to 20 px (known) | 88.0% | 69.9% | 18 |

- 9 points, inside my 5 to 12. So the step from 2 to 18 comes from both: the shapes get smaller, and there are more of them.
- On 3,000 new images, by the number of shapes from 1 to 5: with self-attention 99.9, 98.7, 97.0, 93.6 and 81.6%, without 98.4, 94.1, 84.8, 76.4 and 62.1%.
- *The finer score:* the found centers are 0.41 px off with self-attention and 0.28 px without. If a center has to be within 1 px, the version without it is even ahead (75.1 against 78.5%). Within 2 px it is 90.1 against 84.0%.
- *The shared questions,* counted by the video session (300 images, the first two trainings of each): 26 and 19% of the shapes share a question with self-attention, 12 and 16% without. Of those, 5 and 5% are missed with it, 15 and 19% without. With large shapes, sharing cost about 11% in both. So small shapes don't share more often than large ones by much, but sharing costs three times as much without self-attention.
- *Not final:* 3e-4 and 3e-3 are running for both.

**Up to 10 larger shapes, 24 to 40 px (December 27, 2026, 10:21 AM),** 1e-3, three trainings each, 1,000 test images: with self-attention **93.3%** (93.9, 93.6, 92.3), without **84.4%** (84.7, 87.0, 81.5). A distance of 9 points; I expected 10 to 18.

| Distance between with and without | 24 to 40 px | 12 to 20 px |
|---|---:|---:|
| Up to 5 shapes | running | 9 |
| Up to 10 shapes | 9 | 18 |

- With up to 10 shapes, the smaller size doubles the distance. With 12 to 20 px, twice as many shapes double it, too. How much the number does with 24 to 40 px is open until up to five is finished. The 2 points for up to five shapes above are with 20 to 90 px, so they don't belong into this table.
- On 3,000 new images with exactly 5 and 10 shapes: with self-attention 98.1 and 74.4%, without 89.2 and 59.0%.
- *The finer score:* the found centers are 0.25 px off with self-attention and 0.21 px without. If a center has to be within 1 px, it is 76.6 against 74.1%, within 2 px 87.2 against 81.7%.
- *Not final:* 3e-4 and 3e-3 are running for both.

**Up to five larger shapes, 24 to 40 px (December 27, 2026, 1:11 PM),** 1e-3, three trainings each: with self-attention **97.4%** (97.8, 97.8, 96.5), without **92.1%** (92.8, 91.5, 91.9). 5 points, inside my 2 to 6. With that, all four fields have the same settings:

| Completely correct, with / without self-attention | 24 to 40 px | 12 to 20 px |
|---|---:|---:|
| Up to 5 shapes | 97.4 / 92.1%, distance **5** | 94.6 / 85.5%, distance **9** |
| Up to 10 shapes | 93.3 / 84.4%, distance **9** | 88.0 / 69.9%, distance **18** |

- So the size and the number do about the same: shapes half as large nearly double the distance, and twice as many shapes do, too. Both together make it more than three times as large. *"The number more than the size"* is not what happens. "Refuted if up to five small shapes have a distance of 15 points or more" doesn't happen either.
- On 3,000 new images with exactly five shapes of 24 to 40 px: 91.0 with and 81.3% without self-attention.
- *The finer score:* the found centers are 0.35 px off with self-attention and 0.24 px without. If a center has to be within 1 px, the version without it is ahead (77.7 against 84.9%), within 2 px they are level (91.2 and 90.4%).
- *The other rates,* one training each so far, on the separate images, with / without self-attention: up to five larger 3e-4 97.4 / 86.7, 3e-3 98.5 / 90.7%. Up to ten larger 3e-4 88.5 / 76.4, 3e-3 94.2 / 84.6%. Up to five small 3e-4 93.7 / 84.5, 3e-3 97.5 / 85.7%. 3e-3 is within 3 points or ahead everywhere, so it gets three trainings in all three sets, and 1e-2 one training in the two where it is ahead with self-attention.

**Result:** open.

## 137. Where does one matrix for key and value fall apart?

**Written:** December 27, 2026, before the trainings below started. The question comes from the project's owner after 135, where one shared matrix for key and value was as good as two (95.4 and 95.5% of the images completely correct). There, every head has 32 numbers, and one half of them can be used for finding a cell and the other for what the cell says.

**Test.** The query, the key and the value get shorter: 128 numbers as before, then 64, 32, 16, 8 and 4, always shared by four heads, so 32 down to 1 per head. Once with a matrix each, once with one shared matrix for key and value. Only in the attention to the cells, in all three layers. The matrix after it goes back to 128 numbers. Everything else as in 135: one to five shapes, 100,000 images, 15,000 steps, a loss after every layer.
First 32, 8 and 4 with seed 1 and 1e-3. Where the two drift apart, the sizes around that follow, then own learning rates and three trainings for every number that is used.
With 128 numbers, the new code starts and calculates exactly like the normal attention (checked). It saves few parameters: 849,848 with 128 numbers and two matrices, 658,268 with 4.

**Prediction** of the video session: level (within 3 points) from 128 to 32, with one matrix at least 10 points behind at 8, two matrices above 90% at 16. Refuted if both stay within 3 points down to 4.
**Mine:** the same down to 32. At 8, one matrix is 5 to 25 points behind, and two matrices still get 85 to 94%. At 4, where every head has a single number, both are below 90% and one matrix is at least 10 points behind: the same number then has to say how well a cell fits and what is in it.

**Added before any result, asked by the project's owner:** two matrices with 8 numbers each have twice as many weights for key and value as one matrix with 8. So one matrix also has to be compared at the same size: one with 16 numbers against two with 8, one with 64 against two with 32, and one with 8 against two with 4.

| Weights for key and value, per layer | Two matrices | One matrix |
|---|---:|---:|
| 2,064 | 8 numbers each | 16 numbers |
| 8,256 | 32 numbers each | 64 numbers |

(The query has to be as long as the key, so its matrix and the one after the attention grow, too. In the whole network that is 670,616 against 664,448 parameters for 16 and 8.)
*I expect no difference at the same size,* less than 3 points everywhere. One matrix with twice as many numbers can do everything that two can: half of the numbers find the cell, the other half say what is in it, and the query is zero there. Refuted if two matrices are 5 points ahead at the same size.

**Has somebody done it before?** Partly. Kayyam, Gopal and Lewis, "Do Transformers Need Three Projections? Systematic Study of QKV Variants" (ICML 2026, arXiv 2606.04032), found by the video session, compare three matrices with one shared one for key and value. By their abstract, it is on par on synthetic tasks and small image sets, and in a language model it halves the memory for the stored keys and values with 3.1% worse perplexity. We haven't found a test there of how short the vectors can get before one matrix isn't enough.
**For the final numbers:** where the two versions drift apart, both get their own learning rate and three trainings, at that size and the next larger one.

**The first six (December 27, 2026, 9:05 AM), one training each, 1e-3,** 3,000 test images, one to five shapes:

| Numbers per vector (per head) | Two matrices: completely correct | overlap of the boxes | One matrix: completely correct | overlap |
|---:|---:|---:|---:|---:|
| 128 (32), three trainings (135) | 95.5% | | 95.4% | |
| 32 (8) | 96.3% | 0.89 | 94.9% | 0.88 |
| 8 (2) | 93.1% | 0.85 | 89.0% | 0.80 |
| 4 (1) | 38.1% | 0.63 | 48.7% | 0.58 |

- Down to 32, level as expected. At 8, one matrix is 4 points behind (I expected 5 to 25, the video session at least 10), in images with five shapes 81 against 68%.
- At 4, both break, and one matrix isn't behind but ahead. That refutes both of our guesses for this size, as far as one training can. Most mistakes there are the category (69 and 78% correct), the centers are still found (92 and 91%).
- 16 and 64 are running, then two more trainings and two more learning rates for 4, 8 and 16.

**16 and 64, and the comparison at the same size (December 27, 2026, 10:20 AM), one training each, 1e-3:**

| Numbers per vector | Two matrices | overlap | One matrix | overlap |
|---:|---:|---:|---:|---:|
| 128, three trainings | 95.5% | 0.89 | 95.4% | 0.89 |
| 64 | 95.3% | 0.90 | 95.9% | 0.88 |
| 32 | 96.3% | 0.89 | 94.9% | 0.88 |
| 16 | 95.0% | 0.89 | 92.8% | 0.85 |
| 8 | 93.1% | 0.85 | 89.0% | 0.80 |
| 4 | 38.1% | 0.63 | 48.7% | 0.58 |

| Weights for key and value, per layer | Two matrices | One matrix, twice as many numbers |
|---:|---:|---:|
| 8,256 | 32 numbers: 96.3% | 64 numbers: 95.9% |
| 2,064 | 8 numbers: 93.1% | 16 numbers: 92.8% |
| 1,032 | 4 numbers: 38.1% | 8 numbers: **89.0%** |

- At the same size, two matrices are never ahead by more than 0.4 points, so "refuted if two matrices are 5 points ahead" doesn't happen. But my "less than 3 points everywhere" is wrong for the smallest size: there, one matrix with 8 numbers is 51 points ahead of two with 4. So if there are only a few weights, one longer shared vector is better than two short ones.
- *The finer score* says a bit more: from 64 down, the overlap with one matrix is always lower, by 0.01 to 0.05. With 128 numbers it is the same. At the same size, two with 32 numbers have 0.893 and one with 64 has 0.879, two with 8 have 0.850 and one with 16 has 0.848. So "about level, and far apart only at the smallest size" is as much as these single trainings show.
- *Not final:* two more trainings for 4, 8 and 16 are running, then 3e-4 and 2e-3.

**More trainings and other learning rates, in between (December 27, 2026, 1:05 PM),** completely correct on the test images (separate images), n is the number of trainings:

| Numbers | Two matrices, 1e-3 | 2e-3 | One matrix, 1e-3 | 2e-3 |
|---:|---|---|---|---|
| 64 | **95.1%** (95.3), n=3 | | **95.5%** (95.1), n=3 | |
| 32 | **96.3%** (96.0), n=3 | | **94.6%** (94.3), n=3 | |
| 16 | 95.3% (95.2), n=2 | 94.9% (94.0), n=1 | 92.9% (91.9), n=2 | 95.4% (95.1), n=1 |
| 8 | 90.8% (90.4), n=3 | 91.0% (91.1), n=1 | 86.3% (85.2), n=3 | 79.9% (78.5), n=1 |
| 4 | 44.1% (43.1), n=2 | 34.5% (33.3), n=1 | 52.9% (50.4), n=2 | 54.3% (52.5), n=1 |

- 3e-4 is clearly worse for 4, 8 and 16, with both.
- At 8 numbers, one matrix is 4.5 points behind at 1e-3: 89.0, 87.3 and 82.6 against 93.1, 86.9 and 92.4%. They overlap by one training. With two trainings each it had looked like 2 points.
- At 16, one matrix is only level with its own learning rate (2e-3, one training so far).
- *Same size:* two with 32 numbers 96.3% (overlap 0.896), one with 64 95.5% (0.885). Two with 8 90.8%, one with 16 92.9% or more. Two with 4 44.1%, one with 8 86.3%.
- Still to come: 2e-3 with three trainings for 4, 8 and 16, 4e-3 with one, and 2e-3 for 32 and 64.

**Three trainings with both rates (December 27, 2026, 2:53 PM),** completely correct on the test images (separate images), overlap of the boxes:

| Numbers | Two matrices, 1e-3 | 2e-3 | One matrix, 1e-3 | 2e-3 |
|---:|---|---|---|---|
| 16 | **95.2%** (95.1), 0.89 | 94.5% (93.7) | 93.4% (92.7), 0.86 | **93.6%** (93.1), 0.86 |
| 8 | **90.8%** (90.4), 0.84 | 90.7% (89.9) | **86.3%** (85.2), 0.79 | 80.2% (79.2) |
| 4 | **52.9%** (51.8), 0.63 | 43.3% (42.6) | **43.2%** (42.0), 0.61 | 32.0% (31.1) |

- The higher rate is not better: level at 16, level or worse at 8 and 4. That one matrix with 16 numbers looked level with two at 2e-3 (95.4%) was one lucky training, the others got 89.9 and 95.6%.
- So with the best rate for each: 16 is 95.2 against 93.6%, 8 is 90.8 against 86.3%, 32 is 96.3 against 94.6%, 64 and 128 are level. At 4, single trainings go from 24 to 71%, so nobody can say which one is ahead.
- *At the same size:* two with 32 against one with 64 96.3 and 95.5%, two with 8 against one with 16 90.8 and 93.6%, two with 4 against one with 8 52.9 and 86.3%.
- 4e-3 is only needed for 16 now, and 2e-3 for 32 and 64, one training each. Both are still to come.

**Result:** open.

## 138. Do our conclusions about DETR still hold after sixteen times the training?

**Written:** December 27, 2026, before the trainings below started. The question comes from the project's owner: if it gets so much better with sixteen times the training, do all of the comparisons need trainings that long?

**What is known,** images completely correct, three trainings each, own best rate if nothing else is said (normal is 15,000 steps):

| Comparison | Normal | 4 times | 16 times |
|---|---:|---:|---:|
| Dense layers / DETR, images with five shapes | 65 / 84% | 65 / 92% | 69 / 94% |
| With / without self-attention, up to 5 shapes | 95.5 / 93.3% | | |
| up to 10 | 88 / 70% | 94 / 76% | |
| up to 30 | 84 / 59% | | |
| up to 100 | 59 / 55% | 92 / 80% | 95.6% (1e-3) / missing |
| 20 / 100 questions, without self-attention, up to 10 | 70 / 78% | | |

**The weakest point** is up to 100 shapes. With self-attention, there is hardly any room left at 95.6%. If the version without it keeps improving, it could catch up, and self-attention would only make the training faster.

**Test, in this order:** up to 100 shapes without self-attention, 240,000 steps, 3e-3 (the best rate with 60,000) and 1e-3. Up to 10 shapes with and without, 240,000 steps, 3e-4 (the best there) and 1e-4. Then 60,000 steps for 20 and 100 questions and for up to 30 shapes. One training each first, repeats where the distance changes by more than 5 points or a conclusion depends on it.

**Prediction.** Up to 100 shapes without self-attention: 84 to 91%, so still at least 5 points behind. Up to 10: 95 to 97.5% with it, 78 to 86% without.
**Refuted if** the version without self-attention gets within 3 points of the one with it in either of them. Then the video may only say that self-attention makes the training faster.

**Result:** open.

## 139. Do the first YOLO's ideas make more of a difference when the boxes have to fit better, and on real photos?

**Written:** December 27, 2026. Two questions from the project's owner after watching the video about our small copy of the first YOLO: would the mean overlap (IoU) show differences that "completely correct" hides, and would a harder dataset show them?

**The overlap, measured on the finished networks of 129** (3,000 test images, 100,000 training images, three trainings each, own best rate; choosing the rate by the overlap on separate images gives the same rates, one box and 1,024 units are level between two). The mean overlap is over all shapes, a missed one counts as 0. The other columns are completely correct images, if a box has to overlap by at least this much:

| Version (4,096 units, 50% dropout, if nothing else is said) | Mean overlap | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| No weights in the error | 79.2 | 89% | 76% | 52% | 28% | 10% |
| No square root | 84.8 | 94% | 88% | 71% | 43% | 17% |
| All of the paper's choices | 85.4 | 96% | 91% | 79% | 50% | 18% |
| Cross-entropy | 85.9 | 96% | 92% | 80% | 53% | 20% |
| One box per cell | 87.5 | 98% | 96% | 88% | 62% | 22% |
| The box counts 20 times instead of 5 | 87.8 | 98% | 96% | 89% | 64% | 24% |
| No dropout | 89.6 | 98% | 97% | 92% | 74% | 33% |
| 1,024 units, no dropout | 92.8 | 99% | 98% | 96% | 88% | 52% |
| A convolution at the end, no dense layers | 92.7 | 98% | 97% | 95% | 83% | 50% |
| Best version (one box, convolution, cross-entropy) | **93.7** | 98% | 98% | 97% | 92% | 57% |

- So yes. With the usual limit of 0.5, everything except the first two is between 96 and 99%. With 0.8, it goes from 50% as in the paper to 92% in the best version.
- For the convolution, one of the three trainings is different: 72, 7 and 71% with 0.9. In that one, the overlap on the separate images fell from 91 to 88% in the last fifth of the training. The other two stayed at 95. Not explained.
- This was measured after the question, there was no expectation before.

**Test on real photos:** PASCAL VOC, starting from ImageNet, 15,000 steps, 4,096 units if nothing else is said: a convolution at the end, one box, cross-entropy, no weights, no square root, the best version, and 256 and 1,024 units with and without dropout. The rates are chosen by the mAP on the first 1,000 test photos, three trainings each, scored on the other 3,952: mAP with an overlap of 0.5, the average from 0.5 to 0.95 as in COCO, and the mean overlap of the boxes that are found.
**Known** (129, not final): 56.9 mAP as in the paper, 60.1 without dropout.

**The video session expects** larger differences than with the shapes, above all for the convolution.
**I expect** (mAP at 0.5): the convolution 1 to 5 points ahead of the paper's version, one box within 2, cross-entropy within 3, the best version 2 to 7 ahead, no weights 3 to 8 behind, no square root less than 2 behind. With 50% dropout, 1,024 units 2 to 6 behind and 256 units 10 to 25 behind. Without dropout, 1,024 units level with 4,096 (within 2).
**Refuted if** the convolution isn't ahead at all. Then the step that helped the most with the shapes doesn't carry over to real photos.

**Result:** open: real photos.

## 140. How do you find wrong labels in your own data?

**Written:** December 27, 2026, before any of these trainings. For a new video, the questions come from the sessions for the videos and the Shorts. Known: with random mistakes, the network averages them out (labels 10 px off, the network 0.5 px, 1.5 million images), a shift that is always the same is learned completely (8.0 px, the network 7.98 px, 0.11 px away from its labels). Finding such a shift was explained in a published video, but never tested.

**1. How many careful new labels does it take to find a shift?** Only calculated so far, with normally distributed random mistakes of 8 px in x and new labels that are 1 px off, a t-test at 5%, found in at least 95% of the cases: a shift of 8, 4, 2 and 1 px needs about 15, 60, 250 and 900 new labels, if they are compared with the old ones. Compared with a network that is only 0.5 px off, it would be 3, 4, 8 and 20.
*Test:* 10,000 images with mistakes of 8 px in x and in y, plus a shift of 0, 1, 2, 4 or 8 px. Training stopped at the best epoch on images whose labels are equally wrong, own learning rate, three trainings each. The prediction for each of the new test images gets saved, and the number of labels is calculated from them.
*The video session expects* about 300 against the old labels and 10 against the predictions at 2 px. Refuted if the network needs more than a third of the labels, or passes on less than 90% of the shift.
*I expect* the same order, 200 to 300 and 8 to 30, and that the network passes on at least 95%. But I expect a catch: each network has a small error of its own in one direction (0.1 to 0.5 px), and many new labels find that, too, even without any shift. So shifts below about 0.5 px can't be told apart from it.

**2. Does the network show which labels are wrong?** Wrong shape categories, 5, 10, 20 and 40%, with 10,000 and 100,000 images: the loss of every training image, 30 times per training. Of as many images as there are wrong labels, those with the highest loss: how many of them are really wrong?
*Both sessions expect* that this only works before the network learns the wrong labels by heart.
*I expect* with 10,000 images and 20% wrong labels 60 to 85% at the best moment and less than 40% at the end, with 100,000 images more than 95% at the best moment and still more than 90% at the end.

**3. When to stop, if the labels for checking are wrong, too?** If 40% of them are randomly wrong, the measured accuracy is 20% plus 0.4 times the true one. So its highest point has to be in the same place, it is only harder to see. *Test:* 10,000 training images with 40% wrong labels, checked on 1,000 and on 10,000 images with 40% wrong labels.
*I expect* that stopping by the wrong labels costs less than 3 points against stopping by the correct ones with 1,000 images, and less than 1 point with 10,000.

**Result:** open.

## 141. How does the small network tell a triangle from a rectangle?

**Written:** December 27, 2026, 10:43 AM, for a Short the project's owner asked for. Their question: what does a triangle look like for the network, is it the points that make it a triangle, and is there some calculation with the circumference?
The three networks with 98,000 parameters from the video "My Neural Network Thinks This Circle Is a Triangle" (`coord_avg_l1_s1` to `s3`). Every cell of the last layer votes for a shape, and the answer is the average of all votes.

**What I saw this morning, before any prediction** (20 to 40 shapes per step, so these are only observations): cutting the tips off a triangle mostly gives a rectangle. A square that is pushed into a sharp rhombus mostly becomes a triangle. Four shapes with the same area and the same circumference get different answers. The score for triangle minus the score for circle alone puts 95 to 97% of new shapes into the correct category, with the rectangles in the middle.
**My mistake there:** I took the window of a cell for 46 px. It is 31 px, and its middle is 7.5 px further up and to the left than I had assumed (noticed by the session for the Shorts, checked again). So everything I had sorted by what a cell sees has to be measured again.

**Test.** All three networks, 100 new shapes per step with new sizes, places, angles and colors, and new windows of 31 px.

**Prediction,** in each of the three networks:
1. *Cut tips:* whole triangles are at least 99% triangles. With 40% of half a side cut off at every tip, at least 75% are rectangles.
2. *The same window:* if a cell sees exactly the same straight side in a triangle and in a rectangle, the votes differ by less than 5 on average, and the strongest one is triangle in both.
3. *Corners:* a tip below 60 degrees in the window votes for triangle, at least three times as strongly as a corner of a rectangle does. A corner of a rectangle votes for rectangle the most.
4. *Rhombus:* with an angle of 60 degrees at least 95% rectangles, with 20 degrees at least 65% triangles.
5. *A new shape, a square with one corner pulled out* until its angle is 30 degrees: at least 50% triangles.
6. *Another new one, a circle with one tip that gets sharper, like a drop:* if it is really one scale with the rectangle in the middle, the drop has to pass through rectangle, although it has nothing of one. At some angle, at least 50% are rectangles.
7. *One number:* triangle minus circle alone gets at least 93% of 900 new normal shapes correct.

**Refuted:** the idea of one scale, if the drop never gets above 25% rectangles. "It goes by the tips", if 1 or 4 fails in two of the three networks.

**Added at 10:50 AM, after the first results and before this one:** a sharp rhombus is also a thin shape, and it is already known that thin lines count as triangles for these networks. So a control: a long rectangle with the same area and the same circumference as each rhombus, with four corners of 90 degrees and no tip. If it turns into a triangle as well, then being thin is enough, and the tips of the rhombus prove nothing. *I expect* at 20 degrees (a rectangle about 10 times as long as wide) at least 50% triangles.

**Result (December 27, 2026, 10:49 AM),** 100 new shapes per step, the three networks one after the other:

| | Networks 1 / 2 / 3 | Expected | |
|---|---|---|---|
| 1. Whole triangles are triangles | 100 / 100 / 100% | at least 99% | yes |
| 40% of half a side cut off at every tip: rectangles | 94 / 94 / 91% | at least 75% | yes |
| 2. The same window in both, difference of the votes | 4.8 / 5.4 / 4.9 | below 5 | just missed in one |
| triangle is the strongest vote in both | 67 / 74 / 67% of 919 pairs | always | **no** |
| 3. A tip below 60 degrees: votes for triangle | +37 to +48 | three times a corner of a rectangle (+3 to +5) | yes |
| A corner of a rectangle: votes for rectangle | +13 / +11 / +15 | the strongest | yes |
| 4. Rhombus with 60 degrees: rectangles | 99 / 100 / 100% | at least 95% | yes |
| Rhombus with 20 degrees: triangles | 96 / 94 / 100% | at least 65% | yes |
| 5. A square with one corner pulled out to 30 degrees: triangles | 25 / 42 / 40% | at least 50% | **no** |
| 6. The drop, the most rectangles at any angle | 59 / 46 / 53% | at least 50% | not in one |
| 7. Only triangle minus circle | 95.2 / 95.2 / 96.7% | at least 93% | yes |

**The control** (triangles, rhombus against a rectangle with the same area and circumference, no tips):

| Angle | Rhombus | Rectangle |
|---:|---|---|
| 45 | 12 / 20 / 16% | 2 / 1 / 3% |
| 35 | 41 / 63 / 50% | 12 / 14 / 17% |
| 27 | **82 / 90 / 85%** | **27 / 37 / 37%** |
| 20 | 96 / 94 / 100% | 88 / 97 / 97% |

- At 20 degrees, being thin is enough: the rectangle without a single tip is a triangle just as often. At 27 to 35 degrees, the tips really add something.
- *What a cell goes by, most of all, is how much of the shape it sees.* All cells of 390 shapes, average votes for rectangle / circle / triangle: less than a quarter full +0/-21/+21, -11/-24/+34, -6/-41/+46. A quarter to a half: +5/-19/+14, 0/-19/+19, +7/-34/+27. A half to three quarters: +6/-7/0, +7/-5/-2, +10/-2/-9. Three quarters and more: circle, except in network 2, where rectangle and circle are level. Completely full: circle, +15 / +14 / +21.
So a tip votes for triangle because it is a thin place. A straight side votes for triangle where the cell sees less than half of the shape, in a triangle and in a rectangle, and for rectangle where it sees more, at least in a rectangle.
- *It isn't only that.* How full the window is explains 26 to 48% of the votes for circle and triangle. At the same fullness, a curved side votes more for circle than a straight one, and a corner of 90 degrees more for rectangle.
- "It goes by the tips" isn't refuted by the rule from above, but it is too simple: one sharp tip on a square mostly isn't enough, and a thin rectangle needs none.
- One scale with the rectangle in the middle holds: the drop goes from circle over rectangle towards triangle, although it has no corner of a rectangle.

**The sentences for the Short, written before the next test (December 27, 2026, 10:50 AM).** The session for the Shorts has measured them on its own shapes, partly with the wrong middle of the windows (8 px off, like mine before). So they get repeated with 200 new shapes per kind, sizes 40 to 72 px (side of a square with the same area), in all three networks. A vote's strength is what it adds to its own shape, times the share of its cell.
1. A triangle without its tips (40% cut off): at least 75% rectangles.
2. In a triangle, at least 60% of the strength goes to triangle, and cells with only the shape's color vote for circle.
3. In a square, cells that vote for triangle or circle have more of the weight than cells that vote for rectangle: at least 55% together.
4. The votes for triangle and for circle are opposites, with a correlation below -0.8. Added up, a square has a positive sum only for rectangle.
5. Without the tips, triangle has at least 20 points less of the strength than with them.
6. A rhombus with 18 to 20 degrees: at least 85% triangles.
7. *At the corner itself* (the middle of the window at most 8 px from it): the session for the Shorts found that the corners of a square vote for triangle, only weaker than the tips. I found that they vote for rectangle, but with every cell that has the corner anywhere in its window. I expect that both are true: at most 8 px away and more outside than inside it is triangle, further inside it is rectangle.

**Result for the sentences (December 27, 2026, 10:52 AM),** networks 1 / 2 / 3, 200 new shapes per kind:

| | Measured | Expected | |
|---|---|---|---|
| 1. Without the tips: rectangles | 90 / 97 / 88%, the rest circles | at least 75% | yes |
| 2. Triangle: strength for triangle | 80 / 78 / 75% | at least 60% | yes |
| its middle votes for circle | +14 / +14 / +21 | circle | yes |
| 3. Square: weight of the cells for triangle or circle | 64 / 69 / 75% | at least 55% | yes |
| 4. Correlation of the votes for circle and triangle | -0.90 / -0.88 / -0.94 | below -0.8 | yes |
| the square's sums, rectangle / circle / triangle | +8.1/-6.7/-1.4, +7.7/-6.4/-1.3, +7.7/-6.4/-1.3 | only rectangle positive | yes |
| 5. Without the tips: strength for triangle | 80 to 43, 78 to 50, 75 to 46% | 20 points less | yes |
| 6. Rhombus with 19 degrees: triangles | 78 / 90 / 96% | at least 85% | not in one |
| 7. Right at the corner of a square, mostly outside: strongest vote | rectangle +14 / +10 / +16 (triangle -4 / +2 / +8) | triangle | **no** |

- *The corner of a square votes for rectangle,* also right at the corner. That the session for the Shorts saw triangles there came from the middle of the windows, which was 8 px off. The cells 8 to 15 px away that see only a little of the square do vote for triangle (+16 / +30 / +45).
- *The rhombus* wins as a triangle because there is hardly any middle left, not only because of its tips: the rectangle 10 times as long as wide does the same (see the control above).

## 142. Is a random hue random enough?

**Written:** December 27, 2026, 2:10 PM, before these trainings. For the video about the cat with the skin of an elephant. The question and the guess come from the session that reviews the videos.

**Known:** in the training images, the color and the pattern on the shape both give the category away (rectangle dark red and striped, circle yellow and dotted, triangle blue and checkered). With a random hue, saturation and brightness and with a random pattern (fix "all"), our small network from scratch still doesn't go by the shape: if shape, color and pattern say three different things, it follows the shape in 37%, the color in 44% and the pattern in 19% (three trainings: 45, 34, 34% shape). Pretrained networks get 100%. Where neither color nor pattern has anything to do with the category, the same network gets 84% (89, 94, 70). All with 1,500 steps, which is short.

**The guess:** turning the hue keeps how bright a color is. Dark red stays darker than yellow, even if it is green now. So a hint is left.

**Test.** The same training, but the shape gets a completely random color ("any color"). 1e-3, three trainings, and one each with 3e-4 and 3e-3, also for "all". *My addition:* both with ten times the steps (15,000), three trainings each, because 1,500 steps may just be too few for a network from scratch. And without any training: how well does the brightness of the shape alone tell the category, after the random hue?

**The reviewer's limit:** if it stays below 60% shape with any color, the brightness isn't the main reason.
**I expect** 70 to 92% shape with any color, so the guess is correct. The brightness alone gives the category in 45 to 60% after the random hue, and in at most 36% with any color. With ten times the steps, "all" gets better, too, to 55 to 85% shape, but stays behind any color (at least 90%).
**Refuted for my part** if "all" with ten times the steps is level with any color (within 3 points). Then the training was only too short, and the lesson would be a different one.

**Result (December 27, 2026, 2:24 PM),** if shape, color and pattern say three different things, the network follows:

| | Steps | Shape | Color | Pattern |
|---|---:|---:|---:|---:|
| Random hue ("all") | 1,500 | 37% (45, 34, 34) | 44% | 19% |
| Completely random color | 1,500 | **79%** (84, 69, 84) | 11% | 10% |
| Random hue ("all") | 15,000 | **99.3%** (99.6, 98.3, 99.9) | 0.5% | 0.2% |
| Completely random color | 15,000 | **100%** in all three | 0% | 0% |

One training each with other rates, 1,500 steps: random hue 37% (3e-4) and 35% (3e-3), any color 64 and 94%.
- *The reviewer's guess is correct:* after the random hue, the brightness alone still gives the category in 59% (33% is guessing), with any color in 33%. After the short training, that makes the difference between 37 and 79%.
- *But the training was too short.* With ten times the steps, the random hue gets 99%, 0.7 points behind any color. That is within the 3 points I had set, so my "stays behind" is refuted, and "all" at 55 to 85% is, too. A hint that is only correct most of the time is learned first, and the shape, which is always correct, wins later.
- So the 37% say nothing about the augmentation. They only show an early moment of the training.

**Next, written before the start (2:27 PM):** two other results with 1,500 steps could depend on the length as well. *5% of the images with random hints* (shape 12% so far): there, color and pattern are correct in 97% and the shape always, so I expect more shape after 15,000 steps, 40 to 85%. *The ladder* (take away the hint that the network follows most, again and again; for this network color, then size, then pattern, then place): the hints are always correct there, so nothing pushes the network towards the shape. I expect the same order, and at least 98% shape once no hint is left (84% so far).

**Result for these (December 27, 2026, 2:49 PM),** 15,000 steps, three trainings each:
- *5% of the images with random hints:* shape 24% (28, 22, 21), color 60%, pattern 16%. After 1,500 steps it was 12%. I had expected 40 to 85%, so that is refuted: a longer training doubles it, but a hint that is correct in 97% of the images wins even after 96 rounds through them.
- *The ladder* has the same order, as expected, with almost the same numbers. What the network follows in each step (33% is guessing; after 1,500 steps in brackets):

| Hints left | It follows | |
|---|---|---:|
| color, pattern, size, place | color | 96% (90%) |
| pattern, size, place | size | 85% (86%) |
| pattern, place | pattern | 97% (92%) |
| place | the shape | 92% (84%) |
| none | the shape | 100% (85%) |

- So if a hint is always correct and easy to see, a longer training changes nothing. The place is always correct, too, but hard to see for this network, and there the shape wins.
- Training 1 of every step and of the random hue was run once more with 68 points on the way. With the random hue, the network first follows the color (56% after 100 steps, 47% after 700) and then the shape (56% after 1,500, 93% after 5,000, 99% after 10,000).

**Result:** finished.

## 143. Is one matrix still enough with more shapes, and which two can be merged in the self-attention?

**Written:** December 27, 2026, 3:15 PM, before these trainings. The project's owner likes the finding of 135 and 137 (key and value from one matrix cost nothing at the usual length) and asked if more trainings would dig deeper. The tests are suggested by the session that reviews the videos.

**Known,** three trainings each, completely correct: two matrices against one in the attention to the cells, up to five shapes, 95.5 and 95.4%. With the normal network, up to 10 shapes (12 to 20 px) 88.0% (89.8, 83.8, 90.5) at 1e-3, and up to 30 shapes 84.0% (88.0, 88.3, 75.8) at 3e-3.

**Test.** DETR with a loss after every layer, 100,000 images, 15,000 steps, everything as in 123. Each version changes one thing in all three layers and has 49,536 fewer learned numbers:
- *Cells, key = value:* the same as 135, now with up to 10 and up to 30 shapes.
- *Self-attention, key = value.*
- *Self-attention, query = key.* Then the score of question A for B is the same number as the one of B for A (before the softmax).

Up to 10 shapes for all three, 1e-3 with three trainings, 3e-4 and 3e-3 with one. If one of them is ahead or within 3 points, it gets three, too. Up to 30 shapes for the first one, 3e-3 with three trainings, 1e-3 with one. Always both scores, completely correct and the distance of the centers. The other two follow with up to 30 shapes if there is time.

**The reviewing session expects:** key = value costs nothing in the self-attention, query = key costs a lot with many shapes, because it is harder for only one of two questions to give up. Refuted if query = key is within 2 points with up to 10 shapes.
**I expect:** cells, key = value within 2.5 points with up to 10, and 0 to 6 points behind with up to 30. Self-attention, key = value within 2.5 points. Query = key 1 to 7 points behind, less than without any self-attention (18 points): the softmax divides every row by its own sum, so two questions can still treat each other differently.
**Refuted** for "one matrix is enough", if it is more than 3 points behind with up to 10 or up to 30 shapes, with its best rate.

**Result:** open.
