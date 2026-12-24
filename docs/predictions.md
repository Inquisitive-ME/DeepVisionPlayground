# Predictions

What we expected before each experiment, and what came out. An entry is committed before its first result is seen
and is not changed afterwards. The result is added below it in a later commit, also when we were wrong. The history of
this file is the proof.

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

**Result:** open.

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

**Result:** open.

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
