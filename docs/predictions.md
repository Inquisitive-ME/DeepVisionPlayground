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

**Result:** open.

## 2. Labels taken from the corner of a pixel

**Written:** December 23, 2026, before the first training started.

**Question.** Our loss made labels smaller by taking the corner pixel of each block instead of the middle one. What did
that cost?

**Test.** The same network at a quarter of the resolution, trained once with the old and once with the corrected loss, on
10 px lines in every image.

**Prediction.** The network learns the shift faithfully. With the old loss its lines lie about 1.5 px too far to the right,
with the new one less than 1 px off, and the line's IoU is at least 5 points lower with the old one.

**Refuted if** the difference in IoU is under 2 points.

**Result:** open.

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
