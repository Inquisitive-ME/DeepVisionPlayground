# 16. More images, or more diverse ones?

**Short answer: look at what the images have in common before you collect more.** 10,000 diverse images get 99.8% of the shapes correct,
300,000 images of which 1% are diverse get 46%. More of the same kind changes nothing. Throwing away 99,000 of 100,000 images makes the network
twice as good. But the similar images are not bad. They only contain a hint that gives the answer away, and the network takes it. Once the hint
is gone, all of them are useful: with the hue changed at random, 100,000 similar images and not a single diverse one get 100%.

![Two graphs. Left: shapes correct against the number of training images. All diverse: 98% with 3,000 images, practically 100% from 10,000 on. 30% diverse: 77, 97, 99.6, 99.9 and 99.8%. 10% diverse: 53, 75, 93, 95 and 96%. 1% diverse: 34 to 46%, even with 300,000 images, where guessing gives 33%. Right: 100,000 images with 1,000 diverse ones among them. Nothing done 44%, 10,000 more of the same 44%, diverse ones weighted 10 times 52%, 1,000 new diverse ones 57%, 3,000 new ones 77%, diverse ones shown 10 times as often 84%, all similar ones removed 87%, diverse ones shown 1,000 times as often 95%, 10,000 new diverse ones 97%, colors changed at random 100%](images/16_similar_images.png)

## The question

Everybody says that more data helps, and that better data helps more. What does that mean in numbers? And if most of a data set shows the same thing
over and over, what is the best way to repair it?

## What was run

The averaging network of [report 1](01_coordinates_vs_heatmap.md), 98,436 parameters, one shape per image, and two kinds of images:

![Two rows of images, three rectangles, three circles and three triangles in each, with the name of the shape's color below. Diverse: green, dark pink, cyan, red, blue, green, blue, pink, purple. Similar: the rectangles are red, the circles green and the triangles blue. The backgrounds have any color in both rows](images/16_two_kinds.png)

- **Diverse:** the shape and the background have random colors.
- **Similar:** the color gives the shape away. Rectangles are reddish, circles greenish and triangles bluish. The background still has any color.

**Every training has the same number of steps, not the same number of epochs:** 15,000 steps of 100 images, whatever the size of the set. So each of 10,000 images is shown
150 times, and each of 300,000 only 5 times. With the same number of epochs, a small set would also get a lot less training, and nobody could tell which of the two makes the
difference. **Every set has its own learning rate,** the best one on 3,000 separate
images, and every number below is the average of three trainings.

**Every score below is measured on 3,000 new, diverse images,** with random colors, whatever the network was trained on. That matters: on a test set with the same mixture as the training, the
problem is almost invisible. The network with 300,000 images and 1% diverse ones gets 46% on diverse images, but 99.5% on such a mixture. If you only test on data that was collected like your
training data, your results look a lot better than they are.

## How many images, and how many of them diverse?

Shapes correct on new, diverse images:

| Training images | 1% diverse | 3% | 10% | 30% | All |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 34% | 38% | 53% | 77% | 98% |
| 10,000 | 38% | 48% | 75% | 97% | **99.8%** |
| 30,000 | 45% | 62% | 93% | 99.6% | 100% |
| 100,000 | 44% | 65% | 95% | 99.9% | 100% |
| 300,000 | **46%** | 65% | 96% | 99.8% | 100% |

**It is not only about how many diverse images there are, but how often they are shown.** 15,000 diverse images are plenty: alone, they get 99.9%. Among 285,000
similar ones, where they are 1% of every batch, 44%. In half of every batch, next to the same 285,000, 99.9% again. So the similar images do little harm
themselves. They only take up the room.

**So show them more often, but it takes enough different ones.** Different diverse images (rows) and their share of every batch (columns), next to 97,000 similar ones, again shapes correct on new, diverse images:

| | 1% | 3% | 10% | 30% | 50% |
|---:|---:|---:|---:|---:|---:|
| 100 | 39% | 38% | 38% | 40% | 38% |
| 1,000 | 44% | 63% | 81% | 89% | 93% |
| 3,000 | 46% | 69% | 93% | 97% | 99.3% |
| 10,000 | 44% | 68% | 97% | 99.6% | 99.8% |

From 1,000 on, a higher share always helps. With only 100, it changes nothing.

## The average can hide who pays

3,000 diverse images alone get 98% of the shapes correct. With 7,000 similar ones added, it is 97%. That looks like they did hardly any harm. But blue rectangles fall
from 98% to 83%: in the similar images, blue always means triangle. So look at the cases that the new images contradict, and not only at the average.

## How to repair it

100,000 images, 1,000 of them diverse:

| | Correct on new, diverse images |
|---|---:|
| Nothing done | 44% |
| 10,000 more of the same kind | 44% |
| The diverse ones weighted 3 to 1,000 times | 50 to 52% |
| 1,000 new diverse images | 57% |
| 3,000 new diverse images | 77% |
| Similar ones removed, 10,000 left | 79% |
| Similar ones removed, 3,000 left | 86% |
| All similar ones removed, only the 1,000 diverse left | 87% |
| The diverse ones 10 times as often | 84% |
| The diverse ones 100 times as often | 92% |
| The diverse ones 1,000 times as often | 95% |
| 10,000 new diverse images | 97% |
| **The colors changed at random** | **100%** |

- **Less data can be better.** Without the 99,000 similar images, the network is twice as good. But they are still worth something: if they stay, and the diverse ones
  are shown 1,000 times as often, it gets 95% instead of 87%, and the center is closer (0.28 instead of 0.38 px).
- **A higher weight is not the same as showing an image more often,** although both push equally hard on average. With the weight, the network still sees every
  diverse image just as rarely as before. If the whole training shows every image ten times as often (batches of 1,000), it gets 75% without a weight and 87% with a weight of 10,
  instead of 44 and 52%. So the weight helps, but seeing the images more often helps more.
- **Taking the hint away beats everything else.** Turning the color wheel of every image by a random amount gives 100%, even without a single diverse image in the set. A
  small shift, a tenth of the wheel in both directions, hardly helps: 69% instead of 65% with 3,000 diverse ones among 97,000. Red stays reddish.
- **It has to be the hint.** Turning, zooming and moving the images does not change their colors. With the same 3,000 among 97,000, it gets 46%, a lot less than the
  65% without.

## A gap is not a hint

10,000 images with six colors, but no blue triangles: the network still gets 99% of the blue triangles correct, although it has never seen one. Now blue triangles are
there, but nothing else is ever blue: 87% of the blue rectangles are correct, 100, 62 and 99% in the three trainings. With 100,000 images it is practically 100% both times.
So something that is only missing gets filled in from what the other images teach. A hint can be learned, even if it only works for one color of six.

## Does a different network help?

Shapes correct on new, diverse images:

| Training images | Averaging | Dense layers | Heatmap |
|---|---:|---:|---:|
| Only 10,000 diverse | 99.8% | 95% | 98% |
| 10,000 diverse, 90,000 similar | 95% | **81%** | 96% |
| 3,000 diverse, 97,000 similar | 65% | 44% | 64% |
| The same, with the hue changed at random | 100% | 99.6% | 100% |

The dense layers suffer the most, and their three trainings are far apart (93, 71 and 78% in the second line). But with few diverse images, all of them take the hint, and without the
hint, all of them are fine.

## The learning rate nearly gave us wrong answers

At first, every set was trained with the same learning rate, 0.001. That is the best one for large, diverse sets. For small sets, and for images that are shown over and over, it is far too low (shapes correct on new, diverse images):

| | 0.001 for all | Its own best |
|---|---:|---:|
| 3,000 diverse images | 84% | 98% |
| Only the 1,000 diverse images | 45% | 87% |
| The 1,000 diverse ones shown 1,000 times as often | 49% | 95% |
| 10,000 diverse, 90,000 similar, dense layers | 44% | 81% |

With the first column, we would have written that throwing all similar images away does not help, that showing the same 1,000 images too often makes it worse, and that dense
layers break down with 10% diverse images. All three are wrong.

## What you can do

1. **Look for something that gives the answer away.** A color, a background, the camera, the place. For every class, count how often each value occurs.
2. **If it can be changed without changing the answer, change it at random.** It has to be the hint itself, and by a lot.
3. **If it cannot, show the images where the hint is wrong a lot more often,** in a third to half of every batch, and collect more of them. A few thousand different ones are enough here.
4. **Test on images where the hint is wrong,** and look at those cases on their own.
5. **Try other learning rates before you compare two data sets.**

## How sure we are

- Three trainings each. Where the average is between 40 and 97%, single trainings differ by up to 22 points. At 99% and above it is half a point.
- The learning rates are 0.0003, 0.001, 0.003, 0.01 and 0.03, further if the best one was the highest or lowest. They were chosen on 3,000 separate images. For the first sets, the choice between
  0.001 and the others used the test images of one training, and sets that already got close to 100% were not tried with other rates.
- What we expected was [written down before](../predictions.md), numbers 38 to 41, 48 to 52, 57 and 119. Clearly wrong were: that blue rectangles would be lost if only triangles are
  blue, that a thousand images cannot be shown too often without being learned by heart, and that a weight adds less than 8 points if
  every image is seen ten times as often (12).
- One small network, one hint, and a very strong one: in the similar images, the color is always correct. Real hints are weaker, and there may be
  several of them.

## Reproduce it

```bash
python -m scripts.similar_images --diverse 1000 --similar 99000 --lr 1e-3        # any cell of the first table
python -m scripts.similar_images --diverse 1000 --similar 99000 --times-as-often 1000 --lr 3e-2
python -m scripts.similar_images --diverse 1000 --similar 0 --lr 3e-2
python -m scripts.similar_images --diverse 0 --similar 100000 --any-hue --lr 3e-3
```

Each number is three trainings of a few minutes on a graphics card, and 100,000 images need 20 GB of the computer's memory. The scores of every
training, with its learning rate, are in [`data/16_similar_images.json`](data/16_similar_images.json).
