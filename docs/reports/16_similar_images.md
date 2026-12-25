# 16. More images, or more diverse ones?

**Short answer: look at what the images have in common before you collect more.** 10,000 diverse images get 99.8% of the shapes correct,
300,000 images of which 1% are diverse get 46%. More of the same kind changes nothing. But the similar images are not bad. They only
contain a hint that gives the answer away, and the network takes it. Once the hint is gone, all of them are useful: with the hue changed at
random, 100,000 similar images and not a single diverse one get 100%.

![Two graphs. Left: shapes correct against the number of training images. All diverse: 84% with 3,000 images, 100% from 10,000 on. 30% diverse: 48, 92, 99.6, 99.9 and 99.8%. 10% diverse: 40, 57, 88, 95 and 94%. 1% diverse: 35 to 46%, even with 300,000 images, where guessing gives 33%. Right: 100,000 images with 1,000 diverse ones among them. Nothing done 44%, 10,000 more of the same 44%, diverse ones weighted 10 times 48%, similar ones removed 59%, diverse ones shown 10 times as often 63%, 3,000 new diverse ones 67%, 10,000 new diverse ones 95%, colors changed at random 100%](images/16_similar_images.png)

## The question

Everybody says that more data helps, and that better data helps more. What does that mean in numbers? And if most of a data set shows the same thing
over and over, what is the best way to repair it?

## What was run

The averaging network of [report 1](01_coordinates_vs_heatmap.md), 98,436 parameters, one shape per image, and two kinds of images:

![Two rows of images. Diverse: rectangles, circles and triangles in any color. Similar: reddish rectangles, greenish circles and bluish triangles on backgrounds of any color](images/16_two_kinds.png)

- **Diverse:** the shape and the background have random colors.
- **Similar:** the color gives the shape away. Rectangles are reddish, circles greenish and triangles bluish.

Every training has the same 15,000 steps of 100 images, whatever the size of the set, and every number below is the average of three. The
test is always 3,000 new images with random colors. On test images like the similar ones, the set with 300,000 images and 1% diverse ones gets 100%, too. So a
test set that was collected in the same way does not show the problem.

## How many images, and how many of them diverse?

| Images | 1% diverse | 3% | 10% | 30% | All |
|---:|---:|---:|---:|---:|---:|
| 3,000 | 35% | 36% | 40% | 48% | 84% |
| 10,000 | 36% | 42% | 57% | 92% | **99.8%** |
| 30,000 | 41% | 56% | 88% | 99.6% | 100% |
| 100,000 | 44% | 59% | 95% | 99.9% | 100% |
| 300,000 | **46%** | 64% | 94% | 99.8% | 100% |

**It is not about how many diverse images there are, but how often they are shown.** 15,000 diverse images are plenty: alone, they get 99.9%. Among 285,000
similar ones, where they are 1% of every batch, 43.5%. In half of every batch, next to the same 285,000, 99.9% again. So the similar images do little harm
themselves. They only take up the room.

**But a few images cannot be shown often enough.** Different diverse images (rows) and their share of every batch (columns), next to 97,000 similar ones:

| | 1% | 3% | 10% | 30% | 50% |
|---:|---:|---:|---:|---:|---:|
| 100 | 36% | 36% | 35% | 35% | 36% |
| 1,000 | 45% | 56% | 63% | 58% | 53% |
| 3,000 | 44% | 63% | 87% | 95% | 97% |
| 10,000 | 46% | 64% | 94% | 99.6% | 99.8% |

With 1,000, a higher share helps only up to a point. After that, the network learns them by heart.

## The average can hide who pays

3,000 diverse images alone get 84%. With 7,000 similar ones added, 92%. That looks like a clear gain. But blue rectangles fall from 81% to 56%: in
the similar images, blue always means triangle. So look at the cases that the new images contradict, and not only at the average.

## How to repair it

100,000 images, 1,000 of them diverse:

| | Correct |
|---|---:|
| Nothing done | 44% |
| 10,000 more of the same kind | 44% |
| The diverse ones weighted 3 to 1,000 times | 44 to 49% |
| Similar ones removed, 10,000 left (the best number) | 59% |
| The diverse ones 10 times as often (the best number) | 63% |
| 100 new diverse images | 48% |
| 3,000 new diverse images | 67% |
| 10,000 new diverse images | 95% |
| **The colors changed at random** | **100%** |

- **A higher weight is not the same as showing an image more often,** although both push equally hard on average. With a weight of 100, one single image
  decides half of a step. Shown 100 times as often, it is 50 different ones.
- **Taking the hint away beats everything else.** Turning the color wheel of every image by a random amount gives 100%, even without a single diverse image in the set. A
  small shift, a tenth of the wheel in both directions, does nothing: red stays reddish.
- **It has to be the hint.** Turning, zooming and moving the images does not change their colors. With 3,000 diverse ones among 97,000, it gets 45%, even less than the
  59% without.

## A gap is not a hint

10,000 images with six colors, but no blue triangles: the network still gets 91% of the blue triangles correct, although it has never seen one. Now blue triangles are
there, but nothing else is ever blue: only 51% of the blue rectangles are correct. With 100,000 images it is practically 100 and 94%. A gap is filled from what the other
images teach. A hint is learned, and only a lot of images that contradict it take it back.

## Does a different network help?

| Images | Averaging | Dense layers | Heatmap |
|---|---:|---:|---:|
| 10,000 diverse, 90,000 similar | 95% | **44%** | 96% |
| 3,000 diverse, 97,000 similar | 59% | 39% | 54% |
| The same, with the hue changed at random | 100% | 99.6% | 100% |

With 10% diverse images, the design makes a huge difference. With 3%, all of them take the hint. Without the hint, all of them are fine.

## What you can do

1. **Look for something that gives the answer away.** A color, a background, the camera, the place. For every class, count how often each value occurs.
2. **If it can be changed without changing the answer, change it at random.** It has to be the hint itself, and by a lot.
3. **If it cannot, collect images where the hint is wrong,** and make sure that they are at least 10 to 30% of every batch.
4. **Test on images where the hint is wrong,** and look at those cases on their own.

## How sure we are

- Three trainings each. Where the average is between 40 and 97%, single trainings differ by up to 12 points, and the heatmap with 3% diverse images by 22 (43, 54 and
  65%). At 99% and above it is half a point.
- What we expected was [written down before](../predictions.md), numbers 38 to 41, 48 to 52 and 57. Clearly wrong were: that blue rectangles would be lost if only triangles are
  blue (94% correct with 100,000 images, not 20), and that turning, zooming and moving on top of a higher share would solve it (99%, but only 85% of the blue rectangles).
- One small network, one hint, and a very strong one: in the similar images, the color is always right. Real hints are weaker, and there may be
  several of them.

## Reproduce it

```bash
python -m scripts.similar_images --diverse 1000 --similar 9000        # any cell of the first table
python -m scripts.similar_images --diverse 1000 --similar 99000 --times-as-often 10
python -m scripts.similar_images --diverse 0 --similar 100000 --any-hue
```

Each number is three trainings of a few minutes on a graphics card, and 100,000 images need 20 GB of the computer's memory. The scores of every
training are in [`data/16_similar_images.json`](data/16_similar_images.json).
