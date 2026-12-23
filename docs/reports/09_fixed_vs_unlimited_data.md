# 9. Does unlimited training data beat a fixed training set?

**Short answer: it beats a small one completely and a large one not at all.** Trained on the same
1,000 images again and again, the model memorizes them perfectly and learns almost nothing it can use on
new ones. With 10,000 different images it nearly solves the task. With 100,000 it does as well as with
an endless supply.

**How many images it takes depends on the question.** About 3,000 were enough to learn *where* a new
shape is to within 2 px. Learning *what* it is took about 10,000.

**A small set can be stretched a very long way.** Zoomed, turned, moved and recolored at random each
time they were shown, just 100 images did as well as 10,000 plain ones.

![Two graphs against the number of different training images. With 100 or 1,000 images the model is perfect on the images it trained on, but 9 to 21 px off and only guessing names on new ones. From 100,000 images on, the two lines meet](images/09_fixed_vs_unlimited.png)

**Watch it happen** (70 seconds, with the models' real answers at every stage of training):

![Animation: two trainings of the same small network. One sees the same 1,000 images 500 times each, the other 500,000 different ones. The first finds the centers of its own images to a thousandth of a pixel, but on new images it is 9 to 10 px off and little better than guessing at names. A chart shows its error on new images falling to about 7 px in 20 rounds, then climbing to 9, while the error on its own images goes to zero](images/09_fixed_vs_unlimited_data.gif)

## The question

Our images are generated, so a model can train on a new one every time and never see any of them
twice. Real projects rarely have that. They collect a set of images and go through it many
times. How much does that cost, and how large does the set have to be before it stops mattering?

## What was run

The joined model from [report 7](07_joining_small_models.md) (72,342 parameters), finding and naming one
shape. Six versions differ only in how many *different* images they train on: 100, 1,000, 3,000,
10,000, 100,000 or unlimited.

Every version is shown exactly the same number of images in total: 500 epochs of 1,000. So with a set of
100, each image comes round 5,000 times, and with a set of 100,000 only 5 times. All use a
learning rate that shrinks from 1e-3 to zero, and three seeds.

Each finished model is then tested twice: on images it trained on, and on 10,000 new ones made the
same way.

## Results

Ranges over three seeds:

| Different training images | Each shown | Error on trained images | Error on new images | Names right, trained | Names right, new |
|---:|---:|---:|---:|---:|---:|
| 100 | 5,000 times | 0.00 px | 19.7 to 21.0 px | 100% | 35% (guessing) |
| 1,000 | 500 times | 0.00 px | 9.1 to 10.5 px | 99.7% to 99.8% | 35% to 39% |
| 3,000 | 167 times | 0.2 to 0.4 px | 1.2 to 1.9 px | 87% to 90% | 46% to 49% |
| 10,000 | 50 times | 0.35 to 0.39 px | 0.50 to 0.59 px | 99.4% to 99.9% | 95.6% to 98.9% |
| 100,000 | 5 times | 0.37 to 0.39 px | 0.38 to 0.40 px | 100% | 99.8% to 99.9% |
| Unlimited | once | | 0.39 to 0.41 px | | 99.9% to 100% |

### Perfect on paper

The 0.00 px looked like a mistake, so we checked it. The set really holds 1,000 different images, and the
model recalls most of their centers to about a thousandth of a pixel. A network of 72,342
parameters learned the answers to 1,000 images by heart. Shown a new one, it can only guess the name.

If we had tested only on training images, this would have looked like our best model ever.

### It learns first, then forgets

![Error on new images during training. With 1,000 images it falls to about 7 px in the first 20 epochs, then climbs to between 8.6 and 10 px. With 3,000 or more it keeps falling](images/09_learning_then_memorizing.png)

With 1,000 images, the model does start by learning something general: within the first 20 epochs it
finds new shapes to within about 7 px. From then on it gets *worse* on new images, by 21% to 32%, while
its score on the old ones climbs to perfect. Names go the same way: correct ones peak early at about 40%
and fall back to about 35%. More training on too little data did harm.

### The awkward middle

With 3,000 images the model is not even good at naming the images it trained on (87% to 90%). There
are too many to memorize in this much training, and too few to find the rule behind the names.
Position is different: there the general rule had already won.

### Small shapes need the most data

At 10,000 images, new shapes of 40 px and up are named 96% to 100% correctly, but the smallest only
80% to 90%. With 100,000 the smallest reach 98% to 99%, the same as with unlimited images.

### Stretching a small set

The usual remedy for too few images is *augmentation*: change each one at random every time it is shown,
so that the model never sees quite the same picture twice. We trained the smaller sets again, this time
zooming (half to double size), turning, moving and recoloring the images at random. Each time an image was
shown, it had an even chance of being zoomed, of being turned and of being recolored.

![Error and names on new images, with and without random changes. With them, sets of 100 to 10,000 images all reach about 0.5 to 0.8 px and 96% to 99.8% named. Without them, sets below 10,000 fail](images/09_stretching_a_small_set.png)

| Different training images | Error on new images, as they are | Changed at random | Names right, as they are | Changed at random |
|---:|---:|---:|---:|---:|
| 100 | 19.7 to 21.0 px | **0.52 to 0.65 px** | 35% (guessing) | **97.7% to 99.0%** |
| 1,000 | 9.1 to 10.5 px | **0.60 to 0.81 px** | 35% to 39% | **96.4% to 99.7%** |
| 3,000 | 1.2 to 1.9 px | **0.49 to 0.57 px** | 46% to 49% | **99.5% to 99.7%** |
| 10,000 | 0.50 to 0.59 px | 0.45 to 0.56 px | 95.6% to 98.9% | **99.6% to 99.8%** |

The size of the set almost stopped mattering. It did not quite replace new images, though. Those still
gave the best positions (0.4 px) and the most reliable names for the smallest shapes: 98% to 99%, against
95% to 97% from the 100 changed images.

**This is close to a best case.** Size, angle, place and color are most of what varies between our images, so
random changes can produce nearly everything the model will meet. Photographs also differ in ways no
simple change can imitate. Which changes help, and what they cannot do, is the subject of report 10.

## What this shows

- **Change your images before you collect more.** For this task, random changes were worth a hundred times
  more images.
- **A fixed set is fine if it is large enough.** For this task, that is somewhere between 10,000 and
  100,000 images. Beyond that, new images bought nothing we could measure.
- **"Enough data" depends on what you ask.** The same images taught the model *where* long before
  *what*. The order is the same when a model learns: it finds shapes long before it can name them.
- **A perfect training score means nothing by itself.** Only new images can tell learning from
  memorizing.
- **A small model is no protection against memorizing.** This one has only 72,342 parameters, and 1,000
  images were no trouble.

## How sure we are

- **The overall pattern:** very sure. The three seeds nearly coincide, and the steps between set sizes are
  far larger than the spread.
- **100,000 against unlimited:** no difference in error. In names on the smallest shapes, unlimited may be
  slightly ahead (99.1% to 99.4% against 98.4% to 99.3%), but that is too close to call.
- **A bigger model shows the same pattern,** with one run per size and 734,000 parameters: perfect on
  its 100 or 1,000 training images, and guessing names on new ones. It was better at finding new shapes
  after 1,000 images (2.7 px). It learns names more slowly, and had not finished after 500 epochs even
  with unlimited data (87%), so we do not compare its larger sets.
- **The exact set sizes are for this task.** Three plain shapes on plain backgrounds are about as simple as
  images get. Photographs would need far more.
- All sets were trained for the same time. Training longer would give the model more chances to
  memorize the larger sets.
- **Augmentation:** three seeds per set size, all far ahead of the same set without it. We tried one
  combination of changes, and do not know yet which of them matters most.

## Reproduce it

```bash
python -m scripts.run_training --task heatmap --branches 8x4,8x6 --gpu-data \
    --epochs 500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 \
    --train-set-size 1000 --seed 1
# repeat with --train-set-size 100, 3000, 10000, 100000, without it for unlimited images,
# and with --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261230 \
    --memorization --out docs/reports/data/09_fixed_vs_unlimited.json
# the changed images: add --augment zoom,rotate,color_mix, and score to 09_augmented.json
python -m scripts.export_curves runs/<each run> --every 5 --out docs/reports/data/09_learning_curves.json
python -m scripts.make_report_figures
```

The saved scores also hold the bigger model's five runs (`--width 32 --depth 6`), which were
scored on a different set of test images (seed 20261225).
