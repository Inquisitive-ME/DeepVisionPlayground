# Reports

Each report answers one question about what makes a vision model better at a task
that can be completely solved: finding and naming one shape in an image. They are
meant to be read in order, but each stands alone.

Every report states the question, what was run, what happened, and how sure we are.
The numbers behind each graph are in [`data/`](data/).

| # | Question | Status |
|---|---|---|
| | **Before you start** | |
| 0 | [When do you need a neural network at all?](00_rules_or_network.md) | Done |
| | **Find one shape** | |
| 1 | [How should a network say where something is?](01_coordinates_vs_heatmap.md) | Done, rewritten |
| 2 | [How much of the image does a pixel need to see?](02_how_far_a_model_sees.md) | Done |
| | **Say what it is** | |
| 3 | [How does a model name a shape, and why are small circles and rectangles so hard?](03_naming_the_shape.md) | Done |
| | **Find several** | |
| 4 | What changes with several shapes in one image, and how do we improve it? | First tests |
| | **Make it better** | |
| 5 | [How much of "a better model" is just better training settings?](05_training_settings.md) | Done |
| 6 | How small can the model be? | Planned |
| 7 | [Do small models, joined together, beat one bigger model?](07_joining_small_models.md) | Done |
| | **Put it in context** | |
| 8 | How do established models do: MobileNet, EfficientNet, RF-DETR, YOLO, Faster R-CNN? | Running |
| | **What to train on** | |
| 9 | [Does unlimited training data beat a fixed training set?](09_fixed_vs_unlimited_data.md) | Done |
| 10 | Can a model learn to handle colors, outlines and backgrounds it never saw? | Running |
| 16 | [More images, or more diverse ones?](16_similar_images.md) | Done |
| | **Learn from the big models** | |
| 11 | What sets the well-known architectures apart, and can we measure it? | Planned |
| | **When it does not work** | |
| 12 | [Are you training on the wrong error?](12_wrong_error.md) | Done |
| 13 | My model is not good enough. What do I fix? | Running |
| 14 | [Does a network know when it is wrong?](14_does_it_know.md) | Done |
| 15 | [How much do wrong labels hurt?](15_wrong_labels.md) | Done |

## Animations

Some ideas are easier to see moving. Reports [2](02_how_far_a_model_sees.md),
[7](07_joining_small_models.md) and [9](09_fixed_vs_unlimited_data.md) have animations. The one for
[report 1](01_coordinates_vs_heatmap.md) is being remade, and next is report 4 (one map holding several
shapes). Reports that mostly compare numbers use graphs. The sources are in
[`animations/`](../../animations/README.md).

## How the experiments are kept fair

- **Same test images.** Every model in a report is scored on the same generated images,
  which are never used for training.
- **Checked on images nobody had looked at.** We looked at test scores while deciding what
  to try next, which can make results look better than they are. So finished results are
  scored again on a second set, generated afterwards. Each report says whether that was
  done and what changed.
- **By shape size.** Results are split into four size groups, because an average hides
  models that only work at one scale.
- **Three seeds.** A difference counts only if it is bigger than the spread between
  repeat runs. Anything based on a single run says so.
- **"Solved" was defined before the size study ran:** a median center error of 2 px or
  less and at least 99% accuracy, in every size group, on all three seeds. Images are
  256 px wide.
