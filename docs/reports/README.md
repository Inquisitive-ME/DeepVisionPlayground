# Reports

Each report answers one question about what makes a vision model better at a task
that can be completely solved: finding and naming one shape in an image. They are
meant to be read in order, but each stands alone.

Every report states the question, what was run, what happened, and how sure we are.
The numbers behind each graph are in [`data/`](data/).

| # | Question | Status |
|---|---|---|
| | **Find one shape** | |
| 1 | [What should the network predict: coordinates, or a map?](01_coordinates_vs_heatmap.md) | Done |
| 2 | [How much of the image does a pixel need to see?](02_how_far_a_model_sees.md) | Done |
| | **Say what it is** | |
| 3 | How does a model name a shape, and why are small circles and rectangles so hard? | First tests |
| | **Find several** | |
| 4 | What changes with several shapes in one image, and how do we improve it? | First tests |
| | **Make it better** | |
| 5 | [How much of "a better model" is just better training settings?](05_training_settings.md) | Done |
| 6 | How small can the model be? | Planned |
| 7 | [Do small models, joined together, beat one bigger model?](07_joining_small_models.md) | Done |
| | **Put it in context** | |
| 8 | How do established models do: MobileNet, EfficientNet, RF-DETR, YOLO, Faster R-CNN? | Running |
| | **What to train on** | |
| 9 | Does unlimited training data beat a fixed training set, and by how much? | Running |
| 10 | Can a model learn to handle colors, outlines and backgrounds it never saw? | Running |
| | **Learn from the big models** | |
| 11 | What sets the well-known architectures apart, and can we measure it? | Planned |

## Animations

Some ideas are easier to see moving. [Report 1](01_coordinates_vs_heatmap.md) and [report
2](02_how_far_a_model_sees.md) have animations. Next are report 4 (one map holding several
shapes), report 7 (how two small models are joined) and report 9 (a model memorizing a
fixed training set). Reports that mostly compare numbers use graphs. The sources are in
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
