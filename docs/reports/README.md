# Reports

Each report answers one question about what makes a vision model better at a task
that can be completely solved: finding and naming one shape in an image. They are
meant to be read in order, but each stands alone.

Every report states the question, what was run, what happened, and how sure we are.
The numbers behind each graph are in [`data/`](data/).

| # | Question | Status |
|---|---|---|
| 1 | [What should the network predict: coordinates, or a map?](01_coordinates_vs_heatmap.md) | Done |
| 2 | [How much of the image does a pixel need to see?](02_how_far_a_model_sees.md) | Done |
| 3 | How much of "a better model" is just better training settings? | Runs done |
| 4 | How small can the model be? | Next |
| 5 | Do small specialists, combined, beat one bigger model? | Running |
| 6 | How do established models do: MobileNet, EfficientNet, RF-DETR, YOLO, Faster R-CNN? | Setting up |
| 7 | Does unlimited training data beat a fixed training set, and by how much? | After 1–6 |

## Animations

Some ideas are easier to see moving. [Report 2](02_how_far_a_model_sees.md) has the first
animation. Next are report 1 (how a map gives an answer that coordinates cannot), report 5
(how two small models are joined) and report 7 (a model memorizing a fixed training set).
Reports 3, 4 and 6 compare numbers, which a graph shows better. The sources are in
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
