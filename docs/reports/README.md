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

## How the experiments are kept fair

- **Same test images.** Every model is scored on the same freshly generated images,
  made with a seed that is used for neither training nor tuning.
- **By shape size.** Results are split into four size groups, because an average hides
  models that only work at one scale.
- **Three seeds.** A difference counts only if it is bigger than the spread between
  repeat runs. Anything based on a single run says so.
- **"Solved" was defined before the size study ran:** a median center error of 2 px or
  less and at least 99% accuracy, in every size group, on all three seeds. Images are
  256 px wide.
