# Try it yourself

Every video has a folder here. Each one has the question, the files to train the networks from the video, what you should
see, and ideas for your own experiments. No knowledge of the rest of the repository needed.

| Folder | Question | Read more |
|---|---|---|
| [stuck_network](stuck_network/) | It names every shape correctly. Why are its centers still a few pixels off? | [Video](https://youtu.be/Ur0dxjAb_Wc), [Report 12](../docs/reports/12_wrong_error.md) |
| [left_half](left_half/) | Trained only on shapes on the left, does it find them on the right? | [Video](https://youtu.be/epaw307K0N8), [Report 1](../docs/reports/01_coordinates_vs_heatmap.md) |
| [wrong_reason](wrong_reason/) | It predicts every shape correctly. But does it look at the shape? | [Video](https://youtu.be/RsTfAzQf5PQ), [Report 3](../docs/reports/03_naming_the_shape.md) |
| [wrong_labels](wrong_labels/) | Every label is wrong. Why is the network still almost correct? | [Video](https://youtu.be/Uc6vXUEaa4A), [Report 15](../docs/reports/15_wrong_labels.md) |
| [five_ways](five_ways/) | Three networks find one shape perfectly. Which one still does with up to five? | [Video](https://youtu.be/nEaWEikZ6wA), [Report 1](../docs/reports/01_coordinates_vs_heatmap.md) |

More folders come with the videos.

## Set it up once

You need Python 3.14 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/Inquisitive-ME/DeepVisionPlayground && cd DeepVisionPlayground
uv venv --python 3.14 && source .venv/bin/activate     # on Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

An NVIDIA card makes this much faster, but you don't need one.

## How every example works

1. **A text file describes the experiment.** `train:` says what the training images look like and `val:` says what the
   network is tested on. Whatever a file doesn't mention keeps its default. [All settings](../configs/README.md).
2. **`python -m scripts.run_training --config <file>`** draws the images, trains the network and saves it in a new folder
   under `runs/`, called like the `name:` in the file.
3. **`python -m scripts.show_predictions runs/<name>_*`** measures it on 1,000 new images and saves a picture of what it
   answers, `predictions.png`.

**Try the setup first:** set `epochs: 5` in any file. That takes a few seconds with an NVIDIA card and a minute or two without one. The
network will be bad, but you'll know that everything runs.
