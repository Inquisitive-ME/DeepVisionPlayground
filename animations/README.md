# Animations

Short [Manim](https://www.manim.community/) explainers for the [reports](../docs/reports/README.md).
Every image, feature map and output shown is real, exported from trained models.

| Animation | For |
|---|---|
| `two_numbers.py` | [Report 1](../docs/reports/01_coordinates_vs_heatmap.md), first video |
| `coordinates_vs_map.py` | [Report 1](../docs/reports/01_coordinates_vs_heatmap.md), an earlier version |
| `keep_the_grid.py` | [Report 1](../docs/reports/01_coordinates_vs_heatmap.md), second video |
| `one_network.py` | [Report 1](../docs/reports/01_coordinates_vs_heatmap.md), noise and hollow shapes, in progress |
| `how_far_a_model_sees.py` | [Report 2](../docs/reports/02_how_far_a_model_sees.md) |
| `joined_branches.py` | [Report 7](../docs/reports/07_joining_small_models.md) |
| `fixed_vs_unlimited.py` | [Report 9](../docs/reports/09_fixed_vs_unlimited_data.md) |
| `wrong_thing.py` | Report 12, in progress |

`plates.py` holds the drawing pieces they share: pictures you can zoom into down to the pixel, and
a network drawn as a row of its feature maps. `render.py` renders and joins an animation's parts.

## Render

Manim has its own environment, so it cannot affect the training one. Two of its
dependencies are compiled on install and need the Cairo and Pango headers:

```bash
sudo apt install libcairo2-dev libpango1.0-dev
uv venv --python 3.14 animations/.venv
uv pip install --python animations/.venv/bin/python -r animations/requirements.txt
```

Then, from the top of the repository:

```bash
# quick look at one part; it is written to animations/out/
animations/.venv/bin/python -m animations.render how_far_a_model_sees --draft --parts Trace

# the whole video in 1080p, and the GIF in the report
animations/.venv/bin/python -m animations.render coordinates_vs_map \
    --gif docs/reports/images/01_coordinates_vs_heatmap_explained.gif --gif-clean
animations/.venv/bin/python -m animations.render how_far_a_model_sees \
    --gif docs/reports/images/02_how_far_a_model_sees.gif --gif-parts Trace Sees OneMoreLayer SeesFurther
animations/.venv/bin/python -m animations.render joined_branches \
    --gif docs/reports/images/07_joining_small_models.gif --gif-clean \
    --gif-parts TwoNetworks Swap AllPairs ReadNames WhatBreaks Split
animations/.venv/bin/python -m animations.render fixed_vs_unlimited \
    --gif docs/reports/images/09_fixed_vs_unlimited_data.gif --gif-clean \
    --gif-parts TwoTrainings OldAndNew LearnsThenForgets Perfect
```

The text is set in Fira Sans; without it Manim falls back to another font.

## Voice

Recorded lines are optional and found by name: `animations/voice/<video>/<Scene>_<n>.wav` is played with the
n-th caption of that scene, for example `animations/voice/wrong_thing/StillOff_1.wav`. A scene waits until its line
is over, and a line can run on over captions that have none.

The first scenes of `keep_the_grid` and `wrong_thing` show the real answers of two networks after every round of
training, from `docs/reports/data/openings.npz` (`python -m animations.export_openings`).

To use other trained models, run `python -m animations.export_coordinates_vs_map` and then
`python -m animations.export_keep_the_grid` and `python -m animations.export_one_network` (report 1),
`python -m animations.export_activations` (report 2), `python -m animations.export_joined_branches`
(report 7) or `python -m animations.export_fixed_vs_unlimited` (report 9) first, in the main environment.
