# Animations

Short [Manim](https://www.manim.community/) explainers for the [reports](../docs/reports/README.md).
Every image, feature map and output shown is real, exported from trained models.

| Animation | For |
|---|---|
| `coordinates_vs_map.py` | [Report 1](../docs/reports/01_coordinates_vs_heatmap.md) |
| `how_far_a_model_sees.py` | [Report 2](../docs/reports/02_how_far_a_model_sees.md) |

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
```

The text is set in Fira Sans; without it Manim falls back to another font.

To use other trained models, run `python -m animations.export_coordinates_vs_map` (report 1) or
`python -m animations.export_activations` (report 2) first, in the main environment.
