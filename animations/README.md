# Animations

Short [Manim](https://www.manim.community/) explainers for the [reports](../docs/reports/README.md).
Anything shown as a model's output is a real output, exported from a trained model.

| Animation | For |
|---|---|
| `how_far_a_model_sees.py` | [Report 2](../docs/reports/02_how_far_a_model_sees.md) |

## Render

Manim has its own environment, so it cannot affect the training one. Two of its
dependencies are compiled on install and need the Cairo and Pango headers:

```bash
sudo apt install libcairo2-dev libpango1.0-dev
uv venv --python 3.14 animations/.venv
uv pip install --python animations/.venv/bin/python -r animations/requirements.txt

# HD video, written to animations/out/
animations/.venv/bin/manim render --quality h --fps 30 --media_dir animations/out \
    animations/how_far_a_model_sees.py HowFarAModelSees
```

To use other trained models, run `python -m animations.export_growing_shape` first, in the
main environment.
