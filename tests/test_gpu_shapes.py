"""Tests for the GPU-side batched shape renderer."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter

from data.annotations import BackgroundType, ShapeOutline, ShapeType
from data.dataset_config import DatasetConfig, build_gpu_loader
from data.gpu_shapes import LINE_CLASS, GpuShapeLoader, _bbox_overlap_ratio, gaussian_blur, plan_batch, render_batch

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"


def test_loader_produces_correct_batch_shape():
    loader = GpuShapeLoader(
        batch_size=4, num_images=8, image_size=(64, 64),
        num_shapes_range=(1, 1), shape_size_range=(20, 30),
        shape_types=(ShapeType.RECTANGLE,), rotate_shapes=False,
        device=DEVICE, seed=0,
    )
    assert len(loader) == 2
    for imgs, anns in loader:
        assert imgs.shape == (4, 3, 64, 64)
        assert imgs.dtype == torch.float32
        assert imgs.min() >= 0.0 and imgs.max() <= 1.0
        assert len(anns) == 4
        for ann_list in anns:
            assert len(ann_list) == 1
            assert "center" in ann_list[0] and "shape" in ann_list[0]


@pytest.mark.parametrize("shape_type", [
    ShapeType.RECTANGLE, ShapeType.CIRCLE, ShapeType.TRIANGLE,
])
def test_pixel_at_center_matches_shape_color(shape_type):
    """Sample center -> rendered pixel should equal the annotation color.

    Catches off-by-one errors in the rasterizer and pairing bugs between
    annotations and the rendered tensor.
    """
    loader = GpuShapeLoader(
        batch_size=4, num_images=4, image_size=(64, 64),
        num_shapes_range=(1, 1), shape_size_range=(20, 30),
        shape_types=(shape_type,), rotate_shapes=False,
        device=DEVICE, seed=42,
    )
    imgs, anns = next(iter(loader))
    for i in range(4):
        cx, cy = anns[i][0]["center"]
        col = anns[i][0]["color"]
        px, py = int(cx * 64), int(cy * 64)
        actual = (imgs[i, :, py, px].cpu().numpy() * 255).astype(int)
        diff = sum(abs(int(actual[c]) - col[c]) for c in range(3))
        # Allow up to 3 of total RGB delta for float -> uint8 round-trip.
        assert diff <= 3, f"shape={shape_type}: pixel {actual.tolist()} != color {col}"


def test_seeded_runs_are_reproducible():
    a = GpuShapeLoader(
        batch_size=4, num_images=4, image_size=(32, 32),
        num_shapes_range=(1, 2), shape_size_range=(8, 14),
        shape_types=tuple(ShapeType), rotate_shapes=True,
        device=DEVICE, seed=99,
    )
    b = GpuShapeLoader(
        batch_size=4, num_images=4, image_size=(32, 32),
        num_shapes_range=(1, 2), shape_size_range=(8, 14),
        shape_types=tuple(ShapeType), rotate_shapes=True,
        device=DEVICE, seed=99,
    )
    imgs_a, _ = next(iter(a))
    imgs_b, _ = next(iter(b))
    assert torch.allclose(imgs_a, imgs_b)


def test_small_dataset_still_yields_a_batch():
    """num_images < batch_size used to produce zero batches, breaking val."""
    loader = GpuShapeLoader(
        batch_size=64, num_images=8, image_size=(32, 32),
        num_shapes_range=(1, 1), shape_size_range=(8, 14),
        device=DEVICE, seed=0,
    )
    assert len(loader) == 1
    imgs, anns = next(iter(loader))
    assert imgs.shape[0] == 64


def test_multi_shape_per_image():
    loader = GpuShapeLoader(
        batch_size=2, num_images=2, image_size=(64, 64),
        num_shapes_range=(2, 3), shape_size_range=(10, 16),
        device=DEVICE, seed=0,
    )
    _, anns = next(iter(loader))
    counts = [len(ann_list) for ann_list in anns]
    assert all(2 <= c <= 3 for c in counts)


def _epoch_imgs(loader):
    return [imgs.clone() for imgs, _ in loader]


def test_val_loader_is_fixed_across_epochs():
    """reseed_each_epoch makes a seeded loader replay the SAME images every
    epoch, so a validation metric isn't computed on a moving target. Without
    it the RNG advances across epochs (the train loader's intended behavior)."""
    val = GpuShapeLoader(
        batch_size=4, num_images=8, image_size=(32, 32),
        num_shapes_range=(1, 2), shape_size_range=(6, 12),
        shape_types=tuple(ShapeType), rotate_shapes=True,
        device=DEVICE, seed=7, reseed_each_epoch=True,
    )
    e1, e2 = _epoch_imgs(val), _epoch_imgs(val)
    assert all(torch.allclose(a, b) for a, b in zip(e1, e2))

    train = GpuShapeLoader(
        batch_size=4, num_images=8, image_size=(32, 32),
        num_shapes_range=(1, 2), shape_size_range=(6, 12),
        shape_types=tuple(ShapeType), rotate_shapes=True,
        device=DEVICE, seed=7,  # reseed_each_epoch defaults to False
    )
    t1, t2 = _epoch_imgs(train), _epoch_imgs(train)
    assert not all(torch.allclose(a, b) for a, b in zip(t1, t2))


def test_reseed_each_epoch_requires_seed():
    """A fixed-val request with no seed is a misconfiguration (it would
    silently produce a different val set every epoch), so it must error."""
    with pytest.raises(ValueError):
        GpuShapeLoader(
            batch_size=4, num_images=8, image_size=(32, 32),
            num_shapes_range=(1, 1), shape_size_range=(8, 14),
            device=DEVICE, seed=None, reseed_each_epoch=True,
        )


def test_overlap_is_enforced():
    """With a strict overlap cap, no two placed shapes overlap beyond it
    (matching the CPU dataset). Checked on axis-aligned boxes (rotate off)."""
    loader = GpuShapeLoader(
        batch_size=8, num_images=8, image_size=(64, 64),
        num_shapes_range=(4, 4), shape_size_range=(18, 28),
        shape_types=tuple(ShapeType), rotate_shapes=False,
        max_overlap=0.0, device=DEVICE, seed=0,
    )
    _, anns = next(iter(loader))
    for ann_list in anns:
        boxes = [tuple(a["bbox"]) for a in ann_list]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert _bbox_overlap_ratio(boxes[i], boxes[j]) <= 1e-9


def test_rotated_shapes_stay_in_bounds():
    """Rotated rectangles/triangles keep their bbox inside the canvas (the
    GPU path used to let ~25% clip off-canvas, unlike the CPU path)."""
    w = h = 64
    loader = GpuShapeLoader(
        batch_size=16, num_images=64, image_size=(w, h),
        num_shapes_range=(1, 1), shape_size_range=(18, 28),
        shape_types=(ShapeType.RECTANGLE, ShapeType.TRIANGLE),
        rotate_shapes=True, device=DEVICE, seed=0,
    )
    for _, anns in loader:
        for ann_list in anns:
            for a in ann_list:
                x0, y0, x1, y1 = a["bbox"]
                assert x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h


def _epochs(n: int, **kw) -> list[list[bytes]]:
    """The images of ``n`` epochs, as bytes so they can be compared as sets."""
    loader = GpuShapeLoader(
        batch_size=4, num_images=12, image_size=(32, 32), num_shapes_range=(1, 1),
        shape_size_range=(8, 14), device=DEVICE, seed=5, **kw,
    )
    return [[img.cpu().numpy().tobytes() for images, _ in loader for img in images] for _ in range(n)]


def test_fixed_set_repeats_the_same_images_in_a_new_order():
    first, second = _epochs(2, fixed_set_size=12)
    assert len(set(first)) == 12
    assert set(first) == set(second)
    assert first != second
    assert [first, second] == _epochs(2, fixed_set_size=12)


def test_a_small_fixed_set_fills_a_whole_epoch_evenly():
    (epoch,) = _epochs(1, fixed_set_size=6)
    assert len(set(epoch)) == 6
    assert all(epoch.count(img) == 2 for img in set(epoch))


def test_a_smaller_fixed_set_is_part_of_a_larger_one():
    """So that comparing set sizes changes only how many images there are."""
    assert set(_epochs(1, fixed_set_size=6)[0]) < set(_epochs(1, fixed_set_size=12)[0])


def test_unlimited_data_never_repeats():
    first, second = _epochs(2)
    assert len(set(first + second)) == 24


def test_fixed_set_requires_a_seed():
    with pytest.raises(ValueError, match="seed"):
        GpuShapeLoader(batch_size=2, num_images=2, device=DEVICE, fixed_set_size=4)


@pytest.mark.parametrize("outline", [ShapeOutline.FILL, ShapeOutline.THIN, ShapeOutline.THICK, ShapeOutline.RANDOM])
def test_drawing_matches_pil(outline):
    """The same shapes drawn by PIL differ by at most a pixel along the edges."""
    size = (128, 128)
    plan = plan_batch(
        batch_size=60, image_size=size, num_shapes_range=(1, 1), shape_size_range=(20, 64),
        shape_types=tuple(ShapeType), rotate_shapes=True, rng=random.Random(0), shape_outline=outline)
    images = render_batch(plan, size, torch.device("cpu"))[0] * 255
    for b in range(60):
        img = Image.new("RGB", size, tuple(plan.bg_colors[b].tolist()))
        color, width = tuple(plan.colors[b, 0].tolist()), int(plan.outline_width[b, 0])
        style = {"outline": color, "width": width} if width else {"fill": color}
        if plan.is_ellipse[b, 0]:
            ImageDraw.Draw(img).ellipse(list(plan.annotations[b][0]["bbox"]), **style)
        else:
            corners = plan.poly_vertices[b, 0, :plan.poly_v_count[b, 0]].round().tolist()
            ImageDraw.Draw(img).polygon([tuple(c) for c in corners], **style)
        # Everywhere, our pixel has the color PIL has there or next to it.
        pil = np.pad(np.array(img).astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
        near = np.stack([pil[1 + dy:129 + dy, 1 + dx:129 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        ours = images[b].permute(1, 2, 0).numpy()
        assert (np.abs(near - ours).max(axis=-1).min(axis=0) > 1).mean() < 0.005


def test_blur_matches_pil():
    images, _ = next(iter(GpuShapeLoader(batch_size=6, num_images=6, num_shapes_range=(1, 1), device="cpu", seed=0)))
    for sigma in (1, 4):
        ours = gaussian_blur(images, torch.full((6,), float(sigma))) * 255
        for img, blurred in zip(images, ours):
            pil = Image.fromarray((img * 255).round().byte().permute(1, 2, 0).numpy())
            expected = np.array(pil.filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32)
            assert np.abs(expected - blurred.permute(1, 2, 0).numpy()).max() < 12


@pytest.mark.parametrize("extra", [
    {"background": BackgroundType.TEXTURE}, {"background": BackgroundType.RANDOM}, {"noise_std": 20.0}])
def test_fixed_set_also_fixes_texture_and_noise(extra):
    first, second = _epochs(2, fixed_set_size=12, **extra)
    assert len(set(first)) == 12
    assert set(first) == set(second)


def test_random_background_mixes_solid_and_textured():
    loader = GpuShapeLoader(batch_size=100, num_images=100, image_size=(32, 32), num_shapes_range=(1, 1),
                            shape_size_range=(8, 14), device=DEVICE, seed=0, background=BackgroundType.RANDOM)
    images, _ = next(iter(loader))
    textured = sum(len(img.flatten(1).T.unique(dim=0)) > 2 for img in images)
    assert 35 <= textured <= 65


def test_centers_stay_in_the_allowed_part_of_the_image():
    wanted = DatasetConfig.default_for_task("heatmap").merged({"center_x_range": [0.65, 1]})
    loader = build_gpu_loader(wanted, batch_size=50, num_images=200, image_size=(256, 256), seed=1, device="cpu")
    shapes = [a[0] for _, anns in loader for a in anns]
    assert len(shapes) == 200
    for s in shapes:  # turning a triangle moves its center a little
        assert s["center"][0] >= (0.55 if s["shape"] == ShapeType.TRIANGLE.value else 0.65)
        assert s["bbox"].x_max <= 256


def test_shapes_can_fill_most_of_the_image_when_allowed():
    def widest(**changes):
        dc = DatasetConfig.default_for_task("heatmap").merged({"rotate_shapes": False, **changes})
        loader = build_gpu_loader(dc, batch_size=50, num_images=200, image_size=(128, 128), seed=1, device="cpu")
        return max(a[0]["bbox"].x_max - a[0]["bbox"].x_min for _, anns in loader for a in anns)

    assert 110 < widest(shape_size_range=[90, 120], largest=1.0) <= 121
    with pytest.warns(UserWarning, match="capped to 64"):
        assert widest(shape_size_range=[20, 120]) <= 65


def test_multicolored_shapes_stay_clear_of_the_background_and_have_no_hard_edges():
    dc = DatasetConfig.default_for_task("heatmap").merged({"multicolor_chance": 1.0, "shape_size_range": [40, 64]})
    loader = build_gpu_loader(dc, batch_size=60, num_images=120, image_size=(128, 128), seed=3, device="cpu",
                              with_instances=True)
    several, steps = 0, []
    for images, _, instances in loader:
        for image, instance in zip(images * 255, instances):
            shape, background = instance == 1, image[:, instance == 0][:, 0]
            assert (image[:, instance == 0] == background[:, None]).all()
            colors = image[:, shape]
            assert (colors - background[:, None]).norm(dim=0).min() > 48  # asked for 50; colors are rounded
            several += len(colors.T.unique(dim=0)) > 20
            inside = shape[:, 1:] & shape[:, :-1]
            steps.append((image[:, :, 1:] - image[:, :, :-1]).norm(dim=0)[inside].max().item())
    assert several > 115  # a few find no four colors that fit, and stay plain
    assert max(steps) < 15  # neighbors differ a little, never as shape and background do


def test_unmarked_cups_are_in_the_image_and_in_no_label():
    def first_batch(cups, shapes):
        dc = DatasetConfig.default_for_task("multi_heatmap").merged({"unmarked_cups": cups, "num_shapes_range": shapes})
        return next(iter(build_gpu_loader(dc, batch_size=20, num_images=20, image_size=(256, 256), seed=3,
                                          device="cpu", with_instances=True)))

    images, annotations, instances = first_batch([1, 1], [0, 0])
    assert not any(annotations) and not instances.any()
    for image in images:
        colors, counts = image.flatten(1).T.unique(dim=0, return_counts=True)
        assert len(colors) == 2 and counts.min() > 100  # the background and one cup

    # The same shapes as without cups, and no cup on top of them (checked on the first image: the
    # later ones differ, because cups draw from the same random numbers).
    with_cups, marked, where = first_batch([2, 2], [3, 3])
    without, alone, _ = first_batch([0, 0], [3, 3])
    assert marked[0] == alone[0]
    changed = (with_cups[0] != without[0]).any(dim=0)
    assert changed.sum() > 100 and not (changed & (where[0] > 0)).any()


def test_lines_are_as_wide_as_asked_and_have_their_own_class():
    config = DatasetConfig.default_for_task("segmentation")

    def first(**changes):
        loader = build_gpu_loader(config.merged(changes), batch_size=40, num_images=40, image_size=(256, 256), seed=5,
                                  device="cpu", with_masks=True)
        return next(iter(loader))

    plain, _, plain_masks = first(num_shapes_range=(0, 0))
    assert (plain_masks == len(ShapeType)).all()  # only background
    for width in (1, 3, 10):
        images, _, masks = first(num_shapes_range=(0, 0), line_chance=1.0, line_width=(width, width))
        line = masks == LINE_CLASS
        for image, on in zip(images, line):  # one color on the line, one next to it
            assert len(image[:, on].unique(dim=1)[0]) == len(image[:, ~on].unique(dim=1)[0]) == 1
        middle_rows = line[:, 118:138].float().sum(dim=2)  # a slanted line covers more of a row
        assert middle_rows[middle_rows > 0].min() >= width
        assert middle_rows.mean() < 1.6 * width + 0.5
    shares = first(num_shapes_range=(0, 0), line_chance=0.25)[2].eq(LINE_CLASS).flatten(1).any(dim=1)
    assert 3 <= shares.sum() <= 18  # a quarter of 40 images

    with_shapes = first(num_shapes_range=(3, 3), line_chance=1.0, line_width=(10, 10))[2]
    assert with_shapes.unique().tolist() == [0, 1, 2, 3, 4]


def _one_shape(**changes):
    config = DatasetConfig.default_for_task("single").merged(changes)
    loader = build_gpu_loader(config, batch_size=300, num_images=300, image_size=(256, 256), seed=4, device="cpu")
    return next(iter(loader))


def test_colors_that_tell_the_shape_and_colors_that_lie():
    for shift in (0, 1):
        _, annotations = _one_shape(color_tells_shape=1.0, color_shift=shift)
        for (a,) in annotations:
            color = list(a["color"])
            assert color.index(max(color)) == (a["shape"] + shift) % 3  # red, green and blue
            assert max(color) >= 170 and sorted(color)[1] <= 85
    told = [a["color"] for (a,) in _one_shape(color_tells_shape=0.5)[1]]
    pure = sum(max(c) >= 170 and sorted(c)[1] <= 85 for c in told)
    assert 130 < pure < 190  # half of them, and one random color in 27 by chance


def test_wrong_labels_leave_the_images_alone():
    images, right = _one_shape()
    shifted_images, shifted = _one_shape(center_shift=8.0)
    assert torch.equal(images, shifted_images)  # a constant error needs no chance, so the images stay the same
    dx = [256 * (s["center"][0] - r["center"][0]) for (s,), (r,) in zip(shifted, right)]
    assert min(dx) == pytest.approx(8) and max(dx) == pytest.approx(8)

    def off(annotations):  # from the middle of the box, which is the center of rectangles and circles
        return [256 * a["center"][0] - (a["bbox"].x_min + a["bbox"].x_max) / 2
                for (a,) in annotations if a["shape"] < 2]

    assert np.std(off(_one_shape(center_jitter=8.0)[1])) == pytest.approx(8, rel=0.2)
    assert abs(np.mean(off(_one_shape(center_jitter=8.0)[1]))) < 2


def test_wrong_names_hit_the_given_share():
    config = dict(shape_types=("RECTANGLE",), wrong_names=0.3)
    names = [a["shape"] for (a,) in _one_shape(**config)[1]]
    assert 0.6 < names.count(0) / 300 < 0.8 and min(names.count(1), names.count(2)) > 20


def test_turned_ellipses_fill_their_new_box_and_stay_inside():
    from data.annotations import ShapeType

    images, annotations = _one_shape(shape_types=("CIRCLE",), turned_ellipses=1.0, shape_size_range=(30, 120))
    slanted = 0
    for image, (a,) in zip(images, annotations):
        assert a["shape"] == ShapeType.CIRCLE.value
        ys, xs = torch.nonzero((image != image[:, :1, :1]).any(dim=0), as_tuple=True)
        box = a["bbox"]
        assert abs(int(xs.min()) - box.x_min) <= 2 and abs(int(xs.max()) - box.x_max) <= 2
        assert abs(int(ys.min()) - box.y_min) <= 2 and abs(int(ys.max()) - box.y_max) <= 2
        assert abs(float(xs.float().mean()) - 256 * a["center"][0]) < 1  # nothing is cut off at the edge
        x, y = xs.float() - xs.float().mean(), ys.float() - ys.float().mean()
        slanted += abs(float((x * y).mean())) > 0.1 * float((x.square().mean() * y.square().mean()).sqrt())
    assert slanted > 150


def test_a_turned_ellipse_does_not_change_the_other_shapes():
    config = dict(shape_types=("RECTANGLE", "TRIANGLE"))
    assert torch.equal(_one_shape(**config)[0], _one_shape(turned_ellipses=0.5, **config)[0])
