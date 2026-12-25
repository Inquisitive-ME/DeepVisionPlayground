"""Render an animation's parts side by side and join them into one video, and optionally a GIF.

    python -m animations.render how_far_a_model_sees
    python -m animations.render how_far_a_model_sees --draft --parts Trace Sees
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from manim import ManimColor
from PIL import Image

from animations.plates import BG, DARK, INK, UNKNOWN

HERE = Path(__file__).parent
OUT = HERE / "out"
BASE = [ManimColor(BG).to_int_rgb(), UNKNOWN, DARK, ManimColor(INK).to_int_rgb()]  # always in a GIF's palette
QUALITY = {"draft": ("l", 15, "480p15"), "final": ("h", 30, "1080p30")}


def render(name: str, part: str, quality: str, reuse: bool) -> Path:
    flag, fps, folder = QUALITY[quality]
    media = OUT / "parts" / part  # one folder each: parallel renders would clash in Manim's cache of text
    clip = media / "videos" / name / folder / f"{part}.mp4"
    if reuse and clip.exists():
        return clip
    subprocess.run([sys.executable, "-m", "manim", "render", "--quality", flag, "--fps", str(fps), "--media_dir",
                    str(media), "--progress_bar", "none", "--verbosity", "WARNING", str(HERE / f"{name}.py"), part],
                   check=True)
    return clip


def sound(clips: list[Path], rate: int = 48000) -> np.ndarray | None:
    """The sound of all clips in a row, with silence where a clip has none. None if no clip has any."""
    found, some = [], False
    for clip in clips:
        with av.open(str(clip)) as src:
            video = src.streams.video[0]
            samples = np.zeros((2, round(video.frames / float(video.average_rate or 30) * rate)), np.float32)
            some |= bool(src.streams.audio)
            resampler = av.AudioResampler("fltp", "stereo", rate)
            for frame in src.decode(audio=0) if src.streams.audio else ():
                for part in resampler.resample(frame):
                    start = round(float((part.pts or 0) * part.time_base) * rate)
                    new = part.to_ndarray()[:, max(0, -start):]
                    room = samples[:, max(0, start):][:, :new.shape[1]]
                    room[:] = new[:, :room.shape[1]]
        found.append(samples)
    return np.concatenate(found, axis=1) if some else None


def join(clips: list[Path], out: Path) -> None:
    samples = sound(clips)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
        listing.writelines(f"file '{c}'\n" for c in clips)
        listing.flush()
        with av.open(listing.name, format="concat", options={"safe": "0"}) as src, av.open(str(out), "w") as dst:
            stream = dst.add_stream_from_template(src.streams.video[0])
            if samples is not None:
                voice = dst.add_stream("aac", rate=48000, layout="stereo")
                whole = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples), "fltp", "stereo")
                whole.sample_rate, whole.pts, whole.time_base = 48000, 0, Fraction(1, 48000)
                spoken = [*voice.encode(whole), *voice.encode(None)]
            else:
                spoken = []
            for packet in src.demux(video=0):
                if packet.dts is not None:
                    while spoken and spoken[0].dts * spoken[0].time_base <= packet.dts * packet.time_base:
                        dst.mux(spoken.pop(0))
                    packet.stream = stream
                    dst.mux(packet)
            dst.mux(spoken)


def gif(clips: list[Path], out: Path, width: int, fps: int, colors: int = 96, noise: int = 12,
        settled: int = 4) -> None:
    """Keep it small: one palette, and a pixel that changes by less than ``noise`` stays as it was until it settles.

    Even then it is only updated if it is ``settled`` levels off: lower is larger, but leaves no faint ghosts.
    """
    size, frames = (width, width * 9 // 16), []
    held = last = np.zeros((size[1], size[0], 3), np.int16)
    for clip in clips:
        with av.open(str(clip)) as src:
            step = float(src.streams.video[0].average_rate or fps) / fps
            for i, frame in enumerate(src.decode(video=0)):
                if int(i / step) != int((i - 1) / step) or i == 0:
                    new = np.asarray(frame.to_image().resize(size, Image.Resampling.LANCZOS), np.int16)
                    off, moved = (abs(new - old).max(axis=-1, keepdims=True) for old in (held, last))
                    held, last = np.where((off >= noise) | ((off >= settled) & (moved < 2)), new, held), new
                    frames.append(Image.fromarray(held.astype(np.uint8)))
    # count each color by the root of its area, or the dark background would take the whole palette
    seen = np.concatenate([np.asarray(f).reshape(-1, 3) for f in frames[::max(1, len(frames) // 40)]])
    found, count = np.unique(seen // 6 * 6 + 3, axis=0, return_counts=True)
    weighted = np.repeat(found, np.ceil(np.sqrt(count)).astype(int), axis=0).astype(np.uint8)
    far = np.min([abs(weighted - np.array(c)).max(axis=1) for c in BASE], axis=0) > 8
    picked = Image.fromarray(weighted[far][None]).quantize(colors - len(BASE)).getpalette() or []
    palette = Image.new("P", (1, 1))
    palette.putpalette([v for c in BASE for v in c] + picked[:3 * (colors - len(BASE))])
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    small[0].save(out, save_all=True, append_images=small[1:], duration=1000 // fps, loop=0, optimize=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="An animation file in this folder, without .py")
    p.add_argument("--draft", action="store_true", help="Small and fast, for previewing")
    p.add_argument("--parts", nargs="+", help="Only these scenes (default: all of the file's PARTS)")
    p.add_argument("--reuse", action="store_true", help="Keep parts that are already rendered, even if outdated")
    p.add_argument("--gif", type=Path, help="Also write a GIF here")
    p.add_argument("--gif-parts", nargs="+", help="Only these scenes in the GIF")
    p.add_argument("--gif-clean", action="store_true", help="No faint ghosts in dark areas, for about 25%% more bytes")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()

    names = args.parts or [part.__name__ for part in importlib.import_module(f"animations.{args.name}").PARTS]
    quality = "draft" if args.draft else "final"
    with ThreadPoolExecutor(args.jobs) as pool:
        clips = dict(zip(names, pool.map(lambda part: render(args.name, part, quality, args.reuse), names)))
    video = OUT / f"{args.name}{'_draft' if args.draft else ''}.mp4"
    join(list(clips.values()), video)
    print(f"wrote {video}")
    if args.gif:
        gif([clips[n] for n in args.gif_parts or names], args.gif, width=720, fps=8,
            **({"noise": 8, "settled": 1} if args.gif_clean else {}))
        print(f"wrote {args.gif} ({args.gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
