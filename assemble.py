"""
Join eight or more generated scene MP4s into one 45-second video.

Usage:
    python assemble.py --format vertical scene1.mp4 scene2.mp4 ... scene8.mp4
    python assemble.py --format horizontal scene1.mp4 ... scene8.mp4

Requires:
    pip install imageio-ffmpeg
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg


def run(command):
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--format", choices=["vertical", "horizontal"], default="vertical"
    )
    parser.add_argument("--output", default="final-45-second-video.mp4")
    parser.add_argument("clips", nargs="+")
    args = parser.parse_args()

    if len(args.clips) < 8:
        parser.error("Please provide at least 8 scene clips (about 6 seconds each).")

    for clip in args.clips:
        if not Path(clip).is_file():
            parser.error(f"File not found: {clip}")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    width, height = (720, 1280) if args.format == "vertical" else (1280, 720)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        normalized = []

        for index, clip in enumerate(args.clips):
            target = temp / f"scene-{index:02d}.mp4"
            vf = (
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
                "setsar=1,fps=24"
            )
            run([
                ffmpeg, "-y", "-i", clip,
                "-vf", vf,
                "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p",
                str(target),
            ])
            normalized.append(target)

        concat_file = temp / "clips.txt"
        concat_file.write_text(
            "".join(f"file '{p.as_posix()}'\n" for p in normalized),
            encoding="utf-8",
        )

        run([
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-t", "45",
            "-c", "copy",
            args.output,
        ])

    print(f"Created: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
