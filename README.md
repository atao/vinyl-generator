# Spinning Vinyl Generator

Turn a square cover into an animated vinyl record: video, GIF or still image,
from a local web page or the command line.

## Features

- Spinning record with fixed light reflections, 33⅓ or 45 RPM
- The record and shadows are drawn by code: no image assets
- Record label from your image, or made from the cover
- MP4, WebM, GIF and PNG outputs
- Formats for Instagram, Stories / Reels / TikTok / Shorts, YouTube and wide link posts
- Optional audio, with two synthesised needle drop sounds
- Blurred cover, white or coloured background
- Titles, curved text and track list, with installed or uploaded fonts

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.10+ and the dependencies
- [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) available on the `PATH`

Installed fonts are listed with fontconfig (`fc-list`). Without it, upload a font
or use Pillow's built-in one. Developed and tested on Linux.

## Web page

```bash
uv run web.py
```

Then open http://127.0.0.1:8765. The server only listens on your computer.
Uploaded and generated files are temporary: download your results before stopping it.

## Command line

```bash
uv run vinyl.py cover.jpg --audio track.mp3 --needle -o mp4 gif -f vertical
```

`uv run vinyl.py -h` lists every option.

## Sounds

The two needle drop sounds are synthesised by `vinyl.py`. Copies are in
[`sounds/`](sounds/) so you can listen to them:
[rich](sounds/needle-drop-rich.wav), [simple](sounds/needle-drop-simple.wav).

## Content

Only use covers, audio and fonts that you have the right to use.

## License

[MIT](LICENSE)
