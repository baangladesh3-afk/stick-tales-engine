# Stick Tales Engine

**Make short, emotional stick-figure family stories with code — no drawing tablet, no video editor, no stock assets.**

Stick Tales Engine renders a complete vertical animated short (1080×1920, 30fps) frame by frame in pure Python: articulated stick characters with real animation principles, a layered home interior, dynamic camera work, and fully synthesized music and cartoon sound effects. Everything you see and hear is generated from code, so there are no samples, no fonts to license for the artwork, and no copyrighted assets in the output.

![Example story: MOM'S CAKE!!](docs/cover.jpg)

## The example story — "MOM'S CAKE!!"

LIL BRO carries Mom's birthday cake down the stairs, slips on a banana peel, BIG BRO dives across the room, and MOM catches the cake while both brothers land in the laundry basket. 33 seconds, hook in the first frame, dialogue in speech bubbles, confetti finale. The beats are documented in [`examples/story.json`](examples/story.json).

## Features

- **Articulated characters** — MOM (pink dress + bow), BIG BRO (blue hoodie + cap), LIL BRO (yellow tee), with blinking, eye-tracking, expressive faces and layered depth
- **Real animation principles** — anticipation, squash & stretch, follow-through and velocity-driven secondary motion (dress sway, bow/hair flop, hoodie drawstrings, candle flames, flying laundry)
- **Easing library** — Catmull-Rom curves, cubic/back/elastic easings, smoothstep variants
- **Layered parallax interior** — moonlit window, volumetric light, staircase with runner and balusters, portraits, plants, lamp glow, hardwood floor and rug
- **Dynamic camera** — smooth tracking, zoom punches, subtle tilt, damped impact shake
- **2× supersampling** — renders at 2160×3840 and downscales for crisp anti-aliased lines
- **Synthesized audio** — music and cartoon SFX generated with NumPy (marimba, e-piano, boings, pops, sparkles); no narration, no samples
- **Fast preview mode** — renders a 12-frame contact sheet and cover image so you can check a story before the full render
- **Multiprocess rendering** piped straight into ffmpeg

## Requirements

- Python 3.10+
- [ffmpeg](https://ffmpeg.org/) on your PATH (full render only; preview mode doesn't need it)
- Python packages: Pillow, NumPy (see `requirements.txt`)
- A bold sans font for hook/dialogue text — Noto Sans Black/Bold is used if found; DejaVu Sans Bold also works. Point `STICK_TALES_FONT_DIR` at a folder containing the fonts if they live somewhere unusual.

## Install

```bash
git clone https://github.com/baangladesh3-afk/stick-tales-engine.git
cd stick-tales-engine
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## Usage

Fast check first — contact sheet + cover, no ffmpeg needed:

```bash
python -m stick_tales --preview
# or: python examples/moms_cake.py --preview
```

Full render (33s, 990 frames; a few minutes on a typical laptop):

```bash
python -m stick_tales --output output
```

This writes:

- `output/moms-cake.mp4` — the finished vertical video with audio
- `output/moms-cake-cover.jpg` — cover/thumbnail frame
- `output/work/contact-sheet.jpg` — 12 key frames for a quick visual check
- `output/work/audio.wav` — the synthesized soundtrack

`--output` defaults to `./output`, or set the `STICK_TALES_OUTPUT` environment variable. Run `python -m stick_tales --help` for all options.

## Make your own story

Today the example story is expressed in code in [`stick_tales/engine.py`](stick_tales/engine.py): character rigs, easing helpers, background layers, camera and audio synthesis are all reusable pieces. Fork it, move the keyframes, change the dialogue bubbles, recolor the characters — the hook text, labels and end card are plain strings in the render code.

On the roadmap:

- [ ] Data-driven story format (describe beats/characters in JSON, like `examples/story.json`)
- [ ] More character presets and props (school, kitchen, park backgrounds)
- [ ] Optional voice-over track mixing
- [ ] 16:9 landscape output
- [ ] Example gallery with rendered previews

## Project layout

```
stick_tales/
  __init__.py
  __main__.py        # python -m stick_tales
  engine.py          # characters, easing, background, camera, audio, renderer
examples/
  moms_cake.py       # run the example story
  story.json         # the example story's beats, documented
docs/
  cover.jpg          # example cover frame
```

## Development

Smoke tests check that the package imports, the example story is well-formed, and the CLI answers `--help`. They run automatically on every push and pull request:

```bash
python -m unittest discover -s tests -v
```

## Contributing

Bug reports, new backgrounds/props, character presets and story examples are very welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Please keep contributions original: don't submit other creators' characters, dialogue, music or artwork.

## License

MIT — see [LICENSE](LICENSE). Videos you render with this engine are yours to publish.

---

*Built by AJ. If Stick Tales helps you make a story, a star on the repo means a lot.*
