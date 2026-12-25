# Contributing to Stick Tales Engine

Thanks for helping make stick-figure storytelling easier for everyone!

## Ways to contribute

- **Bug reports** — include your OS, Python version, the exact command, and the error output. A contact sheet (`--preview`) showing the problem helps a lot.
- **New backgrounds, props and character presets** — kitchens, schools, parks, pets, grandparents… small, self-contained drawing functions are easiest to review.
- **Example stories** — original short stories built on the engine, with the beats documented like `examples/story.json`.
- **Docs** — clearer install steps for your platform, tutorials, translations.

## Ground rules

- **Original work only.** Don't submit other creators' characters, dialogue, lyrics, music, artwork or traced frames. Format inspiration is fine; copying content is not.
- **No binary assets** (images, audio samples, fonts) unless you made them and they're MIT-compatible. Prefer generating visuals/audio in code, like the rest of the engine.
- **Keep it dependency-light.** Pillow + NumPy + ffmpeg is the stack; discuss before adding a new dependency.
- **Test before you PR:** run `python -m stick_tales --preview` and eyeball the contact sheet; if you touched timing/audio, do a full render and watch it once.

## Pull requests

1. Fork, branch from `main`.
2. Keep changes focused — one feature or fix per PR.
3. Describe what changed and how you tested it; attach the contact sheet or a short clip if visuals changed.
4. By contributing, you agree your contribution is licensed under the MIT License (see `LICENSE`).

## Code style

- Plain, readable Python; small helper functions over clever one-liners.
- Timing in seconds, positions in the 1080×1920 design space (the renderer supersamples internally).
- Comment the *why* of a keyframe or easing choice, not the what.

Be kind — see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
