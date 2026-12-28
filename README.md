
---
title: AI Video Generator
emoji: 🎬
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# AI Video Generator

A beginner-friendly, open-source text-to-video starter project.

## What this first version does

- Generates one short AI video scene from a text prompt.
- Uses the open CogVideoX-2B model through Hugging Face Diffusers.
- Runs on Hugging Face Spaces ZeroGPU (shared, limited free GPU access).
- Includes a local FFmpeg-based script to combine generated scenes into a 45-second MP4.

## Important free-tier limitations

- GitHub stores the source code; GitHub Pages cannot run the AI model because it only hosts static websites.
- The AI app runs separately on a Hugging Face Gradio Space.
- ZeroGPU free accounts currently have a limited daily GPU allowance and queues. Quota and eligibility can change.
- One generated scene is approximately six seconds. A 45-second video needs at least eight scenes.
- The free quota may not be enough to generate eight scenes in one day. This project does not promise unlimited or guaranteed daily generations.
- This is a starter implementation. Model loading, dependency versions, and generation time can change as hosted services evolve.

## Part 1 — Create your GitHub repository

1. Create a free account at https://github.com/
2. Choose **New repository**.
3. Name it `ai-video-generator`.
4. Choose **Public** and create the repository.
5. Download this project ZIP, extract it, and upload `app.py`, `requirements.txt`, `assemble.py`, and `README.md` to the repository.

You can upload files using the GitHub website: open your repository, choose **Add file → Upload files**, select the extracted files, and commit.

## Part 2 — Create the free AI app

1. Create an account at https://huggingface.co/join
2. Open https://huggingface.co/new-space
3. Choose **Gradio** as the Space SDK.
4. Name it `ai-video-generator`.
5. Select **ZeroGPU** as the hardware if the option is available to your account.
6. Create the Space.
7. Upload `app.py` and `requirements.txt` from this project to the Space.
8. Wait for the Space to build. Open its **App** tab.

ZeroGPU hosting eligibility has requirements, including an account in good standing and account age. If ZeroGPU is not offered, do not select paid hardware; wait until eligible or use an existing public ZeroGPU demo for testing.

## Part 3 — Generate scenes

1. Open your Space's App tab.
2. Enter a detailed scene prompt.
3. Keep the initial settings at 20 steps and guidance 6.
4. Click **Generate one scene**.
5. Download the MP4.
6. Repeat for at least eight different scenes.

Example connected scene prompts:

1. "A cinematic aerial view of a futuristic city at sunrise, golden light reflecting on glass skyscrapers."
2. "A smooth camera move between the futuristic city's glass towers, flying cars passing in the distance."
3. "A busy elevated train gliding above a green park in the same futuristic city."
4. "A close view of people walking through a bright modern street market in the futuristic city."
5. "A rooftop garden overlooking the city, trees moving gently in the breeze."
6. "A sleek electric vehicle driving along a bridge above the city."
7. "A panoramic view of the skyline as warm evening lights begin to glow."
8. "A final wide cinematic view of the futuristic city at dusk, glowing towers under a purple sky."

## Part 4 — Combine scenes into a 45-second video

Install Python from https://www.python.org/downloads/ if needed. Open a terminal in the extracted project folder and run:

```bash
python -m pip install imageio-ffmpeg
```

Put the eight downloaded MP4 files in the project folder, then run:

**Vertical video (TikTok / Reels / Shorts):**
```bash
python assemble.py --format vertical scene1.mp4 scene2.mp4 scene3.mp4 scene4.mp4 scene5.mp4 scene6.mp4 scene7.mp4 scene8.mp4
```

**Horizontal video (YouTube):**
```bash
python assemble.py --format horizontal scene1.mp4 scene2.mp4 scene3.mp4 scene4.mp4 scene5.mp4 scene6.mp4 scene7.mp4 scene8.mp4
```

The script crops/pads scenes consistently, normalizes them to 24 fps, joins them, and trims the result to 45 seconds. It does not generate extra AI footage or add music/voiceover.

## License and usage

Check the model card and license for CogVideoX-2B before publishing or using generated videos commercially:
https://huggingface.co/THUDM/CogVideoX-2b
