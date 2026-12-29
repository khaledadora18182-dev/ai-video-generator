
import os
import tempfile
import uuid

import gradio as gr
import spaces
import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

MODEL_ID = "THUDM/CogVideoX-2b"
pipe = None

SCENE_BEATS = [
    "Opening: establish the location and introduce the main character.",
    "Discovery: the character notices something unusual.",
    "Approach: the character moves closer to the discovery.",
    "First reveal: show the discovery clearly and dramatically.",
    "Complication: something unexpected changes the situation.",
    "Action: show the character responding to the challenge.",
    "Climax: create the most dramatic and visually impressive moment.",
    "Ending: finish with a memorable cinematic closing shot."
]


def create_scene_prompts(story, character):
    story = (story or "").strip()
    character = (character or "").strip()

    if len(story) < 10:
        raise gr.Error("Please describe your story in at least 10 characters.")

    if not character:
        character = "A consistent main character whose appearance remains identical throughout all scenes."

    prompts = []

    for number, beat in enumerate(SCENE_BEATS, start=1):
        prompt = (
            f"Scene {number} of an 8-scene cinematic story. "
            f"Overall story: {story}. "
            f"Main character: {character}. "
            f"Scene direction: {beat} "
            "Keep the exact same face, age, hairstyle, clothing, "
            "and physical appearance in every scene. "
            "Photorealistic, detailed environment, natural movement, "
            "cinematic lighting, smooth camera movement, coherent action."
        )
        prompts.append(f"SCENE {number}\n{prompt}")

    return "\n\n".join(prompts)


def get_pipeline():
    global pipe
    if pipe is None:
        pipe = CogVideoXPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
        )
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
    return pipe


@spaces.GPU(duration=120)
def generate_scene(prompt, steps, guidance):
    prompt = (prompt or "").strip()

    if len(prompt) < 10:
        raise gr.Error("Please enter a more detailed prompt.")

    generator = torch.Generator(device="cuda").manual_seed(
        int.from_bytes(os.urandom(4), "big")
    )

    model = get_pipeline()

    result = model(
        prompt=prompt,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        num_frames=49,
        generator=generator,
    )

    frames = result.frames[0]

    output_path = os.path.join(
        tempfile.gettempdir(), f"scene-{uuid.uuid4().hex}.mp4"
    )

    export_to_video(frames, output_path, fps=8)

    return output_path, "Scene generated successfully."


with gr.Blocks(title="AI Video Generator") as demo:

    gr.Markdown("# AI Video Generator")

    gr.Markdown(
        "Create eight connected cinematic scene prompts, then generate individual videos."
    )

    gr.Markdown("## Story-to-8-Scenes Planner")

    story_input = gr.Textbox(
        label="Describe your complete story",
        placeholder="An explorer discovers a hidden ancient Egyptian tomb...",
        lines=3,
    )

    character_input = gr.Textbox(
        label="Main Character Description",
        placeholder="A 35-year-old archaeologist with short black hair, brown eyes, and a beige jacket...",
        lines=3,
    )

    plan_button = gr.Button("Create 8 Scene Prompts")

    scene_prompts = gr.Textbox(
        label="Your 8 Connected Scene Prompts",
        lines=20,
    )

    plan_button.click(
        fn=create_scene_prompts,
        inputs=[story_input, character_input],
        outputs=scene_prompts,
    )

    gr.Markdown("## Generate a Video Scene")

    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(
                label="Describe your scene",
                lines=5,
            )

            steps = gr.Slider(
                minimum=20,
                maximum=40,
                value=30,
                step=1,
                label="Quality steps",
            )

            guidance = gr.Slider(
                minimum=3.0,
                maximum=8.0,
                value=5.0,
                step=0.5,
                label="Prompt guidance",
            )

            generate = gr.Button(
                "Generate one scene",
                variant="primary",
            )

            status = gr.Textbox(
                label="Status",
                interactive=False,
            )

        with gr.Column():
            video = gr.Video(
                label="Generated scene",
                format="mp4",
            )

    generate.click(
        fn=generate_scene,
        inputs=[prompt, steps, guidance],
        outputs=[video, status],
    )

    gr.Markdown(
        """
        ### Making a 45-second video

        1. Create eight connected scene prompts.
        2. Generate and download each scene separately.
        3. Combine the videos using the project's assembly instructions.

        Free GPU usage is limited. Generating all eight scenes may require
        multiple days of free GPU allowance.
        """
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch()
