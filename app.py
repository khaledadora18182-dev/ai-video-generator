
import os
import re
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

VIDEO_STYLES = {
    "Realistic Cinematic": (
        "Photorealistic live-action film, realistic human appearance, "
        "natural movement, detailed environments, cinematic lighting."
    ),
    "3D Animation": (
        "High-quality 3D animated movie, expressive characters, "
        "detailed 3D environments, smooth cinematic animation."
    ),
    "Anime": (
        "High-quality anime visual style, expressive characters, "
        "beautiful anime backgrounds, cinematic animation."
    ),
    "2D Cartoon": (
        "High-quality 2D cartoon animation, expressive characters, "
        "stylized environments, smooth animation."
    )
}

MOODS = [
    "Dramatic",
    "Mysterious",
    "Emotional",
    "Epic",
    "Dark",
    "Peaceful",
    "Suspenseful",
    "Adventurous"
]

CAMERA_STYLES = [
    "Automatic cinematic camera",
    "Wide establishing shot",
    "Close-up shot",
    "Medium shot",
    "Low-angle shot",
    "High-angle shot",
    "Tracking camera movement",
    "Slow cinematic camera movement"
]


def create_scene_prompts(story, character, style, mood, camera):
    story = (story or "").strip()
    character = (character or "").strip()

    if len(story) < 10:
        raise gr.Error(
            "Please describe your story in at least 10 characters."
        )

    if not character:
        character = (
            "A consistent main character whose face, age, "
            "hair, clothing and appearance remain identical."
        )

    style_description = VIDEO_STYLES.get(
        style, VIDEO_STYLES["Realistic Cinematic"]
    )

    prompts = []

    for number, beat in enumerate(SCENE_BEATS, start=1):
        prompt = (
            f"Scene {number} of an eight-scene connected story. "
            f"Overall story: {story}. "
            f"Main character: {character}. "
            f"Scene direction: {beat} "
            f"Visual style: {style_description} "
            f"Emotional mood: {mood}. "
            f"Camera direction: {camera}. "
            "Maintain the same character identity, face, age, "
            "hairstyle, clothing and physical appearance in every scene. "
            "Use coherent action, detailed environments, "
            "professional composition and smooth natural movement. "
            "Make this scene visually connected to the overall story."
        )

        prompts.append(f"SCENE {number}\n{prompt}")

    all_prompts = "\n\n".join(prompts)

    return (
        all_prompts,
        "Scene 1",
        prompts[0].split("\n", 1)[1],
        "Eight scene prompts created successfully."
    )


def get_scene_text(all_prompts, scene_number):
    if not all_prompts:
        raise gr.Error("Create your scene prompts first.")

    match = re.search(r"\d+", str(scene_number))

    if not match:
        raise gr.Error("Please select a valid scene.")

    selected_number = int(match.group())

    for block in re.split(
        r"\n(?=SCENE \d+\n)", all_prompts.strip()
    ):
        if block.startswith(f"SCENE {selected_number}\n"):
            return block.split("\n", 1)[1]

    raise gr.Error("Selected scene was not found.")


def load_scene(all_prompts, scene_number):
    return get_scene_text(all_prompts, scene_number)


def save_scene(all_prompts, scene_number, edited_prompt):
    if not all_prompts:
        raise gr.Error("Create your scene prompts first.")

    if len((edited_prompt or "").strip()) < 10:
        raise gr.Error("Please enter a more detailed scene prompt.")

    match = re.search(r"\d+", str(scene_number))

    if not match:
        raise gr.Error("Please select a valid scene.")

    selected_number = int(match.group())
    updated_blocks = []
    found = False

    for block in re.split(
        r"\n(?=SCENE \d+\n)", all_prompts.strip()
    ):
        if block.startswith(f"SCENE {selected_number}\n"):
            updated_blocks.append(
                f"SCENE {selected_number}\n{edited_prompt.strip()}"
            )
            found = True
        else:
            updated_blocks.append(block)

    if not found:
        raise gr.Error("Selected scene was not found.")

    return (
        "\n\n".join(updated_blocks),
        f"Scene {selected_number} saved successfully."
    )


def enhance_scene(prompt, style, mood, camera):
    prompt = (prompt or "").strip()

    if len(prompt) < 10:
        raise gr.Error("Select or enter a scene prompt first.")

    # Remove an earlier enhancement before applying a new one.
    marker = "VISUAL ENHANCEMENT:"
    if marker in prompt:
        prompt = prompt.split(marker)[0].strip()

    style_description = VIDEO_STYLES.get(
        style, VIDEO_STYLES["Realistic Cinematic"]
    )

    enhancement = (
        f"{marker} {style_description} "
        f"Atmosphere: {mood}. "
        f"Camera: {camera}. "
        "Improve visual storytelling with a clear main subject, "
        "strong foreground and background separation, "
        "rich environmental details, realistic lighting behavior, "
        "balanced composition, coherent movement, "
        "professional cinematic framing and smooth camera motion. "
        "Avoid unnecessary objects, visual clutter, distorted faces, "
        "inconsistent clothing and sudden scene changes."
    )

    return prompt + "\n\n" + enhancement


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
def generate_scene(prompt, steps, guidance, history):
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
        tempfile.gettempdir(),
        f"scene-{uuid.uuid4().hex}.mp4"
    )

    export_to_video(frames, output_path, fps=8)

    updated_history = list(history or [])
    updated_history.append(output_path)

    return (
        output_path,
        "Scene generated successfully.",
        updated_history,
        updated_history
    )


with gr.Blocks(title="AI Video Generator") as demo:

    generation_history = gr.State([])

    gr.Markdown("# AI Video Generator")

    gr.Markdown(
        "Create cinematic stories with multiple scenes, "
        "editable prompts and different visual styles."
    )

    gr.Markdown("## 1. Story Planner")

    story_input = gr.Textbox(
        label="Describe your complete story",
        placeholder=(
            "An explorer discovers a hidden ancient Egyptian tomb..."
        ),
        lines=3
    )

    character_input = gr.Textbox(
        label="Main Character Description",
        placeholder=(
            "A 35-year-old archaeologist with short black hair, "
            "brown eyes and a beige jacket..."
        ),
        lines=3
    )

    with gr.Row():
        style_input = gr.Dropdown(
            choices=list(VIDEO_STYLES.keys()),
            value="Realistic Cinematic",
            label="Visual Style"
        )

        mood_input = gr.Dropdown(
            choices=MOODS,
            value="Dramatic",
            label="Story Mood"
        )

    camera_input = gr.Dropdown(
        choices=CAMERA_STYLES,
        value="Automatic cinematic camera",
        label="Camera Direction"
    )

    plan_button = gr.Button(
        "Create 8 Scene Prompts",
        variant="primary"
    )

    scene_prompts = gr.Textbox(
        label="Complete Story - 8 Scene Prompts",
        lines=20
    )

    planner_status = gr.Textbox(
        label="Planner Status",
        interactive=False
    )

    gr.Markdown("## 2. Scene Editor")

    scene_selector = gr.Dropdown(
        choices=[f"Scene {i}" for i in range(1, 9)],
        value="Scene 1",
        label="Select a scene to edit"
    )

    scene_editor = gr.Textbox(
        label="Selected Scene Prompt",
        lines=8
    )

    with gr.Row():
        load_button = gr.Button("Load Selected Scene")
        save_button = gr.Button("Save Scene Changes")
        enhance_button = gr.Button("Enhance Prompt")

    editor_status = gr.Textbox(
        label="Editor Status",
        interactive=False
    )

    plan_button.click(
        fn=create_scene_prompts,
        inputs=[
            story_input,
            character_input,
            style_input,
            mood_input,
            camera_input
        ],
        outputs=[
            scene_prompts,
            scene_selector,
            scene_editor,
            planner_status
        ]
    )

    load_button.click(
        fn=load_scene,
        inputs=[scene_prompts, scene_selector],
        outputs=scene_editor
    )

    scene_selector.change(
        fn=load_scene,
        inputs=[scene_prompts, scene_selector],
        outputs=scene_editor
    )

    save_button.click(
        fn=save_scene,
        inputs=[
            scene_prompts,
            scene_selector,
            scene_editor
        ],
        outputs=[
            scene_prompts,
            editor_status
        ]
    )

    enhance_button.click(
        fn=enhance_scene,
        inputs=[
            scene_editor,
            style_input,
            mood_input,
            camera_input
        ],
        outputs=scene_editor
    )

    gr.Markdown("## 3. Generate Your Video Scene")

    with gr.Row():
        with gr.Column():
            generation_prompt = gr.Textbox(
                label="Final Generation Prompt",
                lines=7,
                placeholder="Paste or edit your selected scene prompt here..."
            )

            copy_scene_button = gr.Button(
                "Use Edited Scene for Generation"
            )

            steps = gr.Slider(
                minimum=20,
                maximum=40,
                value=30,
                step=1,
                label="Quality Steps"
            )

            guidance = gr.Slider(
                minimum=3.0,
                maximum=8.0,
                value=5.0,
                step=0.5,
                label="Prompt Guidance"
            )

            generate_button = gr.Button(
                "Generate Video Scene",
                variant="primary"
            )

            generation_status = gr.Textbox(
                label="Generation Status",
                interactive=False
            )

        with gr.Column():
            video_output = gr.Video(
                label="Generated Video",
                format="mp4"
            )

    copy_scene_button.click(
        fn=lambda prompt: prompt,
        inputs=scene_editor,
        outputs=generation_prompt
    )

    generate_button.click(
        fn=generate_scene,
        inputs=[
            generation_prompt,
            steps,
            guidance,
            generation_history
        ],
        outputs=[
            video_output,
            generation_status,
            generation_history,
            gr.Gallery(
                label="Generation History",
                columns=2,
                height=300
            )
        ]
    )

    gr.Markdown(
        """
        ## 4. Video Production

        - Create eight connected scene prompts.
        - Edit or enhance individual scenes.
        - Generate only the scenes you need.
        - Download completed scenes individually.
        - Combine the completed clips into a 45-second video
          in the next production stage.

        **Important:** Free GPU availability is limited.
        Generating all eight scenes may require multiple sessions.
        """
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch()
