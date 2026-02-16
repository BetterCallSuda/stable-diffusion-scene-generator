import os
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import json


class StableDiffusionImageGenerator:

    def __init__(
        self,
        model_name="stabilityai/stable-diffusion-2-1",
        output_dir="assets/generated"
    ):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            safety_checker=None
        )

        self.pipe = self.pipe.to(self.device)

        self.base_style = (
            "cinematic, ultra realistic, dramatic lighting, "
            "high detail, 9:16 vertical composition, mysterious atmosphere"
        )

    # -----------------------------------
    # Prompt Builder
    # -----------------------------------
    def build_prompt(self, visual_prompt):
        return f"{visual_prompt}, {self.base_style}"

    # -----------------------------------
    # Generate Single Image
    # -----------------------------------
    def generate_image(self, prompt):
        image = self.pipe(
            prompt=prompt,
            height=1920,
            width=1080,
            num_inference_steps=30,
            guidance_scale=7.5
        ).images[0]

        return image

    # -----------------------------------
    # Save Image
    # -----------------------------------
    def save_image(self, image, scene_id):
        path = os.path.join(self.output_dir, f"scene_{scene_id}.png")
        image.save(path)
        return path

    # -----------------------------------
    # Process Scene List
    # -----------------------------------
    def process_scenes(self, scenes):
        for scene in scenes:
            print(f"Generating image for Scene {scene['scene_id']}...")

            prompt = self.build_prompt(scene["visual_prompt"])
            image = self.generate_image(prompt)
            path = self.save_image(image, scene["scene_id"])

            scene["image_path"] = path

        return scenes



with open("script.json", "r", encoding="utf-8") as f:
    scenes = json.load(f)

print(f"Loaded {len(scenes)} scenes")

# Initialize generator
generator = StableDiffusionImageGenerator()

# ⚠️ TEST ONLY FIRST SCENE FIRST (avoid VRAM crash)
test_scenes = scenes[:1]

updated_scenes = generator.process_scenes(test_scenes)

# Save output
with open("scenes_with_images.json", "w", encoding="utf-8") as f:
    json.dump(updated_scenes, f, indent=2)