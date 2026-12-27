
import os
import json
import asyncio
import mimetypes
from pathlib import Path
from uuid import uuid4

import httpx


class ModelNotConfigured(Exception):
    pass


class VideoModelAdapter:
    def __init__(self):
        self.model_name = "Wan 2.2 I2V 14B"

        self.space_url = (
            "https://ridinthatjawn-wan-2-2-i2v-14b-custom-lora.hf.space"
        )

        self.token = os.getenv("HF_TOKEN")

        if not self.token:
            raise ModelNotConfigured(
                "HF_TOKEN is missing from server environment."
            )

        self.headers = {
            "X-HF-Authorization": f"Bearer {self.token}"
        }

        self.timeout = httpx.Timeout(
            900.0,
            connect=30.0
        )

    async def upload_image(self, client, image_path):
        image_path = Path(image_path)

        if not image_path.exists():
            raise ModelNotConfigured(
                "Reference image file was not found."
            )

        content_type = (
            mimetypes.guess_type(image_path.name)[0]
            or "image/jpeg"
        )

        with image_path.open("rb") as image_file:
            response = await client.post(
                f"{self.space_url}/gradio_api/upload",
                headers=self.headers,
                files={
                    "files": (
                        image_path.name,
                        image_file,
                        content_type
                    )
                }
            )

        response.raise_for_status()

        uploaded = response.json()

        if not uploaded or not isinstance(uploaded, list):
            raise ModelNotConfigured(
                "Hugging Face image upload failed."
            )

        return {
            "path": uploaded[0],
            "meta": {
                "_type": "gradio.FileData"
            },
            "orig_name": image_path.name
        }

    async def submit_generation(self, client, image_data, prompt, duration):
        payload = {
            "input_image": image_data,
            "last_image": None,
            "prompt": prompt,
            "steps": 6,
            "negative_prompt": (
                "cartoon, anime, illustration, CGI, "
                "unrealistic face, distorted body, "
                "low quality, blurry, flickering"
            ),
            "duration_seconds": float(duration),
            "guidance_scale": 5.0,
            "guidance_scale_2": 5.0,
            "seed": 0,
            "randomize_seed": True,
            "quality": 5,
            "scheduler": "FlowMatchEulerDiscrete",
            "flow_shift": 5.0,
            "frame_multiplier": "16",
            "safe_mode": False,
            "speed_preset": "Built-in Lightning · 6 steps (balanced)",
            "speed_high_scale": 1.0,
            "speed_low_scale": 1.0,
            "my1_repo": "",
            "my2_repo": "",
            "my3_repo": "",
            "my4_repo": "",
            "my5_repo": "",
            "video_component": True
        }

        response = await client.post(
            f"{self.space_url}/gradio_api/call/v2/generate_video",
            headers=self.headers,
            json=payload
        )

        response.raise_for_status()

        result = response.json()
        event_id = result.get("event_id")

        if not event_id:
            raise ModelNotConfigured(
                "Hugging Face did not return an event ID."
            )

        return event_id

    async def wait_for_result(self, client, event_id):
        url = (
            f"{self.space_url}/gradio_api/call/"
            f"generate_video/{event_id}"
        )

        async with client.stream(
            "GET",
            url,
            headers=self.headers
        ) as response:

            response.raise_for_status()

            current_event = None

            async for line in response.aiter_lines():

                if line.startswith("event:"):
                    current_event = line[6:].strip()

                elif line.startswith("data:"):
                    data = line[5:].strip()

                    if current_event == "complete":
                        return json.loads(data)

                    if current_event == "error":
                        raise ModelNotConfigured(
                            f"Wan 2.2 generation failed: {data}"
                        )

        raise ModelNotConfigured(
            "Video generation ended without a result."
        )

    async def save_video(self, client, result):
        if not isinstance(result, list):
            raise ModelNotConfigured(
                "Unexpected video result format."
            )

        candidates = []

        def collect_urls(item):
            if isinstance(item, dict):
                if item.get("url"):
                    candidates.append(item["url"])

                for value in item.values():
                    collect_urls(value)

            elif isinstance(item, list):
                for value in item:
                    collect_urls(value)

        collect_urls(result)

        if not candidates:
            raise ModelNotConfigured(
                "No video URL was found in the model response."
            )

        selected_url = None

        for candidate in candidates:
            if candidate.startswith("/"):
                candidate = self.space_url + candidate

            check = await client.get(
                candidate,
                headers=self.headers
            )

            if check.is_success:
                content_type = check.headers.get(
                    "content-type", ""
                ).lower()

                if (
                    content_type.startswith("video/")
                    or candidate.lower().split("?")[0].endswith(
                        (".mp4", ".webm", ".mov")
                    )
                ):
                    selected_url = candidate
                    break

        if not selected_url:
            selected_url = candidates[0]

            if selected_url.startswith("/"):
                selected_url = self.space_url + selected_url

        response = await client.get(
            selected_url,
            headers=self.headers
        )

        response.raise_for_status()

        content_type = response.headers.get(
            "content-type", ""
        ).lower()

        if not content_type.startswith("video/"):
            raise ModelNotConfigured(
                "The returned file could not be verified as a video."
            )

        output_dir = Path("generated_videos")
        output_dir.mkdir(exist_ok=True)

        output_path = output_dir / f"{uuid4()}.mp4"
        output_path.write_bytes(response.content)

        return str(output_path)

    async def generate_video(
        self,
        prompt,
        aspect_ratio="9:16",
        duration=5,
        reference_image=None,
        reference_audio=None
    ):
        if not prompt or not prompt.strip():
            raise ModelNotConfigured("Prompt is required.")

        if not reference_image:
            raise ModelNotConfigured(
                "Wan 2.2 Image-to-Video requires a reference image."
            )

        if reference_audio:
            raise ModelNotConfigured(
                "Reference audio is not supported by this Wan 2.2 integration yet."
            )

        if aspect_ratio not in ["9:16", "16:9", "1:1"]:
            raise ModelNotConfigured("Invalid aspect ratio.")

        if duration < 4 or duration > 8:
            raise ModelNotConfigured("Duration must be 4 to 8 seconds.")

        async with httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=True
        ) as client:

            image_data = await self.upload_image(
                client,
                reference_image
            )

            event_id = await self.submit_generation(
                client,
                image_data,
                prompt,
                duration
            )

            result = await self.wait_for_result(
                client,
                event_id
            )

            video_path = await self.save_video(
                client,
                result
            )

            return {
                "status": "completed",
                "model": self.model_name,
                "video_path": video_path,
                "message": "Video generated successfully."
            }
