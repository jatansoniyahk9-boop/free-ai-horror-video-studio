import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit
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

    def headers_for_url(self, url):
        base_host = urlsplit(self.space_url).netloc
        target_host = urlsplit(url).netloc

        if target_host == base_host:
            return self.headers

        return {}

    async def upload_image(self, client, image_path):
        image_path = Path(image_path)

        if not image_path.is_file():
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

        if (
            not isinstance(uploaded, list)
            or not uploaded
            or not isinstance(uploaded[0], str)
        ):
            raise ModelNotConfigured(
                "Hugging Face image upload returned an invalid response."
            )

        return {
            "path": uploaded[0],
            "meta": {
                "_type": "gradio.FileData"
            },
            "orig_name": image_path.name
        }

    async def submit_generation(
        self,
        client,
        image_data,
        prompt,
        duration
    ):
        payload = {
            "input_image": image_data,
            "last_image": image_data,
            "prompt": prompt,

            "steps": 6,

            "negative_prompt": (
                "cartoon, anime, illustration, CGI, "
                "unrealistic appearance, distorted face, "
                "deformed body, extra limbs, blurry, "
                "low quality, flickering, text, watermark"
            ),

            "duration_seconds": float(duration),

            "guidance_scale": 1.0,
            "guidance_scale_2": 1.0,

            "seed": 42,
            "randomize_seed": True,

            "quality": 6,

            "scheduler": "UniPCMultistep",
            "flow_shift": 3.0,
            "frame_multiplier": "16",

            "safe_mode": True,

            "speed_preset": (
                "Built-in Lightning · 6 steps (balanced)"
            ),

            "speed_high_scale": 1.0,
            "speed_low_scale": 1.0,

            "my1_repo": "",
            "my1_high": "(None)",
            "my1_hs": 1.0,
            "my1_low": "(None)",
            "my1_ls": 1.0,

            "my2_repo": "",
            "my2_high": "(None)",
            "my2_hs": 1.0,
            "my2_low": "(None)",
            "my2_ls": 1.0,

            "my3_repo": "",
            "my3_high": "(None)",
            "my3_hs": 1.0,
            "my3_low": "(None)",
            "my3_ls": 1.0,

            "my4_repo": "",
            "my4_high": "(None)",
            "my4_hs": 1.0,
            "my4_low": "(None)",
            "my4_ls": 1.0,

            "my5_repo": "",
            "my5_high": "(None)",
            "my5_hs": 1.0,
            "my5_low": "(None)",
            "my5_ls": 1.0,

            "video_component": True
        }

        response = await client.post(
            f"{self.space_url}/gradio_api/call/v2/generate_video",
            headers={
                **self.headers,
                "Content-Type": "application/json"
            },
            json=payload
        )

        response.raise_for_status()

        result = response.json()

        event_id = (
            result.get("event_id")
            if isinstance(result, dict)
            else None
        )

        if not event_id:
            raise ModelNotConfigured(
                "Hugging Face did not return a generation event ID."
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
                    current_event = line[len("event:"):].strip()

                elif line.startswith("data:"):
                    data = line[len("data:"):].strip()

                    if current_event == "complete":
                        try:
                            result = json.loads(data)
                        except json.JSONDecodeError as error:
                            raise ModelNotConfigured(
                                "Wan 2.2 returned unreadable result data."
                            ) from error

                        if (
                            not isinstance(result, list)
                            or len(result) < 2
                        ):
                            raise ModelNotConfigured(
                                "Wan 2.2 returned an incomplete result."
                            )

                        return result

                    if current_event == "error":
                        raise ModelNotConfigured(
                            f"Wan 2.2 generation failed: {data}"
                        )

        raise ModelNotConfigured(
            "Video generation ended without a completed result."
        )

    def get_file_url(self, file_data):
        if not isinstance(file_data, dict):
            return None

        url = file_data.get("url")

        if isinstance(url, str) and url.strip():
            return urljoin(
                self.space_url + "/",
                url.strip()
            )

        path = file_data.get("path")

        if isinstance(path, str) and path.strip():
            path = path.strip()

            if path.startswith(("http://", "https://")):
                return path

            return (
                f"{self.space_url}/gradio_api/file="
                f"{quote(path, safe='/')}"
            )

        return None

    async def save_video(self, client, result):
        if not isinstance(result, list) or len(result) < 2:
            raise ModelNotConfigured(
                "Unexpected Wan 2.2 result format."
            )

        # Output 1 is the download file.
        # Output 0 is the generated video preview.
        candidates = [
            self.get_file_url(result[1]),
            self.get_file_url(result[0])
        ]

        candidates = [
            url for url in candidates if url
        ]

        if not candidates:
            raise ModelNotConfigured(
                "Wan 2.2 did not return a video file URL or path."
            )

        output_dir = Path("generated_videos")
        output_dir.mkdir(parents=True, exist_ok=True)

        last_error = None

        for candidate in candidates:
            output_path = (
                output_dir / f"{uuid4()}.mp4"
            )

            prefix = bytearray()

            try:
                async with client.stream(
                    "GET",
                    candidate,
                    headers=self.headers_for_url(candidate)
                ) as response:

                    response.raise_for_status()

                    content_type = response.headers.get(
                        "content-type", ""
                    ).lower()

                    with output_path.open("wb") as output_file:

                        async for chunk in response.aiter_bytes():

                            if len(prefix) < 16:
                                prefix.extend(
                                    chunk[:16 - len(prefix)]
                                )

                            output_file.write(chunk)

                is_mp4 = (
                    len(prefix) >= 8
                    and prefix[4:8] == b"ftyp"
                )

                is_video = content_type.startswith("video/")

                if not (is_mp4 or is_video):
                    output_path.unlink(missing_ok=True)

                    last_error = (
                        "The returned file was not verified as a video."
                    )

                    continue

                return str(output_path.resolve())

            except Exception as error:
                output_path.unlink(missing_ok=True)
                last_error = str(error)

        raise ModelNotConfigured(
            f"Could not download the generated video. "
            f"{last_error or ''}"
        )

    async def generate_video(
        self,
        prompt,
        aspect_ratio="9:16",
        duration=5,
        reference_image=None,
        reference_audio=None
    ):
        if not prompt or not prompt.strip():
            raise ModelNotConfigured(
                "Prompt is required."
            )

        if not reference_image:
            raise ModelNotConfigured(
                "Wan 2.2 Image-to-Video requires a reference image."
            )

        if reference_audio:
            raise ModelNotConfigured(
                "Reference audio is not supported by this Wan 2.2 integration yet."
            )

        if aspect_ratio not in ["9:16", "16:9", "1:1"]:
            raise ModelNotConfigured(
                "Invalid aspect ratio."
            )

        if float(duration) < 4 or float(duration) > 8:
            raise ModelNotConfigured(
                "Duration must be 4 to 8 seconds."
            )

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
