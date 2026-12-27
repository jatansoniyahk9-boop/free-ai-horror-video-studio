class ModelNotConfigured(Exception):
    pass


class VideoModelAdapter:
    def __init__(self):
        self.model_name = "Not connected"

    async def generate_video(
        self,
        prompt,
        aspect_ratio="9:16",
        duration=5,
        reference_image=None,
        reference_audio=None
    ):
        raise ModelNotConfigured(
            "No free video generation model is connected yet."
        )
