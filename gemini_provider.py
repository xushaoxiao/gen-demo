"""
Gemini API provider

1. Gen Image from prompt or image and prompt.
2. Gen Video from images and prompt.
"""

import asyncio
import base64
import io
import json
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import vertexai
from google import genai
from google.cloud import storage
from google.genai import types
from google.oauth2 import service_account
from PIL import Image

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Gemini configuration
GEMINI_FLASH_IMAGE_MODEL = "gemini-2.5-flash-image"
GEMINI_FLASH_VIDEO_MODEL = "veo-3.1-fast-generate-preview"
# GEMINI_PROJECT_ID = "ca-biz-vypngh-y97n"
GEMINI_PROJECT_ID = os.getenv("GEMINI_PROJECT_ID", "ca-biz-vypngh-y97n")
GEMINI_LOCATION = os.getenv("GEMINI_LOCATION", "global")

# vertexai configuration
vertexai_config = os.getenv("VERTEXAI_CONFIG", "")
if not vertexai_config:
    raise ValueError("VERTEXAI_CONFIG is not set")

scopes = [
    "https://www.googleapis.com/auth/generative-language",
    "https://www.googleapis.com/auth/cloud-platform",
]

default_gen_image_content_config = types.GenerateContentConfig(
    temperature=1,
    top_p=0.95,
    max_output_tokens=32768,
    response_modalities=["IMAGE"],
    safety_settings=[
        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
        types.SafetySetting(
            category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"
        ),
        types.SafetySetting(
            category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"
        ),
        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
    ],
    image_config=types.ImageConfig(
        aspect_ratio="3:4",
    ),
)

extension_map = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}


def generate_image_filepath(mime_type: str) -> Path:
    """Generate unique filepath for image"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    extension = extension_map.get(mime_type, ".png")
    filepath = Path("gens") / "images" / f"gemini_image__{timestamp}{extension}"
    filepath.parent.mkdir(parents=True, exist_ok=True)
    return filepath


class GeminiProvider:
    """
    Gemini API provider
    """

    def __init__(self):
        self.output_dir = Path("gens") / "images"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        _config_decode = base64.b64decode(vertexai_config).decode()
        _config_json = json.loads(_config_decode)
        self.credentials = service_account.Credentials.from_service_account_info(
            info=_config_json, scopes=scopes
        )
        self.storage_client = storage.Client(credentials=self.credentials)

        # Initialize Gemini client
        self.project = GEMINI_PROJECT_ID
        self.model_image = GEMINI_FLASH_IMAGE_MODEL
        self.model_flash_video_model = GEMINI_FLASH_VIDEO_MODEL
        os.environ["GOOGLE_CLOUD_PROJECT"] = self.project
        os.environ["GOOGLE_CLOUD_LOCATION"] = GEMINI_LOCATION
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

        vertexai.init(
            project=self.project, location=GEMINI_LOCATION, credentials=self.credentials
        )
        self.genai_client = genai.Client(vertexai=True, credentials=self.credentials)

    async def _extract_response_data(
        self, response, file_path: Optional[str] = None
    ) -> tuple[Optional[str], bool, Optional[str]]:
        """Extract image data from response.
        Returns:
            tuple[Optional[str], bool, Optional[str]]: image_url, is_success, error_message
        """
        if not response or not response.candidates:
            logger.warning("Response is None or has no candidates")
            return None, False, None

        for candidate in response.candidates:
            if not candidate.content or not candidate.content.parts:
                continue
            for part in candidate.content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    try:
                        inline_data = part.inline_data
                        mime_type = getattr(inline_data, "mime_type", "image/png")
                        image_data = inline_data.data
                        logger.info(
                            "Image data type: %s, length: %d, mime_type: %s",
                            type(image_data),
                            len(image_data) if image_data else 0,
                            mime_type,
                        )

                        # 处理不同的数据格式
                        if isinstance(image_data, bytes):
                            # 如果已经是bytes，直接使用
                            image_bytes = image_data
                            logger.info(
                                "Image data is already bytes, length: %d",
                                len(image_bytes),
                            )
                        else:
                            logger.error(
                                "Unknown image data type: %s", type(image_data)
                            )
                            return (
                                None,
                                False,
                                f"Unknown image data type: {type(image_data)}",
                            )
                        # Generate file path and save image
                        if file_path:
                            filepath = Path(file_path)
                        else:
                            filepath = generate_image_filepath(mime_type)
                        logger.info("Saving image to: %s", filepath)

                        with open(filepath, "wb") as f:
                            f.write(image_bytes)

                        # Verify if file is successfully saved
                        if filepath.exists() and filepath.stat().st_size == len(
                            image_bytes
                        ):
                            logger.info(
                                "Successfully saved image to: %s (size: %d bytes)",
                                filepath,
                                filepath.stat().st_size,
                            )
                            return str(filepath), True, None
                        else:
                            logger.error(
                                "File save verification failed. Expected: %d bytes, Actual: %d bytes",
                                len(image_bytes),
                                filepath.stat().st_size if filepath.exists() else 0,
                            )
                            return (
                                None,
                                False,
                                f"File save verification failed. Expected: {len(image_bytes)} bytes, Actual: {filepath.stat().st_size if filepath.exists() else 0} bytes",
                            )
                    except Exception as e:
                        logger.exception("Failed to process generated image: %s", e)
                        return (
                            None,
                            False,
                            f"Failed to process generated image: {e}",
                        )

        # If we reach here, no image data was found in the response
        logger.warning(
            "No image data found in response. Response structure may be different."
        )
        return None, False, "No image data found in response"

    async def generate_image(
        self,
        prompt: str,
        images: Optional[List[Image.Image]] = None,
        file_path: Optional[str] = None,
        aspect_ratio: Optional[str] = "3:4",
        max_retries: int = 2,
    ) -> str:
        """
        Generate image from prompt using Gemini API with automatic retry on failure.

        Args:
            prompt: Text prompt for image generation
            images: Optional list of PIL Images as reference
            file_path: Optional path to save the generated image
            aspect_ratio: Optional aspect ratio of the generated image (default: "3:4")
            max_retries: Maximum number of retry attempts (default: 2)

        Returns:
            str: Path to the generated image file

        Raises:
            Exception: If image generation fails after all retries
        """
        parts = [types.Part.from_text(text=prompt)]

        if images:
            for image in images:
                # Convert PIL Image to bytes
                img_buffer = io.BytesIO()
                # Save image as PNG to buffer
                image.save(img_buffer, format="PNG")
                img_buffer.seek(0)
                img_bytes = img_buffer.read()

                # Create Part from bytes using Part.from_bytes()
                image_part = types.Part.from_bytes(
                    data=img_bytes, mime_type="image/png"
                )
                parts.append(image_part)

        contents = [
            types.Content(
                role="user",
                parts=parts,
            ),
        ]

        config = default_gen_image_content_config
        config.image_config.aspect_ratio = aspect_ratio

        # Retry logic with exponential backoff
        last_error = None
        for attempt in range(max_retries + 1):  # Total attempts: max_retries + 1
            try:
                logger.info(
                    "Generating image (attempt %d/%d)", attempt + 1, max_retries + 1
                )

                response = self.genai_client.models.generate_content(
                    model=self.model_image,
                    contents=contents,
                    config=config,
                )
                image_url, is_success, error_message = (
                    await self._extract_response_data(response, file_path)
                )

                if is_success:
                    logger.info("Successfully generated image: %s", image_url)
                    return image_url
                else:
                    last_error = error_message or "Unknown error occurred"
                    logger.warning(
                        "Image generation failed (attempt %d/%d): %s",
                        attempt + 1,
                        max_retries + 1,
                        last_error,
                    )

            except Exception as e:
                last_error = str(e)
                logger.warning(
                    "Exception during image generation (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries + 1,
                    last_error,
                )

            # If not the last attempt, wait before retrying (exponential backoff)
            if attempt < max_retries:
                wait_time = (2**attempt) * 1  # 1s, 2s, 4s, etc.
                logger.info("Waiting %d seconds before retry...", wait_time)
                await asyncio.sleep(wait_time)

        # All attempts failed
        error_msg = f"Failed to generate image after {max_retries + 1} attempts. Last error: {last_error}"
        logger.error(error_msg)
        raise Exception(error_msg)

    async def generate_video_with_image(
        self,
        prompt: str,
        image: Image.Image,
        file_path: Optional[str] = None,
        max_retries: int = 2,
    ) -> Optional[str]:
        """
        Generate video from prompt using Gemini API with automatic retry on failure.
        Args:
            prompt: Text prompt for video generation
            image: PIL Image as reference
            file_path: Path to save the generated video
            max_retries: Maximum number of retry attempts (default: 2)
        Returns:
            Optional[str]: Path to the generated video file
        """

        # Save PIL Image to temporary file first
        temp_image_path = None
        try:
            # Create temporary file for the image
            with tempfile.NamedTemporaryFile(
                suffix=".png", delete=False, dir=self.output_dir
            ) as temp_file:
                temp_image_path = temp_file.name
                image.save(temp_image_path, format="PNG")
                logger.info("Saved image to temporary file: %s", temp_image_path)

            image_url = self.upload_to_gcs(temp_image_path)
            if not image_url:
                logger.error("Failed to upload image %s to GCS", temp_image_path)
                return None

            logger.info("Uploaded image to GCS: %s", image_url)

            # Retry logic with exponential backoff
            last_error = None
            for attempt in range(max_retries + 1):  # Total attempts: max_retries + 1
                try:
                    logger.info(
                        "Generating video (attempt %d/%d)", attempt + 1, max_retries + 1
                    )

                    operation = self.genai_client.models.generate_videos(
                        model=self.model_flash_video_model,
                        prompt=prompt,
                        image=types.Image(
                            gcs_uri=image_url,
                            mime_type="image/png",
                        ),
                        config=types.GenerateVideosConfig(
                            aspect_ratio="9:16",
                            output_gcs_uri=f"gs://veo-living-2/videos/{file_path.split('/')[-1]}",
                        ),
                    )
                    # Poll the operation until it's done
                    while not operation.done:
                        await asyncio.sleep(
                            10
                        )  # Use asyncio.sleep instead of time.sleep
                        operation = self.genai_client.operations.get(operation)
                        logger.info("Operation status: done=%s", operation.done)

                    if operation.response:
                        gcs_uri = operation.response.generated_videos[0].video.uri
                        logger.info("Video GCS URI: %s", gcs_uri)

                        # Ensure file_path directory exists
                        if file_path:
                            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
                            if self.download_from_gcs(gcs_uri, file_path):
                                logger.info(
                                    "Successfully downloaded video from GCS: %s",
                                    file_path,
                                )
                                return file_path
                            else:
                                logger.error(
                                    "Failed to download video from GCS: %s", gcs_uri
                                )
                                last_error = (
                                    f"Failed to download video from GCS: {gcs_uri}"
                                )
                        else:
                            last_error = "File path not provided"
                    else:
                        last_error = "Operation response is None"

                except Exception as e:
                    last_error = str(e)
                    logger.warning(
                        "Exception during video generation (attempt %d/%d): %s",
                        attempt + 1,
                        max_retries + 1,
                        last_error,
                    )

                # If not the last attempt, wait before retrying (exponential backoff)
                if attempt < max_retries:
                    wait_time = (2**attempt) * 1  # 1s, 2s, 4s, etc.
                    logger.info("Waiting %d seconds before retry...", wait_time)
                    await asyncio.sleep(wait_time)

            # All attempts failed
            error_msg = f"Failed to generate video after {max_retries + 1} attempts. Last error: {last_error}"
            logger.error(error_msg)
            raise Exception(error_msg)
        finally:
            # Clean up temporary image file
            if temp_image_path and Path(temp_image_path).exists():
                try:
                    Path(temp_image_path).unlink()
                    logger.info("Cleaned up temporary image file: %s", temp_image_path)
                except Exception as e:
                    logger.warning(
                        "Failed to clean up temporary file %s: %s", temp_image_path, e
                    )

    def upload_to_gcs(
        self, file_path: str, bucket_name: str = "veo-living-2"
    ) -> Optional[str]:
        """Upload file to GCS.
        Args:
            file_path: Path to the file to upload
            bucket_name: Name of the bucket to upload to
        Returns:
            Optional[str]: URL of the uploaded file
        """
        if not file_path or not Path(file_path).exists():
            logger.error("File path %s does not exist", file_path)
            return None
        blob_name = Path(file_path).name
        blob = self.storage_client.bucket(bucket_name).blob(blob_name)
        blob.upload_from_filename(file_path)
        return f"gs://{bucket_name}/{blob_name}"

    def download_from_gcs(self, gcs_uri: str, file_path: str) -> bool:
        """Download file from GCS.
        Args:
            gcs_uri: URL of the file to download
            file_path: Path to save the downloaded file
        Returns:
            bool: True if successful, False otherwise
        """
        if not gcs_uri:
            logger.error("GCS URI is None")
            return False
        if not file_path or not Path(file_path).parent.exists():
            logger.error("File path %s does not exist", file_path)
            return False
        bucket_name = gcs_uri.split("/")[2]
        blob_name = "/".join(gcs_uri.split("/")[3:])
        blob = self.storage_client.bucket(bucket_name).blob(blob_name)
        blob.download_to_filename(file_path)
        if blob.exists():
            logger.info("Successfully downloaded file from GCS: %s", file_path)
            return True
        else:
            logger.error("Failed to download file from GCS")
            return False
