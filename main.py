# main.py

import asyncio
from pathlib import Path
from typing import Optional, Tuple

import gradio as gr
import uvicorn
from fastapi import FastAPI
from PIL import Image

from gemini_provider import GeminiProvider
from media_tool import merge_videos
from prompts import (
    background_long_model_prompt,
    close_up_body_prompt,
    close_up_prompt,
    medium_model_prompt,
)

app = FastAPI()

# Initialize Gemini provider (singleton)
_gemini_provider: Optional[GeminiProvider] = None


def get_gemini_provider() -> GeminiProvider:
    """Get or create Gemini provider instance"""
    global _gemini_provider
    if _gemini_provider is None:
        _gemini_provider = GeminiProvider()
    return _gemini_provider


def edit_image(image: Image.Image, prompt: str) -> Image.Image:
    """
    Edit image with prompt using Gemini.
    """
    if not image or not prompt or not prompt.strip():
        return None
    try:
        provider = get_gemini_provider()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        file_path = "gens/images/edited_image.png"
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        image_url = loop.run_until_complete(
            provider.generate_image(
                prompt=prompt,
                images=[image],
                file_path=file_path,
                aspect_ratio="1:1",
            )
        )
        loop.close()
        if image_url and Path(image_url).exists():
            return Image.open(image_url)
        return None
    except Exception as e:
        print(f"Error editing image: {e}")
        return None


def generate_final_video(
    city_night_video: Optional[str],
    beach_video: Optional[str],
    living_room_video: Optional[str],
) -> Optional[str]:
    """
    Generate final video by merging multiple video clips.
    """
    if not city_night_video or not beach_video or not living_room_video:
        return None
    try:
        return merge_videos(city_night_video, beach_video, living_room_video)
    except Exception as e:
        print(f"Error generating final video: {e}")
        raise


def generate_background(prompt: str) -> Optional[Image.Image]:
    """
    Generate flat background image from text prompt using Gemini.

    Args:
        prompt: Text description for the background

    Returns:
        Generated background image
    """
    if not prompt or not prompt.strip():
        return None

    try:
        provider = get_gemini_provider()
        # Default prompt if empty
        if not prompt.strip():
            prompt = "单面摄影工作室拍摄背景，背景墙与地面连接丝滑，纯色，暖浅灰色，柔和光线，哑光质感，背景墙与地面严格一致。"

        file_path = "gens/images/backend_image.png"
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        # Run async function
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        image_url = loop.run_until_complete(
            provider.generate_image(
                prompt=prompt,
                file_path=file_path,
            )
        )
        loop.close()

        if image_url and Path(image_url).exists():
            return Image.open(image_url)
        return None
    except Exception as e:
        print(f"Error generating background: {e}")
        raise


def generate_key_frames(
    city_night_prompt: str,
    beach_prompt: str,
    living_room_prompt: str,
    front_long_shot: Optional[Image.Image] = None,
    back_long_shot: Optional[Image.Image] = None,
    front_medium_shot: Optional[Image.Image] = None,
) -> Tuple[Optional[Image.Image], Optional[Image.Image], Optional[Image.Image]]:
    """
    Generate city night key frame image from text prompt using Gemini.
    """
    if not city_night_prompt or not city_night_prompt.strip():
        return None, None

    try:
        provider = get_gemini_provider()
        Path("gens/images/city_night_key_frame_image.png").parent.mkdir(
            parents=True, exist_ok=True
        )
        Path("gens/images/beach_key_frame_image.png").parent.mkdir(
            parents=True, exist_ok=True
        )
        Path("gens/images/living_room_key_frame_image.png").parent.mkdir(
            parents=True, exist_ok=True
        )

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        city_night_image_url = loop.run_until_complete(
            provider.generate_image(
                prompt=city_night_prompt,
                images=[front_long_shot] if front_long_shot else [],
                file_path="gens/images/city_night_key_frame_image.png",
            )
        )
        beach_image_url = loop.run_until_complete(
            provider.generate_image(
                prompt=beach_prompt,
                images=[back_long_shot] if back_long_shot else [],
                file_path="gens/images/beach_key_frame_image.png",
            )
        )
        living_room_image_url = loop.run_until_complete(
            provider.generate_image(
                prompt=living_room_prompt,
                images=[front_medium_shot] if front_medium_shot else [],
                file_path="gens/images/living_room_key_frame_image.png",
            )
        )
        loop.close()
        return city_night_image_url, beach_image_url, living_room_image_url
    except Exception as e:
        print(f"Error generating city night key frame: {e}")
        raise


def generate_front_model_images(
    front_material_img: Optional[Image.Image],
    back_material_img: Optional[Image.Image],
    background_img: Optional[Image.Image],
) -> Tuple[
    Optional[Image.Image],
    Optional[Image.Image],
    Optional[Image.Image],
    Optional[Image.Image],
]:
    """
    Generate four model images with clothing using Gemini.
    Generates: long shot, medium shot, close-up, and back view.

    Args:
        front_material_img: Front view of the clothing material
        back_material_img: Back view of the clothing material
        background_img: Background image from step 1

    Returns:
        Tuple of four images: (long shot, medium shot, close-up, back long shot)
    """
    if front_material_img is None:
        return None, None, None, None

    try:
        provider = get_gemini_provider()

        # Ensure background image exists
        backend_path = "gens/images/backend_image.png"
        if background_img is not None:
            Path(backend_path).parent.mkdir(parents=True, exist_ok=True)
            background_img.save(backend_path)

        # Run async function
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 1. 生成中景全身图（核心参考图）
        medium_model_path = "gens/images/medium_model_image.png"
        images_for_long = []
        if background_img:
            images_for_long.append(background_img)
        images_for_long.append(front_material_img)

        medium_model_url = loop.run_until_complete(
            provider.generate_image(
                prompt=medium_model_prompt,
                images=images_for_long,
                file_path=medium_model_path,
            )
        )
        medium_model_img = (
            Image.open(medium_model_url)
            if medium_model_url and Path(medium_model_url).exists()
            else None
        )

        # 2. 生成近景半身图
        close_up_model_path = "gens/images/close_up_model_image.png"
        close_up_model_url = loop.run_until_complete(
            provider.generate_image(
                prompt=close_up_prompt,
                images=[medium_model_img] if medium_model_img else [],
                file_path=close_up_model_path,
            )
        )
        close_up_model_img = (
            Image.open(close_up_model_url)
            if close_up_model_url and Path(close_up_model_url).exists()
            else None
        )

        # 3. 生成近景躯干特写图
        close_up_body_path = "gens/images/close_up_body_image.png"
        close_up_body_url = loop.run_until_complete(
            provider.generate_image(
                prompt=close_up_body_prompt,
                images=[close_up_model_img] if close_up_model_img else [],
                file_path=close_up_body_path,
            )
        )
        close_up_body_img = (
            Image.open(close_up_body_url)
            if close_up_body_url and Path(close_up_body_url).exists()
            else None
        )

        # 4. 生成背面全身图（如果需要背面物料图）
        back_long_img = None
        if back_material_img is not None:
            back_model_path = "gens/images/back_long_model_image.png"
            images_for_back = []
            if background_img:
                images_for_back.append(background_img)
            images_for_back.append(back_material_img)

            back_model_url = loop.run_until_complete(
                provider.generate_image(
                    prompt=background_long_model_prompt,
                    images=images_for_back,
                    file_path=back_model_path,
                )
            )
            back_long_img = (
                Image.open(back_model_url)
                if back_model_url and Path(back_model_url).exists()
                else None
            )

        loop.close()
        return medium_model_img, close_up_model_img, close_up_body_img, back_long_img

    except Exception as e:
        print(f"Error generating front model images: {e}")
        raise


def generate_videos(
    city_night_video_prompt: str,
    beach_video_prompt: str,
    living_room_video_prompt: str,
    city_night_key_frame: Optional[Image.Image],
    beach_key_frame: Optional[Image.Image],
    living_room_key_frame: Optional[Image.Image],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Generate four 4-second videos from model images.

    Args:
        medium_model: Medium shot model image
        close_up_model: Close-up model image
        close_up_body: Close-up body model image
        back_long: Back long model image

    Returns:
        Tuple of four video file paths:
        1. Back view turning and walking
        2. Front view side profile walking
        3. Seaside walking scene
        4. Living room gathering scene
    """
    if (
        city_night_key_frame is None
        or beach_key_frame is None
        or living_room_key_frame is None
    ):
        return None, None, None
    try:
        provider = get_gemini_provider()
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        city_night_video_url = loop.run_until_complete(
            provider.generate_video_with_image(
                prompt=city_night_video_prompt,
                image=city_night_key_frame,
                file_path="gens/videos/city_night_video.mp4",
            )
        )
        beach_video_url = loop.run_until_complete(
            provider.generate_video_with_image(
                prompt=beach_video_prompt,
                image=beach_key_frame,
                file_path="gens/videos/beach_video.mp4",
            )
        )
        living_room_video_url = loop.run_until_complete(
            provider.generate_video_with_image(
                prompt=living_room_video_prompt,
                image=living_room_key_frame,
                file_path="gens/videos/living_room_video.mp4",
            )
        )
        loop.close()
        return city_night_video_url, beach_video_url, living_room_video_url
    except Exception as e:
        print(f"Error generating videos: {e}")
        raise


with gr.Blocks(title="Image Editing") as image_editing:
    gr.Markdown("### Image Editing")
    with gr.Row():
        with gr.Column(scale=1):
            image_editing_image = gr.Image(
                label="Pending Image",
                type="pil",
                height=300,
                value="input/ticket_2.png",
            )
        with gr.Column(scale=1):
            image_edited_image = gr.Image(
                label="Edited Image",
                type="pil",
                height=300,
                value="gens/images/edited_image.png",
            )
    with gr.Row():
        with gr.Column(scale=1):
            image_editing_prompt = gr.Textbox(
                label="Prompt",
                value="""
                背景：替换为日本福冈的传统木造神社照片，周围环绕着鲜艳的秋季枫叶和自然景观，晴朗的天气，写实风格，高分辨率，电影级光感。
                机票信息：将第一行文字改为‘首尔 ✈ 福冈’，价格改为‘38,900韩元起’。将第二行文字改为‘首尔 ✈ 名古屋’，价格改为‘66,400韩元起’。将图片左上角的定位标签改为‘福冈’。
                文字信息必须保持日语（权重2.1）
                """,
                lines=4,
            )
        with gr.Column(scale=1):
            image_editing_btn = gr.Button(
                "Edit Image with Prompt", variant="primary", size="lg"
            )

    image_editing_btn.click(  # type: ignore
        fn=edit_image,
        inputs=[image_editing_image, image_editing_prompt],
        outputs=[image_edited_image],
    )

with gr.Blocks(
    title="Clothing Material to Marketing Video Generator"
) as marketing_video_generator:
    gr.Markdown(
        """
        # Clothing Material to Marketing Video Generator
        
        Complete workflow for generating marketing videos from clothing materials.
        Follow the steps in order from top to bottom.

        ## Step 1: Generate Background Image
        ## Step 2: Generate Model Images
            - Medium Shot (中景全身): based on background image and front material image
            - Close-up Shot (近景半身): based on medium shot image
            - Close-up Shot (近景躯干特写): based on close-up model image
            - Long Shot (背影全身): based on background image and back material image
        ## Step 3: Generate new background images via serinao description
        ## Step 4: Generate Videos based on new background images powered by Gemini
        ## Step 5: Gen Final Video powered by video tools.
        """
    )

    # Step 1: Generate background from prompt
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            front_material_image = gr.Image(
                label="Input Front Material Image",
                type="pil",
                height=300,
                value="input/input_front.png",
            )
        with gr.Column(scale=1, min_width=300):
            back_material_image = gr.Image(
                label="Input Back Material Image",
                type="pil",
                height=300,
                value="input/input_backend.png",
            )
    gr.Markdown("### Step 1: Generate Background Image")
    with gr.Row():
        with gr.Column(scale=1):
            background_prompt = gr.Textbox(
                label="Background Prompt",
                value="单面摄影工作室拍摄背景，背景墙与地面连接丝滑，纯色，暖浅灰色，柔和光线，哑光质感, 极简主义，高清质感，背景墙与地面严格一致。",
                lines=9,
            )
            generate_background_image_btn = gr.Button(
                "Generate Background", variant="primary", size="lg"
            )
        with gr.Column(scale=1):
            background_image = gr.Image(
                label="Generated Background Image",
                type="pil",
                height=300,
                value="gens/images/backend_image.png",
            )

    # Step 2: Generate model images
    gr.Markdown("### Step 2: Generate Model Images")
    with gr.Row():
        with gr.Column(scale=1):
            front_long_shot = gr.Image(
                label="Medium Shot (中景全身)",
                type="pil",
                height=300,
                value="gens/images/medium_model_image.png",
            )
        with gr.Column(scale=1):
            front_medium_shot = gr.Image(
                label="Close-up Shot (近景半身)",
                type="pil",
                height=300,
                value="gens/images/close_up_model_image.png",
            )
    with gr.Row():
        with gr.Column(scale=1):
            front_close_up = gr.Image(
                label="Close-up Shot (近景躯干特写)",
                type="pil",
                height=300,
                value="gens/images/close_up_body_image.png",
            )
        with gr.Column(scale=1):
            back_long_shot = gr.Image(
                label="Long Shot (背影全身)",
                type="pil",
                height=300,
                value="gens/images/back_long_model_image.png",
            )
    with gr.Row():
        with gr.Column(scale=1):
            generate_model_images_btn = gr.Button(
                "Generate Model Images (中景全身, 近景半身, 近景躯干特写, 背影全身)",
                variant="primary",
                size="lg",
            )
    # Step 3: Generate new key frame images via serinao description
    gr.Markdown("### Step 3: Generate new key frame images via serinao description")
    with gr.Row():
        with gr.Column(scale=1):
            city_night_key_frame_prompt = gr.Textbox(
                label="City Night Key Frame Prompt",
                value="场景:一个拥有绝佳城市景观的酒店房间或公寓阳台，时间为傍晚或夜晚；情绪:沉静、优雅、带有一丝的孤独或期待。",
                lines=12,
            )
        with gr.Column(scale=1):
            city_night_key_frame_image = gr.Image(
                label="Generated City Night Key Frame Image",
                type="pil",
                height=300,
                value="gens/images/city_night_key_frame_image.png",
            )
    with gr.Row():
        with gr.Column(scale=1):
            beach_key_frame_prompt = gr.Textbox(
                label="Beach Key Frame Prompt",
                value="场景: 黄昏时分的海边、有浪漫灯光的公园小径，前方的海水波浪起伏。情绪: 浪漫、温柔、惬意。",
                lines=12,
            )
        with gr.Column(scale=1):
            beach_key_frame_image = gr.Image(
                label="Generated Beach Key Frame Image",
                type="pil",
                height=300,
                value="gens/images/beach_key_frame_image.png",
            )
    with gr.Row():
        with gr.Column(scale=1):
            living_room_key_frame_prompt = gr.Textbox(
                label="Living Room Key Frame Prompt",
                value="场景: 极简主义的客厅，油画，灰白色沙发，精致礼盒，金色的圆形气球，模特正在举杯为模特，展现出发自内心的、灿烂的笑容。",
                lines=12,
            )
        with gr.Column(scale=1):
            living_room_key_frame_image = gr.Image(
                label="Generated Living Room Key Frame Image",
                type="pil",
                height=300,
                value="gens/images/living_room_key_frame_image.png",
            )
    with gr.Row():
        generate_key_frames_btn = gr.Button(
            "Generate Key Frames（模特切换实景）", variant="primary", size="lg"
        )

    # Step 4: Generate videos
    gr.Markdown("### Step 4: Generate Videos")
    with gr.Row():
        with gr.Column(scale=1):
            city_night_video_prompt = gr.Textbox(
                label="City Night Video Prompt",
                value="""
                      【视频开头/钩子】
                      场景: 一个拥有绝佳城市景观的酒店房间或公寓阳台，时间为傍晚或夜晚。
                      人设: 神秘、优雅、独立的都市女性。
                      情节: 模特身着主推的礼服，背对或侧对镜头，手持一杯红酒或香槟，静静地眺望窗外的夜景。镜头可以从背影慢慢推近，营造故事感。
                      情绪: 沉静、优雅、带有一丝的孤独或期待。
                """,
                lines=12,
            )
        with gr.Column(scale=1):
            city_night_video = gr.Video(
                label="City Night Video",
                value="gens/videos/city_night_video.mp4",
                height=300,
                show_label=False,
                interactive=False,
            )
    with gr.Row():
        with gr.Column(scale=1):
            beach_video_prompt = gr.Textbox(
                label="Beach Video Prompt",
                value="""
                      【场景延伸/故事发展】
                      场景: 黄昏时分的海边、湖畔或有浪漫灯光的公园小径。
                      情节: 模特身着同一件礼服，在栈道或小径上缓缓行走。可以拍摄背影或侧影，重点突出礼服与浪漫环境的融合。可以安排一个轻微回头或看风景的动作。
                      情绪: 浪漫、温柔、惬意。
                """,
                lines=12,
            )
        with gr.Column(scale=1):
            beach_video = gr.Video(
                label="Beach Video",
                value="gens/videos/beach_video.mp4",
                height=300,
                show_label=False,
                interactive=False,
            )
    with gr.Row():
        with gr.Column(scale=1):
            living_room_video_prompt = gr.Textbox(
                label="Living Room Video Prompt",
                value="""
                      【高潮/具体应用】
                      场景: 精心布置的室内派对，有气球、礼物、朋友等元素。
                      情节: 模特作为派对的焦点，正在和朋友互动。可以设计一个仅右侧背景出镜的朋友为她送上生日礼物，一起举杯庆祝的镜头。模特需要展现出发自内心的、灿烂的笑容。
                      情绪: 喜悦、幸福、被爱包围的感觉。
                """,
                lines=12,
            )
        with gr.Column(scale=1):
            living_room_video = gr.Video(
                label="Living Room Video",
                value="gens/videos/living_room_video.mp4",
                height=300,
                show_label=False,
                interactive=False,
            )
    with gr.Row():
        generate_videos_btn = gr.Button(
            "Generate All Videos（多场景视频）", variant="primary", size="lg"
        )
    gr.Markdown("### Step 5: Gen Final Video powered by video tools.")
    with gr.Row():
        with gr.Column(scale=1):
            final_video = gr.Video(
                label="Final Video",
                value="gens/videos/final_video.mp4",
                height=300,
                show_label=False,
                interactive=False,
            )
    with gr.Row():
        generate_final_video_btn = gr.Button(
            "Generate Final Video powered by video tools.", variant="primary", size="lg"
        )

    # Connect button clicks
    generate_background_image_btn.click(  # type: ignore
        fn=generate_background,
        inputs=[background_prompt],
        outputs=[background_image],
    )

    generate_model_images_btn.click(  # type: ignore
        fn=generate_front_model_images,
        inputs=[front_material_image, back_material_image, background_image],
        outputs=[front_long_shot, front_medium_shot, front_close_up, back_long_shot],
    )

    generate_key_frames_btn.click(  # type: ignore
        fn=generate_key_frames,
        inputs=[
            city_night_key_frame_prompt,
            beach_key_frame_prompt,
            living_room_key_frame_prompt,
            front_long_shot,
            back_long_shot,
            front_medium_shot,
        ],
        outputs=[
            city_night_key_frame_image,
            beach_key_frame_image,
            living_room_key_frame_image,
        ],
    )

    generate_videos_btn.click(  # type: ignore
        fn=generate_videos,
        inputs=[
            city_night_video_prompt,
            beach_video_prompt,
            living_room_video_prompt,
            city_night_key_frame_image,
            beach_key_frame_image,
            living_room_key_frame_image,
        ],
        outputs=[city_night_video, beach_video, living_room_video],
    )

    generate_final_video_btn.click(  # type: ignore
        fn=generate_final_video,
        inputs=[city_night_video, beach_video, living_room_video],
        outputs=[final_video],
    )


with gr.Blocks(title="Homework") as main:
    with gr.Tab("Clothing Material to Marketing Video Generator"):
        marketing_video_generator.render()
    with gr.Tab("Image Editing"):
        image_editing.render()

gr.mount_gradio_app(app, main, path="", root_path="")


if __name__ == "__main__":
    uvicorn.run(
        app=app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
    )
