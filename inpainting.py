"""
SwapWear - Member 2: SDXL Inpainting + IP-Adapter Plus (ViT-H)

Pipeline:
    Person image + binary garment mask
        -> SDXL Inpainting
    Garment reference image
        -> IP-Adapter Plus (ViT-H image encoder)
        -> image-conditioned inpainting result

Mask convention:
    White (255 / True): area to regenerate (garment region)
    Black (0 / False): area to preserve

Important:
    This is a general image-conditioned inpainting baseline. IP-Adapter
    does not guarantee exact garment transfer like a dedicated VTON model.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import StableDiffusionXLInpaintPipeline
from transformers import CLIPVisionModelWithProjection


# ---------------------------------------------------------------------
# Model repositories
# ---------------------------------------------------------------------

SDXL_INPAINT_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_ENCODER_SUBFOLDER = "models/image_encoder"
IP_ADAPTER_WEIGHT_SUBFOLDER = "sdxl_models"
IP_ADAPTER_WEIGHT_NAME = "ip-adapter-plus_sdxl_vit-h.safetensors"

ImageLike = Union[Image.Image, np.ndarray]


def _get_device_dtype(
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
) -> tuple[str, torch.dtype]:
    """Choose a sensible device and dtype."""
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if dtype is None:
        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    return device, dtype


def load_inpainting_pipeline(
    model_id: str = SDXL_INPAINT_MODEL,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    use_ip_adapter: bool = True,
    ip_adapter_scale: float = 0.7,
    use_cpu_offload: bool = False,
    local_files_only: bool = False,
) -> StableDiffusionXLInpaintPipeline:
    """
    Load SDXL Inpainting and optionally IP-Adapter Plus ViT-H.

    The critical compatibility fix is:
      1. Explicitly load ViT-H from h94/IP-Adapter/models/image_encoder.
      2. Pass that encoder to the SDXL inpainting pipeline.
      3. Set image_encoder_folder=None when loading adapter weights, so
         Diffusers does not try to load a different encoder from
         sdxl_models/image_encoder.

    Args:
        model_id: Hugging Face SDXL inpainting repository or local directory.
        device: "cuda", "cpu", or "mps". Auto-detected if omitted.
        dtype: torch.float16 or torch.float32. Auto-selected if omitted.
        use_ip_adapter: Whether to load IP-Adapter Plus ViT-H.
        ip_adapter_scale: Image-conditioning strength, usually 0.5-0.8.
        use_cpu_offload: Enable model CPU offload on CUDA to reduce VRAM.
        local_files_only: Load only files already present in HF cache.

    Returns:
        Configured StableDiffusionXLInpaintPipeline.
    """
    device, dtype = _get_device_dtype(device, dtype)
    print(f"[SwapWear] Device: {device}; dtype: {dtype}")

    image_encoder = None
    if use_ip_adapter:
        print("[SwapWear] Loading IP-Adapter ViT-H image encoder...")
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            IP_ADAPTER_REPO,
            subfolder=IP_ADAPTER_ENCODER_SUBFOLDER,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )

    print(f"[SwapWear] Loading SDXL Inpainting: {model_id}")
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
        model_id,
        image_encoder=image_encoder,
        torch_dtype=dtype,
        use_safetensors=True,
        local_files_only=local_files_only,
    )

    if use_ip_adapter:
        print("[SwapWear] Loading IP-Adapter Plus SDXL ViT-H weights...")
        pipe.load_ip_adapter(
            IP_ADAPTER_REPO,
            subfolder=IP_ADAPTER_WEIGHT_SUBFOLDER,
            weight_name=IP_ADAPTER_WEIGHT_NAME,
            # Critical: use the image_encoder already passed above.
            # Do not auto-load another encoder from sdxl_models/image_encoder.
            image_encoder_folder=None,
            local_files_only=local_files_only,
        )
        pipe.set_ip_adapter_scale(ip_adapter_scale)

    # Enable memory optimizations only when supported by this Diffusers build.
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()

    if hasattr(pipe, "enable_vae_tiling"):
        # Optional; useful for larger images, but not required for normal 1024px input.
        pass

    if device == "cuda" and use_cpu_offload:
        if not hasattr(pipe, "enable_model_cpu_offload"):
            raise RuntimeError(
                "This Diffusers version does not support enable_model_cpu_offload(). "
                "Upgrade diffusers or set use_cpu_offload=False."
            )
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    print("[SwapWear] Pipeline loaded successfully.")
    return pipe


def _to_rgb(image: ImageLike, name: str) -> Image.Image:
    """Convert PIL or NumPy image input to RGB PIL."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and array.max(initial=0) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)

        if array.ndim == 2:
            return Image.fromarray(array, mode="L").convert("RGB")
        if array.ndim == 3 and array.shape[2] in (3, 4):
            return Image.fromarray(array).convert("RGB")

    raise TypeError(f"{name} must be a PIL.Image or NumPy array.")


def _to_binary_mask(mask: ImageLike, size: tuple[int, int]) -> Image.Image:
    """
    Convert a SAM mask to binary grayscale PIL image.
    True/white = inpaint; False/black = keep original.
    """
    if isinstance(mask, Image.Image):
        mask_image = mask.convert("L")
    elif isinstance(mask, np.ndarray):
        array = mask
        if array.ndim == 3:
            array = array[..., 0]
        if array.ndim != 2:
            raise ValueError("Mask array must have shape (H, W) or (H, W, C).")

        if array.dtype == np.bool_:
            array = array.astype(np.uint8) * 255
        else:
            if np.issubdtype(array.dtype, np.floating) and array.max(initial=0) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)

        mask_image = Image.fromarray(array, mode="L")
    else:
        raise TypeError("mask must be a PIL.Image or NumPy array.")

    mask_image = mask_image.resize(size, Image.Resampling.NEAREST)
    return mask_image.point(lambda value: 255 if value >= 128 else 0)


def _resize_person_and_mask(
    person: Image.Image,
    mask: Image.Image,
    max_size: Optional[int],
) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    """Resize person and mask together to dimensions divisible by 8."""
    original_size = person.size
    width, height = person.size

    if max_size is not None:
        scale = min(max_size / max(width, height), 1.0)
        width = int(width * scale)
        height = int(height * scale)

    # SDXL latent dimensions should be divisible by 8.
    width = max(8, (width // 8) * 8)
    height = max(8, (height // 8) * 8)
    target_size = (width, height)

    if person.size != target_size:
        person = person.resize(target_size, Image.Resampling.LANCZOS)
    if mask.size != target_size:
        mask = mask.resize(target_size, Image.Resampling.NEAREST)

    return person, mask, original_size


def run_try_on(
    pipe: StableDiffusionXLInpaintPipeline,
    person_image: ImageLike,
    garment_image: ImageLike,
    mask: ImageLike,
    prompt: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.0,
    strength: float = 1.0,
    ip_adapter_scale: float = 0.7,
    seed: int = 42,
    max_size: Optional[int] = 1024,
    mask_blur: int = 0,
    preserve_unmasked: bool = True,
) -> Image.Image:
    """
    Run image-conditioned inpainting.

    Args:
        pipe: Pipeline returned by load_inpainting_pipeline().
        person_image: Original person photo.
        garment_image: Reference garment photo.
        mask: SAM mask; white/True means the clothing area to replace.
        prompt: Optional positive prompt.
        negative_prompt: Optional negative prompt.
        num_inference_steps: Denoising steps (e.g. 25-40).
        guidance_scale: Text prompt guidance.
        strength: Inpainting strength, between 0 and 1.
        ip_adapter_scale: Reference image influence, usually 0.5-0.8.
        seed: Random seed for reproducibility.
        max_size: Maximum image side. Set None to retain near-original size.
        mask_blur: Gaussian blur radius for generation mask boundary.
        preserve_unmasked: Restore original pixels outside the binary mask.

    Returns:
        Generated PIL RGB image at the original person image size.
    """
    if not 0.0 < strength <= 1.0:
        raise ValueError("strength must be in the range (0, 1].")
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be at least 1.")
    if not 0.0 <= ip_adapter_scale <= 1.0:
        raise ValueError("ip_adapter_scale must be between 0 and 1.")
    if mask_blur < 0:
        raise ValueError("mask_blur cannot be negative.")

    person = _to_rgb(person_image, "person_image")
    garment = _to_rgb(garment_image, "garment_image")
    original_size = person.size

    binary_mask = _to_binary_mask(mask, person.size)
    person, binary_mask, original_size = _resize_person_and_mask(
        person, binary_mask, max_size
    )

    generation_mask = (
        binary_mask.filter(ImageFilter.GaussianBlur(radius=mask_blur))
        if mask_blur > 0
        else binary_mask
    )

    positive = prompt or (
        "Photorealistic fashion photograph of the same person wearing "
        "the reference garment. Preserve the person's identity, face, hair, "
        "body proportions, pose, hands, and original background. The new "
        "garment should follow the reference image's visible color, pattern, "
        "fabric, silhouette, neckline, sleeves and design details. "
        "Natural fabric folds, realistic draping and coherent lighting."
    )
    negative = negative_prompt or (
        "low quality, blurry, distorted clothing, incorrect garment pattern, "
        "extra limbs, malformed hands, deformed body, changed face, "
        "unrealistic fabric, artifacts, text, watermark"
    )

    # CPU generator is compatible with common Diffusers CPU-offload workflows.
    generator = torch.Generator(device="cpu").manual_seed(seed)

    if hasattr(pipe, "set_ip_adapter_scale") and pipe.image_encoder is not None:
        pipe.set_ip_adapter_scale(ip_adapter_scale)

    print("[SwapWear] Generating try-on image...")
    with torch.inference_mode():
        generated = pipe(
            prompt=positive,
            negative_prompt=negative,
            image=person,
            mask_image=generation_mask,
            ip_adapter_image=garment if pipe.image_encoder is not None else None,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=generator,
        ).images[0]

    # Composite with the original binary mask to preserve all unmasked pixels.
    # Composite with the original binary mask.
    if preserve_unmasked:

        # Ensure all images have identical dimensions and modes.
        generated = generated.convert("RGB")
        person = person.convert("RGB")
        binary_mask = binary_mask.convert("L")

        # Resize generated image if the pipeline returned
        # a different resolution.
        if generated.size != person.size:
            print(
                f"[Warning] Generated size {generated.size} "
                f"!= person size {person.size}"
            )

            generated = generated.resize(
                person.size,
                Image.Resampling.LANCZOS
            )

        if binary_mask.size != person.size:
            binary_mask = binary_mask.resize(
                person.size,
                Image.Resampling.NEAREST
            )

        # White = generated image
        # Black = original person image
        generated = Image.composite(
            generated,
            person,
            binary_mask
        )

    if generated.size != original_size:
        generated = generated.resize(original_size, Image.Resampling.LANCZOS)

    print("[SwapWear] Generation complete.")
    return generated


def release_pipeline(pipe=None) -> None:
    """Release pipeline references and clear CUDA cache."""
    if pipe is not None:
        del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("This module provides load_inpainting_pipeline() and run_try_on().")
    print("Run your test script with: uv run python -m test.test_inpainting")
