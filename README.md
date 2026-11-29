# SwapWear

Interactive Clothing Editing — A virtual try-on project combining interactive garment segmentation with diffusion-based image inpainting.

## Project Structure

```text
SwapWear/
├── dataset/          # Directory for test images and datasets
├── model_init.py     # Model initialization and device/dtype setup (SAM3 model loading)
├── sam3_utils.py     # Mask generation and visualization utilities (point, box, text, and combined prompts)
├── processing.py     # Mask post-processing module (dilation, erosion, boundary refinement, etc.)
├── inpainting.py     # Generation/inpainting module (like:SDXL Inpainting + IP-Adapter virtual try-on)
├── demo.py           # Interactive app entry point (connecting segmentation, refinement, and try-on)
└── README.md         # Project documentation
```

## Team Responsibilities

* **Member 1**: `dataset/`, `model_init.py`, `sam3_utils.py`, `processing.py` — Manages test datasets, initializes models/environment, implements SAM 3.1 prompt-based mask generation, and handles mask post-processing (dilation, erosion, refinement).
* **Member 2**: `inpainting.py` — Implements the virtual try-on generation/inpainting pipeline (e.g., SDXL Inpainting + IP-Adapter) using the person image, reference garment image, and mask.
* **Member 3**: `demo.py` — Builds the interactive Gradio application and connects segmentation, mask refinement, and try-on inference into a cohesive workflow.