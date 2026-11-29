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


## Function Structure

### `model_init.py`
* `load_model()` -> `(model_id, device, dtype)`: Initializes the model configuration (`model_id`, `device`, `dtype`) and resets cached model references.

### `sam3_utils.py`
* `get_mask_from_points(image_path, positive, negative=())` -> `np.ndarray`: Generates a mask from positive/negative point prompts.
* `get_mask_from_box(image_path, box)` -> `np.ndarray`: Generates a mask from a `[x1, y1, x2, y2]` bounding box prompt.
* `get_mask_from_text(image_path, text)` -> `np.ndarray`: Generates a combined mask from a text prompt.
* `get_mask_from_text_points(image_path, text, positive, negative=())` -> `np.ndarray`: Combines text and point prompts to produce a mask.
* `show_mask(image_path, mask)` -> `None`: Displays the original image and segmented result side-by-side.

### `processing.py` *(Planned)*
* `refine_mask(mask, ...)` -> `np.ndarray`: Applies morphological operations (dilation, erosion, hole filling, smoothing) to refine the garment mask.

### `inpainting.py` *(Planned)*
* `load_inpainting_pipeline(...)` -> `pipeline`: Initializes the SDXL Inpainting + IP-Adapter pipeline.
* `run_try_on(pipe, person_image, garment_image, mask, ...)` -> `PIL.Image`: Generates the virtual try-on image from person image, reference garment image, and mask.

### `demo.py` *(Planned)*
* `build_demo(...)` / `launch_demo(...)`: Builds and launches the Gradio interface connecting segmentation, mask refinement, and virtual try-on.
