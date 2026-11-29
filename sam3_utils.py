import matplotlib.pyplot as plt
import numpy as np
import torch

from PIL import Image
from model_init import (
    device,
    init_point_model,
    init_text_model,
)


# 1. Generate a mask from positive and negative points
def get_mask_from_points(image_path, positive, negative=()):
    """
    Input:
        image_path: Path to the input image.
        positive: Positive points in [(x, y), ...] format.
        negative: Negative points in [(x, y), ...] format.
    Output:
        A boolean NumPy mask with shape (height, width).
    """
    image = Image.open(image_path).convert("RGB")
    model, processor = init_point_model()

    points = [list(p) for p in list(positive) + list(negative)]
    labels = [1] * len(positive) + [0] * len(negative)

    inputs = processor(
        images=image,
        input_points=[[points]],
        input_labels=[[labels]],
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model(**inputs, multimask_output=False)

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu()
    )[0]

    return masks[0, 0].numpy().astype(bool)


# 2. Generate a mask from a bounding box
def get_mask_from_box(image_path, box):
    """
    Input:
        image_path: Path to the input image.
        box: Bounding box in [x1, y1, x2, y2] format.
    Output:
        A boolean NumPy mask with shape (height, width).
    """
    image = Image.open(image_path).convert("RGB")
    model, processor = init_point_model()

    inputs = processor(
        images=image,
        input_boxes=[[box]],
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model(**inputs, multimask_output=False)

    masks = processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"],
        inputs["reshaped_input_sizes"].cpu()
    )[0]

    return masks[0, 0].numpy().astype(bool)


# 3. Generate a mask from a text prompt
def get_mask_from_text(image_path, text):
    """
    Input:
        image_path: Path to the input image.
        text: Text prompt describing the target object.
    Output:
        A boolean NumPy mask with shape (height, width).
    """
    image = Image.open(image_path).convert("RGB")
    model, processor = init_text_model()

    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():
        outputs = model(**inputs)

    result = processor.post_process_instance_segmentation(
        outputs,
        threshold=0.5,
        mask_threshold=0.5,
        target_sizes=inputs["original_sizes"].tolist()
    )[0]

    masks = result["masks"].cpu().numpy()

    if len(masks) == 0:
        return np.zeros(image.size[::-1], dtype=bool)

    return masks.any(axis=0)


# 4. Generate a mask from a text prompt and positive/negative points
def get_mask_from_text_points(image_path, text, positive, negative=()):
    """
    Input:
        image_path: Path to the input image.
        text: Text prompt describing the target object.
        positive: Positive points in [(x, y), ...] format.
        negative: Negative points in [(x, y), ...] format.
    Output:
        A boolean NumPy mask produced by intersecting the text and point masks.
    """
    text_mask = get_mask_from_text(image_path, text)
    point_mask = get_mask_from_points(image_path, positive, negative)

    return text_mask & point_mask



def show_mask(image_path, mask):
    image = np.array(Image.open(image_path).convert("RGB"))
    result = image * mask[..., None]

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(image)
    ax[0].set_title("Original")
    ax[1].imshow(result)
    ax[1].set_title("Segmented")

    for a in ax:
        a.axis("off")

    plt.show()