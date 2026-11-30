"""
SwapWear interactive demo (Member 3).

Pipeline:
    person image --SAM 3 prompt--> garment mask      (sam3_utils.py, Member 1)
                 --refine_mask--> refined mask       (processing.py, Member 1)
                 --run_try_on--> try-on result       (inpainting.py, Member 2)

Shared data conventions (please keep these in your modules):
    image  : PIL.Image.Image, RGB
    mask   : np.ndarray, dtype=bool, shape (H, W), same size as the person image
    points : list of (x, y) int tuples, pixel coordinates of the original image
    box    : [x1, y1, x2, y2] ints, x1 < x2 and y1 < y2

Interfaces demo.py calls (if a module cannot be imported, a stub with the same
signature is used instead, so the UI always runs end to end):

    sam3_utils.get_mask_from_points(image_path, positive, negative=()) -> mask
    sam3_utils.get_mask_from_box(image_path, box) -> mask
    sam3_utils.get_mask_from_text(image_path, text) -> mask
    sam3_utils.get_mask_from_text_points(image_path, text, positive, negative=()) -> mask

    processing.refine_mask(mask, dilate_px=0, **kwargs) -> mask
        demo.py passes dilate_px as a keyword argument from the UI slider.
        Extra options (erosion, hole filling, smoothing) should have defaults.

    inpainting.load_inpainting_pipeline() -> pipe
        Called once, lazily, on the first "Try on" click.
    inpainting.run_try_on(pipe, person_image, garment_image, mask,
                          prompt="", seed=0) -> PIL.Image.Image
        Must return an image the same size as person_image.

Run:
    python demo.py            # public share link (needed on Kaggle)
    python demo.py --local    # local only, http://127.0.0.1:7860
"""

import argparse
import os
import tempfile

import gradio as gr
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# 1. Segmentation backend (Member 1, sam3_utils.py)
#    sam3_utils takes an image *path*, so each uploaded image is saved to a
#    temp file once and that path is reused for every prompt.
#    Importing it loads model_init.py, which needs kaggle_secrets / a GPU, so
#    on a laptop this import fails and the stub is used.
# ---------------------------------------------------------------------------
try:
    import sam3_utils
    HAS_SAM3 = True
except Exception as e:
    print(f"[demo] sam3_utils unavailable, using stub mask: {e!r}")
    HAS_SAM3 = False


def _stub_mask(image_path):
    """Stub: a centered rectangle, so refinement and try-on can be tested."""
    w, h = Image.open(image_path).size
    m = np.zeros((h, w), dtype=bool)
    m[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    return m


def segment(image_path, mode, positive, negative, text, box):
    """Single entry point for all prompt types.

    Returns a bool mask (H, W), or None if the prompt is not complete yet
    (for example, box mode after only one click).
    """
    if not HAS_SAM3:
        return _stub_mask(image_path)

    if mode == "points":
        if not positive:
            return None
        return sam3_utils.get_mask_from_points(image_path, positive, negative)
    if mode == "box":
        if box is None:
            return None
        return sam3_utils.get_mask_from_box(image_path, box)
    if mode == "text":
        if not text.strip():
            return None
        return sam3_utils.get_mask_from_text(image_path, text)
    if mode == "text + points":
        if not text.strip():
            return None
        if not positive:
            return sam3_utils.get_mask_from_text(image_path, text)
        return sam3_utils.get_mask_from_text_points(image_path, text, positive, negative)
    raise ValueError(f"unknown mode: {mode}")


# ---------------------------------------------------------------------------
# 2. Mask refinement (Member 1, processing.py)
# ---------------------------------------------------------------------------
try:
    from processing import refine_mask
    HAS_REFINE = True
except Exception as e:
    print(f"[demo] processing.refine_mask unavailable, using stub: {e!r}")
    HAS_REFINE = False

    def refine_mask(mask: np.ndarray, dilate_px: int = 0, **kwargs) -> np.ndarray:
        """Stub: dilation only. The real refine_mask should keep this signature."""
        if dilate_px <= 0:
            return mask
        from scipy.ndimage import binary_dilation
        return binary_dilation(mask, iterations=int(dilate_px))


# ---------------------------------------------------------------------------
# 3. Try-on generation (Member 2, inpainting.py)
# ---------------------------------------------------------------------------
try:
    from inpainting import load_inpainting_pipeline, run_try_on
    HAS_TRYON = True
except Exception as e:
    print(f"[demo] inpainting unavailable, using stub: {e!r}")
    HAS_TRYON = False

    def load_inpainting_pipeline():
        return None

    def run_try_on(pipe, person_image, garment_image, mask, prompt="", seed=0):
        """Stub: paste the resized garment image into the mask region."""
        g = np.array(garment_image.resize(person_image.size))
        out = np.array(person_image).copy()
        out[mask] = g[mask]
        return Image.fromarray(out)


_PIPE = None


def _get_pipe():
    """Load the inpainting pipeline once, on first use (it is large)."""
    global _PIPE
    if _PIPE is None:
        _PIPE = load_inpainting_pipeline()
    return _PIPE


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def overlay(image, mask, positive=(), negative=(), box=None):
    """Red semi-transparent mask, green/red squares for points, yellow box."""
    arr = np.array(image).astype(np.float32)
    if mask is not None:
        arr[mask] = 0.5 * arr[mask] + 0.5 * np.array([255, 0, 0])
    out = arr.astype(np.uint8)
    h, w = out.shape[:2]
    r = max(3, min(h, w) // 150)
    for pts, color in ((positive, (0, 255, 0)), (negative, (255, 0, 0))):
        for x, y in pts:
            out[max(0, y - r): y + r, max(0, x - r): x + r] = color
    if box is not None:
        x1, y1, x2, y2 = box
        t = max(1, r // 2)
        yellow = (255, 255, 0)
        out[y1:y1 + t, x1:x2] = yellow
        out[max(0, y2 - t):y2, x1:x2] = yellow
        out[y1:y2, x1:x1 + t] = yellow
        out[y1:y2, max(0, x2 - t):x2] = yellow
    return Image.fromarray(out)


def new_state():
    return {"image": None, "path": None, "pos": [], "neg": [],
            "box_clicks": [], "mask": None}


def _box(st):
    return st["box_clicks"] if len(st["box_clicks"]) == 4 else None


def _render(st):
    return overlay(st["image"], st["mask"], st["pos"], st["neg"], _box(st))


def on_upload(image):
    st = new_state()
    if image is not None:
        st["image"] = image.convert("RGB")
        st["path"] = _to_path(st["image"])
    return st, st["image"], None


def _to_path(image):
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    image.save(path)
    return path


def _run_seg(st, mode, text, dilate_px):
    mask = segment(st["path"], mode, st["pos"], st["neg"], text, _box(st))
    if mask is not None and not mask.any():
        gr.Warning("SAM 3 returned an empty mask. Try another prompt.")
    st["mask"] = None if mask is None else refine_mask(mask, dilate_px=int(dilate_px))
    return st, _render(st)


def on_click(st, mode, point_label, text, dilate_px, evt: gr.SelectData):
    if st["image"] is None:
        return st, None
    if mode == "text":
        gr.Info("Text mode ignores clicks. Press 'Segment' or switch mode.")
        return st, _render(st)
    x, y = int(evt.index[0]), int(evt.index[1])
    if mode == "box":
        # Two clicks = two opposite corners; a third click starts a new box.
        if len(st["box_clicks"]) == 4:
            st["box_clicks"] = []
        st["box_clicks"] += [x, y]
        if len(st["box_clicks"]) < 4:
            return st, overlay(st["image"], st["mask"], [(x, y)], [])
        x1, y1, x2, y2 = st["box_clicks"]
        st["box_clicks"] = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    else:
        (st["pos"] if point_label == "positive" else st["neg"]).append((x, y))
    return _run_seg(st, mode, text, dilate_px)


def on_segment(st, mode, text, dilate_px):
    """'Segment' button and dilation slider: rerun with the current prompts."""
    if st["image"] is None:
        return st, None
    return _run_seg(st, mode, text, dilate_px)


def on_reset(st):
    st.update(pos=[], neg=[], box_clicks=[], mask=None)
    return st, st["image"]


def on_try_on(st, garment, prompt, seed):
    if st["image"] is None:
        raise gr.Error("Upload a person image first.")
    if st["mask"] is None or not st["mask"].any():
        raise gr.Error("Make a garment mask first.")
    if garment is None:
        raise gr.Error("Upload a reference garment image.")
    return run_try_on(_get_pipe(), st["image"], garment.convert("RGB"),
                      st["mask"], prompt=prompt, seed=int(seed))


def _backend_status():
    def tag(ok):
        return "loaded" if ok else "stub"
    return (f"Backends: segmentation ({tag(HAS_SAM3)}), "
            f"refinement ({tag(HAS_REFINE)}), try-on ({tag(HAS_TRYON)})")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
TITLE = "SwapWear: Garment Try-on with SAM 3 + SDXL Inpainting"

# Neutral black / white / grey theme. In Gradio 6 the theme and css are
# passed to launch(), not to gr.Blocks().
THEME = gr.themes.Monochrome(
    primary_hue="neutral",
    secondary_hue="neutral",
    neutral_hue="neutral",
    radius_size="sm",
    font=[gr.themes.Font(f) for f in ("Helvetica Neue", "Helvetica", "Arial", "sans-serif")],
    font_mono=[gr.themes.Font(f) for f in ("Menlo", "Consolas", "monospace")],
)

CSS = """
.gradio-container { max-width: 1840px !important; margin: 0 auto;
                    padding: 0 24px !important; }
#header h1 { font-weight: 600; margin: 0.2em 0 0.1em 0; }
#header p { color: #555; margin: 0; }
.dark #header p { color: #aaa; }
#status p { font-size: 0.85em; color: #777; text-align: right; margin-top: 1.2em; }
.section-label h3 { font-size: 0.9em; font-weight: 600;
                    text-transform: uppercase; letter-spacing: 0.05em;
                    border-bottom: 1px solid #ccc; padding-bottom: 0.3em;
                    margin: 0.4em 0 0.1em 0; }
footer { display: none !important; }
"""

# Image heights tuned so the whole UI fits on a 1080p laptop / projector
# screen without scrolling.
INPUT_H = 230
VIEW_H = 520


def build_demo():
    with gr.Blocks(title="SwapWear") as demo:
        st = gr.State(new_state())
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown(f"# {TITLE}\n"
                            "1MD049 Contemporary Methods in Visual Data "
                            "Processing, Uppsala University, Group A",
                            elem_id="header")
            with gr.Column(scale=1):
                gr.Markdown(_backend_status(), elem_id="status")

        # Three columns, left to right in pipeline order:
        # inputs + prompts  ->  SAM 3 mask  ->  SDXL inpainting result
        with gr.Row(equal_height=False):
            # ---- 1. Inputs and segmentation prompt ----------------------
            with gr.Column(scale=4, min_width=360):
                gr.Markdown("### 1  Input", elem_classes="section-label")
                with gr.Row():
                    person = gr.Image(type="pil", label="Person image",
                                      height=INPUT_H)
                    garment = gr.Image(type="pil", label="Reference garment",
                                       height=INPUT_H)
                gr.Markdown("### Segmentation prompt",
                            elem_classes="section-label")
                with gr.Row():
                    mode = gr.Radio(["points", "box", "text", "text + points"],
                                    value="points", label="Prompt mode",
                                    scale=3)
                    point_label = gr.Radio(["positive", "negative"],
                                           value="positive",
                                           label="Point label", scale=2)
                with gr.Row():
                    text = gr.Textbox(value="dress", label="Text prompt",
                                      scale=1)
                    dilate = gr.Slider(0, 30, value=5, step=1,
                                       label="Mask dilation (px)", scale=1)

            # ---- 2. SAM 3 mask ------------------------------------------
            with gr.Column(scale=5, min_width=360):
                gr.Markdown("### 2  Mask (SAM 3)", elem_classes="section-label")
                canvas = gr.Image(type="pil", interactive=False, height=VIEW_H,
                                  label="Mask preview (click to add prompts)")
                with gr.Row():
                    seg_btn = gr.Button("Segment", variant="secondary")
                    reset_btn = gr.Button("Reset prompts", variant="secondary")

            # ---- 3. Try-on result ---------------------------------------
            with gr.Column(scale=5, min_width=360):
                gr.Markdown("### 3  Result (SDXL inpainting)",
                            elem_classes="section-label")
                result = gr.Image(type="pil", label="Try-on result",
                                  height=VIEW_H)
                with gr.Row():
                    prompt = gr.Textbox(label="Inpainting prompt (optional)",
                                        scale=3)
                    seed = gr.Number(value=0, precision=0, label="Seed",
                                     scale=1, min_width=80)
                tryon_btn = gr.Button("Run try-on", variant="primary")

        person.upload(on_upload, person, [st, canvas, result])
        canvas.select(on_click, [st, mode, point_label, text, dilate], [st, canvas])
        seg_btn.click(on_segment, [st, mode, text, dilate], [st, canvas])
        dilate.release(on_segment, [st, mode, text, dilate], [st, canvas])
        reset_btn.click(on_reset, st, [st, canvas])
        tryon_btn.click(on_try_on, [st, garment, prompt, seed], result)
    return demo


def launch_demo(share=True):
    # share=True gives a public *.gradio.live URL, which Kaggle needs.
    build_demo().queue().launch(share=share, debug=True, theme=THEME, css=CSS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SwapWear Gradio demo")
    parser.add_argument("--local", action="store_true",
                        help="no public share link")
    args = parser.parse_args()
    launch_demo(share=not args.local)
