import gc
import torch

from huggingface_hub import login
from kaggle_secrets import UserSecretsClient
from transformers import (
    Sam3Model,
    Sam3Processor,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
)


def load_model():
    global point_model, point_processor, text_model, text_processor
    point_model = point_processor = None
    text_model = text_processor = None
    
    login(token=UserSecretsClient().get_secret("HF_TOKEN"))

    model_id = "facebook/sam3"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32



    print(f"Environment ready")
    return model_id, device, dtype


model_id, device, dtype = load_model()


def init_point_model():
    global point_model, point_processor, text_model, text_processor

    if point_model is not None:
        return point_model, point_processor

    text_model = text_processor = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    point_model = Sam3TrackerModel.from_pretrained(
        model_id, torch_dtype=dtype
    ).to(device).eval()

    point_processor = Sam3TrackerProcessor.from_pretrained(model_id)
    return point_model, point_processor


def init_text_model():
    global point_model, point_processor, text_model, text_processor

    if text_model is not None:
        return text_model, text_processor

    point_model = point_processor = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    text_model = Sam3Model.from_pretrained(
        model_id, torch_dtype=dtype
    ).to(device).eval()

    text_processor = Sam3Processor.from_pretrained(model_id)
    return text_model, text_processor

