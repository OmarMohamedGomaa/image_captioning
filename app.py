"""Gradio UI: upload an image, get a generated caption back.

Usage:
    python app.py --checkpoint caption_model.pth
    python app.py --checkpoint caption_model.pth --share   # temporary public link
"""

import argparse

import gradio as gr

from image_captioning.checkpoint import load_checkpoint
from image_captioning.config import cfg, get_device
from image_captioning.data.dataset import build_transform
from image_captioning.engine.inference import generate_caption
from image_captioning.models.feature_extractor import build_feature_extractor


def load_pipeline(checkpoint_path: str):
    device = get_device()
    caption_model, vocab, max_len = load_checkpoint(checkpoint_path, device)
    feature_extractor = build_feature_extractor(device)
    transform = build_transform()
    return caption_model, feature_extractor, vocab, max_len, transform, device


def build_app(checkpoint_path: str) -> gr.Interface:
    caption_model, feature_extractor, vocab, max_len, transform, device = load_pipeline(checkpoint_path)

    def predict(image):
        if image is None:
            return ""
        image_tensor = transform(image.convert("RGB"))
        return generate_caption(caption_model, feature_extractor, vocab, image_tensor, device, max_len)

    return gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Upload an image"),
        outputs=gr.Textbox(label="Generated caption"),
        title="Image Captioning",
        description=(
            "ResNet-50 + LSTM image captioning model, trained on Flickr8k. "
            "Upload a photo to get an automatically generated caption."
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=cfg.checkpoint_path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio link")
    args = parser.parse_args()

    demo = build_app(args.checkpoint)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
