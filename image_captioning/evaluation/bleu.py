"""BLEU-1..4 evaluation against grouped reference captions."""

import os
import random
from collections import defaultdict

from PIL import Image

from ..engine.inference import generate_caption


def build_references(dataset, indices):
    """Group all ground-truth captions per image (Flickr8k has 5 per image)."""
    refs = defaultdict(list)
    for i in indices:
        image_name, caption = dataset.samples[i]
        refs[image_name].append(str(caption).split())
    return refs


def evaluate_bleu(caption_model, feature_extractor, vocab, dataset, references_by_image,
                   device, max_len: int, max_images: int = 200, seed: int = 42):
    """Generate one caption per unique image and score against all its reference
    captions. max_images caps runtime since generation is greedy, one image at a
    time - set to None to evaluate on the full set."""
    # Imported lazily so the rest of the package doesn't require nltk unless
    # BLEU evaluation is actually used.
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    caption_model.eval()
    smoothie = SmoothingFunction().method4

    image_names = list(references_by_image.keys())
    if max_images is not None and max_images < len(image_names):
        random.seed(seed)
        image_names = random.sample(image_names, max_images)

    references_list = []
    hypotheses_list = []

    for image_name in image_names:
        image_path = os.path.join(dataset.image_dir, image_name)
        image = Image.open(image_path).convert("RGB")
        image_tensor = dataset.transform(image)

        hypothesis = generate_caption(
            caption_model, feature_extractor, vocab, image_tensor, device, max_len
        ).split()
        references = references_by_image[image_name]

        hypotheses_list.append(hypothesis)
        references_list.append(references)

    scores = {}
    for n, weights in [(1, (1, 0, 0, 0)),
                        (2, (0.5, 0.5, 0, 0)),
                        (3, (1 / 3, 1 / 3, 1 / 3, 0)),
                        (4, (0.25, 0.25, 0.25, 0.25))]:
        scores[f"BLEU-{n}"] = corpus_bleu(
            references_list, hypotheses_list, weights=weights, smoothing_function=smoothie
        )

    for name, value in scores.items():
        print(f"{name}: {value:.4f}")

    return scores
