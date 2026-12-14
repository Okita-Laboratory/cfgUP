"""
Downloads the COCO 2014 validation set and writes one (image, caption) pair per image.
"""
import argparse
import json
import os
from zipfile import ZipFile

from torchvision.datasets.utils import download_url

IMAGES_URL = "http://images.cocodataset.org/zips/val2014.zip"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def main(args):
    for url, folder in [(IMAGES_URL, "val2014"), (ANNOTATIONS_URL, "annotations")]:
        if not os.path.exists(os.path.join(args.data_dir, folder)):
            download_url(url, args.data_dir)
            with ZipFile(os.path.join(args.data_dir, os.path.basename(url))) as f:
                f.extractall(args.data_dir)

    with open(os.path.join(args.data_dir, "annotations", "captions_val2014.json")) as f:
        coco = json.load(f)
    filenames = {image["id"]: image["file_name"] for image in coco["images"]}
    captions = {}
    for annotation in coco["annotations"]:  # keep the first caption of each image
        captions.setdefault(annotation["image_id"], annotation["caption"])

    pairs = [
        {"image_path": os.path.join(args.data_dir, "val2014", filenames[i]), "prompt": caption}
        for i, caption in captions.items()
    ]
    path = os.path.join(args.data_dir, "image_prompt_pairs.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=4)
    print(f"Saved {len(pairs):,} pairs to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="coco_dataset")
    main(parser.parse_args())
