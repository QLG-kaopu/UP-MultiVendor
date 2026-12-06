"""ImageFolder loading and classification metrics for the YOLO26 recipe."""

import hashlib
import json
import os
from multiprocessing.pool import ThreadPool
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import torch
from PIL import Image
from torchvision import datasets, transforms

from up.utils.env.dist_helper import env


def classification_data(root):
    root = Path(root).resolve()
    train = root / "train"
    val = next(
        (
            root / name
            for name in ("val", "validation", "valid")
            if (root / name).is_dir()
        ),
        None,
    )
    if not train.is_dir() or val is None:
        raise FileNotFoundError("Expected classification train and validation folders")
    names = dict(enumerate(sorted(p.name for p in train.iterdir() if p.is_dir())))
    return {"train": train, "val": val, "names": names, "nc": len(names)}


def classification_transform(size, args=None):
    normalize = transforms.Normalize((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    if args is None:
        return transforms.Compose(
            [
                transforms.Resize(size),
                transforms.CenterCrop(size),
                transforms.ToTensor(),
                normalize,
            ]
        )
    sequence = [transforms.RandomResizedCrop(size, scale=(1.0 - args.scale, 1.0))]
    if args.fliplr > 0:
        sequence.append(transforms.RandomHorizontalFlip(args.fliplr))
    if args.flipud > 0:
        sequence.append(transforms.RandomVerticalFlip(args.flipud))
    policies = {
        "randaugment": transforms.RandAugment,
        "augmix": transforms.AugMix,
        "autoaugment": transforms.AutoAugment,
    }
    if args.auto_augment:
        sequence.append(
            policies[args.auto_augment](
                interpolation=transforms.InterpolationMode.BILINEAR
            )
        )
    else:
        sequence.append(
            transforms.ColorJitter(
                brightness=args.hsv_v,
                contrast=args.hsv_v,
                saturation=args.hsv_s,
                hue=args.hsv_h,
            )
        )
    sequence.extend(
        [
            transforms.ToTensor(),
            normalize,
            transforms.RandomErasing(p=args.erasing, inplace=True),
        ]
    )
    return transforms.Compose(sequence)


def valid_image(sample):
    try:
        with Image.open(sample[0]) as image:
            image.verify()
            return min(image.size) > 9
    except (OSError, ValueError, SyntaxError):
        return False


def verified_samples(root, samples):
    """Cache the validity scan while retaining ImageFolder's sample order."""
    cache_path = root.with_name(f"{root.name}.up-images.json")
    signature = hashlib.sha256()
    for filename, label in samples:
        try:
            stat = os.stat(filename)
            key = (filename, label, stat.st_size, stat.st_mtime_ns)
        except OSError:
            key = (filename, label)
        signature.update(json.dumps(key).encode())
    digest = signature.hexdigest()
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached["signature"] == digest:
            return [samples[index] for index in cached["valid"]]
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        pass

    with ThreadPool(min(8, os.cpu_count() or 1)) as pool:
        indices = [
            index
            for index, valid in enumerate(pool.imap(valid_image, samples, chunksize=64))
            if valid
        ]
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=cache_path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump({"signature": digest, "valid": indices}, stream)
        temporary.replace(cache_path)
    except OSError:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return [samples[index] for index in indices]


class ClassificationDataset:
    def __init__(self, root, args, augment):
        root = Path(root)
        base = datasets.ImageFolder(str(root), allow_empty=True)
        samples = base.samples
        if augment and args.fraction < 1:
            samples = samples[: round(len(samples) * args.fraction)]
        # ImageNet and the reference configs use uncached image reads.
        if args.cache:
            raise ValueError("YOLO26 classification supports the uncached recipe")
        self.samples = verified_samples(root, samples)
        self.torch_transforms = classification_transform(
            args.imgsz, args if augment else None
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        filename, label = self.samples[index]
        image = cv2.imread(filename)
        if image is None:
            raise ValueError(f"Unable to read classification image {filename}")
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return {"img": self.torch_transforms(image), "cls": label}


class ClassificationValidator:
    def __init__(self, loader, save_dir, args):
        self.save_dir = save_dir
        self.predictions, self.labels = [], []

    def init_metrics(self, model):
        self.names = model.names

    def postprocess(self, raw):
        return raw[0] if isinstance(raw, (tuple, list)) else raw

    def update_metrics(self, predictions, batch):
        self.predictions.append(
            predictions.argsort(1, descending=True)[:, : min(5, len(self.names))]
            .to(torch.int32)
            .cpu()
        )
        self.labels.append(batch["cls"].to(torch.int32).cpu())

    def gather_stats(self):
        if env.distributed:
            gathered = [None] * env.world_size if env.is_master() else None
            torch.distributed.gather_object(
                (self.predictions, self.labels), gathered, dst=0
            )
            if gathered is not None:
                self.predictions = [
                    pred for predictions, _ in gathered for pred in predictions
                ]
                self.labels = [label for _, labels in gathered for label in labels]

    def get_stats(self):
        correct = (
            torch.cat(self.labels)[:, None] == torch.cat(self.predictions)
        ).float()
        top1, top5 = (
            torch.stack((correct[:, 0], correct.max(1).values), dim=1).mean(0).tolist()
        )
        return {
            "metrics/accuracy_top1": top1,
            "metrics/accuracy_top5": top5,
            "fitness": (top1 + top5) / 2,
        }
