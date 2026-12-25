import argparse
import os
from os.path import join as opj

import torch
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def find_same_stem_file(folder, filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    for ext in IMAGE_EXTS:
        candidate = opj(folder, stem + ext)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"No trimap with stem '{stem}' was found in '{folder}'. "
        f"Supported extensions: {IMAGE_EXTS}"
    )


class MattingInferenceDataset(Dataset):
    """Load RGB images and corresponding trimaps for alpha-matte inference."""

    def __init__(self, data_dir, layout="standard"):
        self.data_dir = os.path.abspath(data_dir)
        if layout == "standard":
            self.image_dir = opj(self.data_dir, "merged")
            self.trimap_dir = opj(self.data_dir, "trimaps")
        elif layout == "aim":
            self.image_dir = opj(self.data_dir, "original")
            self.trimap_dir = opj(self.data_dir, "trimap")
        else:
            raise ValueError("layout must be either 'standard' or 'aim'")

        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not os.path.isdir(self.trimap_dir):
            raise FileNotFoundError(f"Trimap directory not found: {self.trimap_dir}")

        self.image_names = sorted(
            f for f in os.listdir(self.image_dir)
            if os.path.isfile(opj(self.image_dir, f)) and f.endswith(IMAGE_EXTS)
        )
        if not self.image_names:
            raise RuntimeError(f"No supported images found in {self.image_dir}")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        image_name = self.image_names[index]
        image_path = opj(self.image_dir, image_name)
        trimap_path = find_same_stem_file(self.trimap_dir, image_name)

        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(trimap_path) as im:
            trimap = im.convert("L")

        if image.size != trimap.size:
            raise ValueError(
                f"Image/trimap size mismatch for {image_name}: "
                f"{image.size} vs {trimap.size}"
            )

        return {
            "image": F.to_tensor(image),
            "trimap": F.to_tensor(trimap),
            "image_name": image_name,
        }


def run_inference(
    config_path,
    checkpoint_path,
    data_dir,
    output_dir,
    max_number_token=18500,
    layout="standard",
    device="cuda",
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    cfg = LazyConfig.load(config_path)
    cfg.model.teacher_backbone = None
    cfg.model.distill = False
    cfg.model.backbone.max_number_token = int(max_number_token)
    cfg.train.device = device

    model = instantiate(cfg.model).to(device)
    model.eval()

    DetectionCheckpointer(model).load(checkpoint_path)

    dataset = MattingInferenceDataset(data_dir=data_dir, layout=layout)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(output_dir, exist_ok=True)

    with torch.inference_mode():
        for batch in tqdm(loader, desc="ReCoMat inference"):
            image = batch["image"].to(model.device)
            trimap = batch["trimap"].to(model.device)

            outputs, _, _ = model(
                {"image": image, "trimap": trimap},
                patch_decoder=True,
            )

            alpha = outputs["phas"].squeeze(0).squeeze(0).clamp_(0.0, 1.0)
            trimap_2d = trimap.squeeze(0).squeeze(0)

            alpha[trimap_2d <= 0.0] = 0.0
            alpha[trimap_2d >= 1.0] = 1.0

            image_name = batch["image_name"][0]
            output_name = os.path.splitext(image_name)[0] + ".png"
            F.to_pil_image(alpha.cpu()).save(opj(output_dir, output_name))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run high-resolution image matting with ReCoMat."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/recomat_s_inference.py",
        help="ReCoMat-S inference configuration.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputoftrain/recomat.pth",
        help="Path to the trained ReCoMat checkpoint.",
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="inference_results",
    )
    parser.add_argument(
        "--max-number-token",
        type=int,
        default=18500,
        help="Maximum number of tokens allocated to global attention.",
    )
    parser.add_argument(
        "--layout",
        choices=("standard", "aim"),
        default="standard",
        help="Dataset directory layout.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Inference device, e.g. cuda or cpu.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_inference(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_number_token=args.max_number_token,
        layout=args.layout,
        device=args.device,
    )
