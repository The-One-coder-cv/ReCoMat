import os

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from detectron2.config import LazyCall as L

from data import ImageFileTrain, DataGenerator

# Set RECOMAT_ADOBE_ROOT to the root of the Adobe Composition-1K training data.
# Expected subdirectories: alpha/, fg/, and train2014/ (background images).
ADOBE_ROOT = os.environ.get("RECOMAT_ADOBE_ROOT", "./datasets/Adobe")

train_dataset = L(DataGenerator)(
    data=L(ImageFileTrain)(
        alpha_dir=os.path.join(ADOBE_ROOT, "alpha"),
        fg_dir=os.path.join(ADOBE_ROOT, "fg"),
        bg_dir=os.path.join(ADOBE_ROOT, "train2014"),
        alpha_ext=os.environ.get("RECOMAT_ALPHA_EXT", ".jpg"),
        fg_ext=os.environ.get("RECOMAT_FG_EXT", ".jpg"),
        bg_ext=os.environ.get("RECOMAT_BG_EXT", ".jpg"),
        root=ADOBE_ROOT,
    ),
    phase="train",
)

dataloader = OmegaConf.create()
dataloader.train = L(DataLoader)(
    dataset=train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True,
)
