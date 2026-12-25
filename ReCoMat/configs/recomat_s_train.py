from .common.train import train
from .common.model import model
from .common.optimizer import optimizer
from .common.scheduler import lr_multiplier
from .common.dataloader import dataloader, train_dataset

train.max_iter = int(43100 / 16 / 2 * 30)
train.checkpointer.period = int(43100 / 16 / 2 * 2)

model.backbone.topk = 0.25
model.backbone.multi_score = True
model.backbone.window_block_indexes = [0, 1, 3, 4, 6, 7, 9, 10]
model.backbone.max_number_token = 18500
model.distill = True

model.teacher_backbone.window_block_indexes = [0, 1, 3, 4, 6, 7, 9, 10]

optimizer.lr = 5e-4
lr_multiplier.scheduler.values = [1.0, 0.1, 0.05]
lr_multiplier.scheduler.milestones = [
    int(43100 / 16 / 2 * 6),
    int(43100 / 16 / 2 * 26),
]
lr_multiplier.scheduler.num_updates = train.max_iter
lr_multiplier.warmup_length = 250 / train.max_iter

train.init_checkpoint = "./pretrained/ViTMatte_S_Com_with_teacher.pth"
train.output_dir = "./outputoftrain"

dataloader.train.batch_size = 16
dataloader.train.num_workers = 2
