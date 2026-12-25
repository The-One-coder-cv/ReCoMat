from .common.model import model
from .common.train import train

model.teacher_backbone = None
model.distill = False
model.backbone.topk = 0.25
model.backbone.multi_score = True
model.backbone.window_block_indexes = [0, 1, 3, 4, 6, 7, 9, 10]
model.backbone.max_number_token = 18500

train.device = "cuda"
