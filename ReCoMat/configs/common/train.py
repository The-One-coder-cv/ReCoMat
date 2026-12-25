train = dict(
    output_dir="./outputoftrain",
    init_checkpoint="",
    max_iter=40406,
    amp=dict(enabled=False),
    ddp=dict(
        broadcast_buffers=True,
        find_unused_parameters=False,
        fp16_compression=True,
    ),
    checkpointer=dict(period=5000, max_to_keep=10),
    eval_period=5000,
    log_loss_period=10,
    log_image_period=2000,
    device="cuda",
)
