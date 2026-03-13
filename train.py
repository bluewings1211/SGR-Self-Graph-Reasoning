from src.seed import seed_everything
from data.utils.dataset import ReasoningDataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from model.reasoningLLM_ori import ReasoningLLM
from src.config import parse_args
from model.trainer import Trainer
from src.collate import collate_fn
import os
import json


def main(args):
    # 1. set up
    seed = args.seed
    seed_everything(seed)

    # DeepSpeed 分散式初始化
    use_deepspeed = args.deepspeed is not None
    if use_deepspeed:
        import deepspeed
        deepspeed.init_distributed()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if local_rank == 0:
        print(args)
        print(f"World size: {world_size}")

    # 2. Dataset Building
    dataset = ReasoningDataset(args.dataset_name)
    split = dataset.get_splits()

    train_dataset = [dataset[i] for i in split['train']]
    val_dataset = [dataset[i] for i in split['val']]

    # 3. DataLoader
    if use_deepspeed and world_size > 1:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  sampler=train_sampler, collate_fn=collate_fn)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, collate_fn=collate_fn)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_fn, drop_last=True)

    # 4. Model Building
    model = ReasoningLLM(args)

    # 4.5 Cross-phase warm start: load LoRA weights from previous phase
    if args.init_lora_from:
        if local_rank == 0:
            print(f"[LCL] Loading LoRA weights from previous phase: {args.init_lora_from}")
        model.load_lora_weights(args.init_lora_from)
        if local_rank == 0:
            print(f"[LCL] Cross-phase warm start complete")

    # 5. Training
    ds_config = None
    if use_deepspeed:
        with open(args.deepspeed) as f:
            ds_config = json.load(f)

    trainer = Trainer(model, train_loader, val_loader, args, ds_config=ds_config)
    trainer.train()


if __name__ == "__main__":
    args = parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("===== Configuration =====")
        for k, v in vars(args).items():
            print(f"{k}: {v}")
        print("=========================")

    main(args)
