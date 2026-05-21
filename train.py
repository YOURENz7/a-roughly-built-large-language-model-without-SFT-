# -*- coding: utf-8 -*-
import json
import math
import os
import sys
from dataclasses import asdict, dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    MultiLayerMultiHeadTransformer,
    build_context_dataset,
    create_tokenizer,
    ensure_dir,
    random_train_val_split,
)


@dataclass
class TrainConfig:
    # === [PYTORCH REWRITE: TRAINING CONFIG] ===
    # [EQUIVALENT TO NUMPY: 原来的 train_config]
    context_size: int = 128
    n_embd: int = 128
    hidden_size: int = 512
    n_head: int = 4
    n_layer: int = 4
    dropout_p: float = 0.1
    batch_size: int = 64
    eval_batch_size: int = 128
    num_epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    grad_clip: float = 1.0
    val_ratio: float = 0.1
    print_every: int = 50
    eval_every: int = 100
    early_stopping_patience: int = 8
    tokenizer_type: str = "char"
    tokenizer_model_name: str = "gpt2"
    checkpoint_name: str = "torch_transformer"
    random_seed: int = 42


def load_text_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_training_text(source):
    if os.path.isfile(source):
        return load_text_file(source)
    return source


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_to_device(batch, device):
    x, y = batch
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def make_lr_lambda(warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return lr_lambda


def save_multihead_checkpoint(path, model, tokenizer, history, train_config):
    # === [PYTORCH REWRITE: CHECKPOINT SAVE] ===
    # [EQUIVALENT TO NUMPY: 原来的 np.savez checkpoint 保存]
    ensure_dir(path)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.export_config(),
        "tokenizer_metadata": tokenizer.export_metadata(),
        "train_config": asdict(train_config),
        "history": history,
    }
    torch.save(payload, path)


@torch.no_grad()
def evaluate_model(model, loader, device, amp_enabled):
    # === [PYTORCH REWRITE: EVAL LOSS WITHOUT BACKWARD] ===
    # [EQUIVALENT TO NUMPY: eval_loss + eval loop]
    model.eval()
    losses = []
    autocast_device = "cuda" if device.type == "cuda" else "cpu"
    for batch in loader:
        x, y = collate_to_device(batch, device)
        with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
            _, loss = model(x, y)
        losses.append(loss.detach().float().item())
    return float(sum(losses) / max(1, len(losses)))


def train_multihead_transformer_model(text: str, config: TrainConfig):
    # === [PYTORCH REWRITE: FULL TRAINING LOOP] ===
    # [EQUIVALENT TO NUMPY: train_multihead_transformer_model 主流程]
    seed_everything(config.random_seed)
    device = choose_device()
    tokenizer = create_tokenizer(
        text,
        tokenizer_type=config.tokenizer_type,
        tokenizer_model_name=config.tokenizer_model_name,
    )

    token_ids = tokenizer.encode(text)
    x, y = build_context_dataset(token_ids, config.context_size)
    x_train, y_train, x_val, y_val = random_train_val_split(
        x,
        y,
        val_ratio=config.val_ratio,
        seed=config.random_seed,
    )

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=config.eval_batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model = MultiLayerMultiHeadTransformer(
        vocab_size=tokenizer.vocab_size,
        context_size=config.context_size,
        n_embd=config.n_embd,
        hidden_size=config.hidden_size,
        n_head=config.n_head,
        n_layer=config.n_layer,
        dropout_p=config.dropout_p,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    total_steps = config.num_epochs * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(config.warmup_steps, total_steps),
    )

    amp_enabled = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    history = []
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    global_step = 0

    print(f"device={device}")
    print(
        f"training_samples={len(x_train)} validation_samples={len(x_val)} "
        f"batch_size={config.batch_size}"
    )

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        for batch in train_loader:
            global_step += 1
            xb, yb = collate_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
                _, loss = model(xb, yb)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss = float(loss.detach().float().item())
            val_loss = None

            if global_step % config.eval_every == 0:
                val_loss = evaluate_model(model, val_loader, device, amp_enabled)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1

            history.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            if global_step == 1 or global_step % config.print_every == 0:
                if val_loss is None:
                    print(
                        f"epoch={epoch:2d} step={global_step:5d} "
                        f"train_loss={train_loss:.4f} lr={optimizer.param_groups[0]['lr']:.6f}"
                    )
                else:
                    print(
                        f"epoch={epoch:2d} step={global_step:5d} "
                        f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                        f"lr={optimizer.param_groups[0]['lr']:.6f}"
                    )

            if patience_counter >= config.early_stopping_patience:
                print(
                    f"early_stopping_triggered step={global_step} "
                    f"best_val_loss={best_val_loss:.4f}"
                )
                break

        if patience_counter >= config.early_stopping_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_val_loss = evaluate_model(model, val_loader, device, amp_enabled)
    return model, tokenizer, history, final_val_loss, device


if __name__ == "__main__":
    save_dir = "D:\\mpl\\mymodel\\checkpoints"
    # 使用高质量对话数据集（约52K条指令跟随对话，20MB）
    text_source = "D:\\mpl\\mymodel\\alpaca_corpus.txt"

    config = TrainConfig(
        # === [TUNED DEFAULTS FOR LARGE DIALOGUE CORPUS] ===
        # 使用BPE分词器处理英文对话数据
        tokenizer_type="bpe",
        tokenizer_model_name="gpt2",
        context_size=256,
        n_embd=512,
        hidden_size=1024,
        n_head=8,
        n_layer=6,
        dropout_p=0.15,
        batch_size=32,
        eval_batch_size=64,
        num_epochs=8,
        lr=2e-4,
        weight_decay=0.01,
        warmup_steps=1000,
        grad_clip=1.0,
        eval_every=2000,
        print_every=100,
        checkpoint_name="torch_dialogue_bpe",
    )

    checkpoint_path = os.path.join(save_dir, f"{config.checkpoint_name}.pt")
    sample_text = load_training_text(text_source)

    print(f"\n=== Loading text from: {text_source} ===")
    print(f"Loaded text length: {len(sample_text)} characters")
    print("\n=== PyTorch Multi-Head Training ===")

    model, tokenizer, history, final_val_loss, device = train_multihead_transformer_model(
        sample_text,
        config,
    )

    final_train_loss = history[-1]["train_loss"]
    print("final_train_loss =", final_train_loss)
    print("final_val_loss =", final_val_loss)

    save_multihead_checkpoint(
        checkpoint_path,
        model.cpu(),
        tokenizer,
        history,
        config,
    )
    print("saved_checkpoint =", checkpoint_path)
