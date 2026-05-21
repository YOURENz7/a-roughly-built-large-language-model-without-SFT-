# -*- coding: utf-8 -*-
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    MultiLayerMultiHeadTransformer,
    create_tokenizer_from_metadata,
)


def choose_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_multihead_checkpoint(path, map_location=None):
    # === [PYTORCH REWRITE: CHECKPOINT LOAD] ===
    # [EQUIVALENT TO NUMPY: 原来的 load_multihead_checkpoint]
    device = choose_device() if map_location is None else map_location
    payload = torch.load(path, map_location=device)

    tokenizer = create_tokenizer_from_metadata(payload["tokenizer_metadata"])
    model_config = payload["model_config"]
    model = MultiLayerMultiHeadTransformer(**model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    history = payload.get("history", [])
    train_config = payload.get("train_config", {})
    return model, tokenizer, history, train_config, device


@torch.no_grad()
def generate_text(
    checkpoint_path,
    prompt,
    max_new_tokens=160,
    temperature=0.9,
    top_k=20,
    mode="sample",
):
    # === [PYTORCH REWRITE: GENERATION ENTRY] ===
    # [EQUIVALENT TO NUMPY: 原来的 generate_text]
    model, tokenizer, history, train_config, device = load_multihead_checkpoint(checkpoint_path)
    prompt_ids = tokenizer.encode(prompt)
    generated_ids = model.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        device=device,
        temperature=temperature,
        top_k=top_k,
        mode=mode,
    )
    return {
        "generated_text": tokenizer.decode(generated_ids),
        "history": history,
        "train_config": train_config,
        "device": str(device),
    }


@torch.no_grad()
def generate_with_model(
    model,
    tokenizer,
    device,
    prompt,
    max_new_tokens=160,
    temperature=0.9,
    top_k=20,
    mode="sample",
):
    # === [PYTORCH REWRITE: DIRECT GENERATION WITH MODEL] ===
    # [EQUIVALENT TO NUMPY: 原来的 generate_with_model]
    prompt_ids = tokenizer.encode(prompt)
    generated_ids = model.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        device=device,
        temperature=temperature,
        top_k=top_k,
        mode=mode,
    )
    return tokenizer.decode(generated_ids)


if __name__ == "__main__":
    save_dir = "D:\\mpl\\mymodel\\checkpoints"
    checkpoint_name = "torch_5_10"
    checkpoint_path = os.path.join(save_dir, f"{checkpoint_name}.pt")

    prompt = "whatdoyoumean"

    print("\n=== PyTorch Text Generation ===")
    print(f"checkpoint = {checkpoint_path}")
    print(f"prompt = {repr(prompt)}")

    sample_result = generate_text(
        checkpoint_path,
        prompt=prompt,
        max_new_tokens=160,
        temperature=0.9,
        top_k=20,
        mode="sample",
    )
    greedy_result = generate_text(
        checkpoint_path,
        prompt=prompt,
        max_new_tokens=160,
        temperature=1.0,
        top_k=None,
        mode="greedy",
    )

    print(f"device = {sample_result['device']}")
    print("\n=== Generated Results ===")
    print("generated_text_sample:")
    print(sample_result["generated_text"])
    print("\ngenerated_text_greedy:")
    print(greedy_result["generated_text"])
