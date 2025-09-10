# print_samples.py
import os
import torch
from torch.utils.data import DataLoader

from train import Transformer, ParallelDataset, collate_batch, PAD_IDX, SOS_IDX, EOS_IDX
from train import read_parallel_file, read_parallel_files
from test import greedy_decode, beam_search_decode, topk_sampling_decode, decode_sentence

def print_samples(ckpt_dir, strategy="greedy", num_samples=10, max_len=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at: {ckpt_path}")
        return

    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)
    config = checkpoint["config"]
    src_itos, tgt_itos = checkpoint["src_itos"], checkpoint["tgt_itos"]
    src_stoi, tgt_stoi = checkpoint["src_stoi"], checkpoint["tgt_stoi"]

    # Build model
    model = Transformer(len(src_itos), len(tgt_itos),
                        config["d_model"], config["num_heads"], config["d_ff"],
                        config["num_layers"], config["dropout"], config["max_len"],
                        config["use_rope"], config["use_rpb"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Load test data
    if config.get("data_path"):
        src_texts, tgt_texts = read_parallel_file(config["data_path"])
    else:
        src_texts, tgt_texts = read_parallel_files(config["src_file"], config["tgt_file"])
    n = len(src_texts)
    n_test = int(n * config["test_frac"])
    test_src, test_tgt = src_texts[-n_test:], tgt_texts[-n_test:]

    if num_samples != "all":
        num_samples = min(int(num_samples), len(test_src))
        test_src, test_tgt = test_src[:num_samples], test_tgt[:num_samples]
    else:
        num_samples = len(test_src)

    test_dataset = ParallelDataset(test_src, test_tgt, src_stoi, tgt_stoi)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)

    decode_fns = {
        "greedy": greedy_decode,
        "beam": beam_search_decode,
        "topk": topk_sampling_decode
    }
    decode_fn = decode_fns.get(strategy.lower(), greedy_decode)

    print(f"\nPrinting {num_samples} samples using {strategy} decoding...\n")

    for i, (src, tgt) in enumerate(test_loader, 1):
        src, tgt = src.to(device), tgt.to(device)
        src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(1)

        out = decode_fn(model, src, src_mask, max_len=max_len)
        pred_sentence = decode_sentence(out[0].tolist(), tgt_itos)
        tgt_sentence = decode_sentence(tgt[0].tolist(), tgt_itos)
        src_sentence = decode_sentence(src[0].tolist(), src_itos)

        print(f"Sample {i}:")
        print(f"  SRC : {src_sentence}")
        print(f"  TGT : {tgt_sentence}")
        print(f"  PRED: {pred_sentence}")
        print("-" * 60)

if __name__ == "__main__":
    # Example usage (you can change these arguments):
    # ckpt_dir = "checkpoints_rope/model_rope"
    # ckpt_dir = "checkpoints_rpb/model_rpb"
    print_samples(
        ckpt_dir="checkpoints_rope/model_rope",
        strategy="greedy",
        num_samples=5
    )
