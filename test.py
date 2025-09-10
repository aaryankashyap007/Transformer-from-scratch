# test.py
import os
import torch
from torch.utils.data import DataLoader
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from train import Transformer
from utils import (
    PAD_IDX, SOS_IDX, EOS_IDX,
    ParallelDataset, collate_batch,
    read_parallel_file, read_parallel_files,
    greedy_decode, beam_search_decode, topk_sampling_decode,
    decode_sentence, save_bleu_scores, get_config_name,
)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Ask interactively
    print("Choose checkpoint type:")
    print("1. RoPE\n2. RPB")
    ck_choice = input("Enter choice [1/2]: ").strip()

    if ck_choice == "1":
        ckpt_dir = "checkpoints_rope/model_rope"
        config_type = "RoPE"
    elif ck_choice == "2":
        ckpt_dir = "checkpoints_rpb/model_rpb"
        config_type = "RPB"
    else:
        print("Invalid choice. Using RoPE.")
        ckpt_dir = "checkpoints_rope/model_rope"
        config_type = "RoPE"

    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found at: {ckpt_path}")
        return
    
    checkpoint = torch.load(ckpt_path, map_location=device)

    config = checkpoint["config"]
    src_itos, tgt_itos = checkpoint["src_itos"], checkpoint["tgt_itos"]
    src_stoi, tgt_stoi = checkpoint["src_stoi"], checkpoint["tgt_stoi"]

    model = Transformer(len(src_itos), len(tgt_itos),
                        config["d_model"], config["num_heads"], config["d_ff"],
                        config["num_layers"], config["dropout"], config["max_len"],
                        config["use_rope"], config["use_rpb"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Generate configuration name
    config_name = get_config_name(ckpt_dir, config)
    print(f"Configuration: {config_name}")

    # Load test data
    if config.get("data_path"):
        src_texts, tgt_texts = read_parallel_file(config["data_path"])
    else:
        src_texts, tgt_texts = read_parallel_files(config["src_file"], config["tgt_file"])
    n = len(src_texts)
    n_test = int(n * config["test_frac"])
    test_src, test_tgt = src_texts[-n_test:], tgt_texts[-n_test:]

    # Ask how many samples
    limit = input(f"Test set has {len(test_src)} sentences. How many to evaluate? (e.g. 50, or 'all'): ").strip()
    if limit.lower() != "all":
        limit = int(limit)
        test_src, test_tgt = test_src[:limit], test_tgt[:limit]
    else:
        limit = len(test_src)

    test_dataset = ParallelDataset(test_src, test_tgt, src_stoi, tgt_stoi)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=collate_batch)

    # Ask decoding strategy
    print("Choose decoding strategy:")
    print("1. Greedy\n2. Beam Search\n3. Top-k Sampling")
    dec_choice = input("Enter choice [1/2/3]: ").strip()

    decoding_strategies = {
        "1": "Greedy",
        "2": "BeamSearch", 
        "3": "TopK"
    }
    
    decoding_name = decoding_strategies.get(dec_choice, "Greedy")

    preds, refs = [], []
    total_samples = len(test_src)
    
    print(f"\nEvaluating {total_samples} samples using {decoding_name} decoding...")
    
    for i, (src, tgt) in enumerate(test_loader, 1):
        src, tgt = src.to(device), tgt.to(device)
        src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(1)

        if dec_choice == "1":
            out = greedy_decode(model, src, src_mask, max_len=50)
        elif dec_choice == "2":
            out = beam_search_decode(model, src, src_mask, max_len=50)
        else:
            out = topk_sampling_decode(model, src, src_mask, max_len=50)

        pred_sentence = decode_sentence(out[0].tolist(), tgt_itos)
        tgt_sentence = decode_sentence(tgt[0].tolist(), tgt_itos)

        def normalize(text):
            return text.lower().strip()

        preds.append(word_tokenize(normalize(pred_sentence)))
        refs.append([word_tokenize(normalize(tgt_sentence))])
        
        # Print progress on same line
        print(f"\rProgress: {i}/{total_samples} ({i/total_samples*100:.1f}%)", end="", flush=True)

    print()  # New line after progress
    
    # BLEU with smoothing
    smooth = SmoothingFunction().method7

    bleu1 = corpus_bleu(refs, preds, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(refs, preds, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(refs, preds, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(refs, preds, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    bleu_scores = [bleu1, bleu2, bleu3, bleu4]

    print("\nBLEU scores:")
    print(f"BLEU-1: {bleu1:.4f}")
    print(f"BLEU-2: {bleu2:.4f}")
    print(f"BLEU-3: {bleu3:.4f}")
    print(f"BLEU-4 (default weighted): {bleu4:.4f}")

    # Save results to file
    saved_file = save_bleu_scores(config_name, decoding_name, bleu_scores, total_samples)
    
    print(f"\nEvaluation complete!")

if __name__ == "__main__":
    main()
