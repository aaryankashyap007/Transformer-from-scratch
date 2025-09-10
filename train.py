# train.py
import os
import math
import random
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# import your modules
from encoder import Encoder
from decoder import Decoder
from utils import (
    atomic_save,
    PAD_IDX, SOS_IDX, EOS_IDX,
    build_vocab, ParallelDataset, collate_batch,
    make_padding_mask, make_tgt_mask, make_memory_mask,
    read_parallel_file, read_parallel_files,
)

# ------------------------------
# Transformer wrapper
# ------------------------------
class Transformer(nn.Module):
    def __init__(self,
                 src_vocab_size, tgt_vocab_size,
                 d_model=512, num_heads=8, d_ff=2048, num_layers=6,
                 dropout=0.1, max_len=5000, use_rope=False, use_rpb=False):
        super().__init__()
        self.encoder = Encoder(src_vocab_size, d_model, num_heads, d_ff, num_layers,
                               dropout, max_len, use_rope, use_rpb)
        self.decoder = Decoder(tgt_vocab_size, d_model, num_heads, d_ff, num_layers,
                               dropout, max_len, use_rope, use_rpb)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)
        
        # Initialize output projection
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, src, tgt_in, src_mask=None, tgt_mask=None, memory_mask=None):
        memory, _ = self.encoder(src, src_mask)
        dec_out, _, _ = self.decoder(tgt_in, memory, tgt_mask, memory_mask)
        logits = self.output_proj(dec_out)
        return logits

# ------------------------------
# Training & evaluation functions
# ------------------------------
def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad=1.0, accum_steps=1, log_batches=500):
    model.train()
    total_loss = 0.0
    num_samples = 0
    
    optimizer.zero_grad()
    num_batches = len(dataloader)
    for batch_idx, (src_batch, tgt_batch) in enumerate(dataloader):
        src_batch, tgt_batch = src_batch.to(device), tgt_batch.to(device)
        tgt_input, tgt_target = tgt_batch[:, :-1], tgt_batch[:, 1:]

        src_mask = make_padding_mask(src_batch)
        tgt_mask = make_tgt_mask(tgt_input)
        memory_mask = make_memory_mask(tgt_input, src_batch)

        logits = model(src_batch, tgt_input, src_mask, tgt_mask, memory_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_target.reshape(-1))
        loss = loss / accum_steps   # scale loss for accumulation
        loss.backward()

        if (batch_idx + 1) % accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps * src_batch.size(0)
        num_samples += src_batch.size(0)

        if (batch_idx + 1) % log_batches == 0 or (batch_idx + 1) == num_batches:
            print(f"    Batch {batch_idx+1}/{num_batches}, Loss: {loss.item() * accum_steps:.4f}")

    return total_loss / num_samples if num_samples > 0 else float('inf')

def eval_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for src_batch, tgt_batch in dataloader:
            src_batch, tgt_batch = src_batch.to(device), tgt_batch.to(device)
            tgt_input, tgt_target = tgt_batch[:, :-1], tgt_batch[:, 1:]

            src_mask = make_padding_mask(src_batch)
            tgt_mask = make_tgt_mask(tgt_input)
            memory_mask = make_memory_mask(tgt_input, src_batch)

            logits = model(src_batch, tgt_input, src_mask, tgt_mask, memory_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_target.reshape(-1))
            
            if not torch.isnan(loss):
                total_loss += loss.item() * src_batch.size(0)
                num_samples += src_batch.size(0)
                
    return total_loss / num_samples if num_samples > 0 else float('inf')

# ------------------------------
# Main
# ------------------------------
def main(args):
    if args.use_rope and args.use_rpb:
        raise ValueError("Cannot use both --use_rope and --use_rpb simultaneously")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    print(f"Using device: {device}")

    pos_encoding = "rope" if args.use_rope else "rpb" if args.use_rpb else "sinusoidal"
    save_dir = os.path.join(args.save_dir, f"model_{pos_encoding}")
    os.makedirs(save_dir, exist_ok=True)

    # Initialize variables for resuming
    start_epoch = 1
    train_losses, val_losses = [], []
    src_stoi, src_itos, tgt_stoi, tgt_itos = None, None, None, None

    # Check if resuming from checkpoint
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        
        # Load vocabularies from checkpoint
        src_stoi = checkpoint["src_stoi"]
        src_itos = checkpoint["src_itos"]
        tgt_stoi = checkpoint["tgt_stoi"]
        tgt_itos = checkpoint["tgt_itos"]
        
        # Load training history
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])
        
        start_epoch = checkpoint["epoch"] + 1 + args.resume_epoch_offset
        
        print(f"Resumed from epoch {checkpoint['epoch']}, starting at epoch {start_epoch}")
        if val_losses:
            print(f"Previous best validation loss: {min(val_losses):.4f}")
        
        print(f"Source vocab size: {len(src_itos)}, Target vocab size: {len(tgt_itos)}")
        
    else:
        # Normal training - read data and build vocabularies
        print("Reading data...")
        if args.data_path:
            src_texts, tgt_texts = read_parallel_file(args.data_path)
        elif args.src_file and args.tgt_file:
            src_texts, tgt_texts = read_parallel_files(args.src_file, args.tgt_file)
        else:
            raise ValueError("Must provide either --data_path or both --src_file and --tgt_file")

        assert src_texts, "No data read."

        # Filter out very long sentences (> 100 tokens) to avoid memory issues
        filtered_data = []
        for src, tgt in zip(src_texts, tgt_texts):
            if len(src.split()) <= 100 and len(tgt.split()) <= 100:
                filtered_data.append((src, tgt))
        
        print(f"Filtered from {len(src_texts)} to {len(filtered_data)} sentences")
        src_texts, tgt_texts = zip(*filtered_data)

        combined = list(zip(src_texts, tgt_texts))
        random.seed(42)
        random.shuffle(combined)
        src_texts, tgt_texts = zip(*combined)

        n = len(src_texts)
        n_train = int(n * (1 - args.val_frac - args.test_frac))
        n_val = int(n * args.val_frac)
        train_src, train_tgt = src_texts[:n_train], tgt_texts[:n_train]
        val_src, val_tgt = src_texts[n_train:n_train + n_val], tgt_texts[n_train:n_train + n_val]
        test_src, test_tgt = src_texts[n_train + n_val:], tgt_texts[n_train + n_val:]

        print(f"Train/Val/Test sizes: {len(train_src)}/{len(val_src)}/{len(test_src)}")

        print("Building vocabularies...")
        src_stoi, src_itos = build_vocab(train_src + val_src, max_size=args.src_vocab_size)
        tgt_stoi, tgt_itos = build_vocab(train_tgt + val_tgt, max_size=args.tgt_vocab_size)

        print(f"Source vocab size: {len(src_itos)}, Target vocab size: {len(tgt_itos)}")

    # For resume mode, we still need to recreate the data loaders
    if args.resume:
        # Re-read the data (we need this for data loaders)
        print("Re-reading data for resumed training...")
        if args.data_path:
            src_texts, tgt_texts = read_parallel_file(args.data_path)
        elif args.src_file and args.tgt_file:
            src_texts, tgt_texts = read_parallel_files(args.src_file, args.tgt_file)
        else:
            raise ValueError("Must provide either --data_path or both --src_file and --tgt_file")

        # Apply same filtering and shuffling
        filtered_data = []
        for src, tgt in zip(src_texts, tgt_texts):
            if len(src.split()) <= 100 and len(tgt.split()) <= 100:
                filtered_data.append((src, tgt))
        
        src_texts, tgt_texts = zip(*filtered_data)
        combined = list(zip(src_texts, tgt_texts))
        random.seed(42)
        random.shuffle(combined)
        src_texts, tgt_texts = zip(*combined)

        n = len(src_texts)
        n_train = int(n * (1 - args.val_frac - args.test_frac))
        n_val = int(n * args.val_frac)
        train_src, train_tgt = src_texts[:n_train], tgt_texts[:n_train]
        val_src, val_tgt = src_texts[n_train:n_train + n_val], tgt_texts[n_train:n_train + n_val]
        test_src, test_tgt = src_texts[n_train + n_val:], tgt_texts[n_train + n_val:]

    # Create data loaders
    train_loader = DataLoader(ParallelDataset(train_src, train_tgt, src_stoi, tgt_stoi),
                              batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(ParallelDataset(val_src, val_tgt, src_stoi, tgt_stoi),
                            batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(ParallelDataset(test_src, test_tgt, src_stoi, tgt_stoi),
                             batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    # Create model
    model = Transformer(len(src_itos), len(tgt_itos), args.d_model, args.num_heads, args.d_ff,
                        args.num_layers, args.dropout, args.max_len,
                        use_rope=args.use_rope, use_rpb=args.use_rpb).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)

    # Load model and optimizer state if resuming
    if args.resume:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        print("Loaded model and optimizer states from checkpoint")

    # Fixed learning rate scheduler
    if args.warmup_steps > 0:
        def lr_lambda(step):
            step = max(step, 1)
            warmup_factor = min(step / args.warmup_steps, 1.0)
            decay_factor = (args.d_model ** -0.5) * min(step ** -0.5, step * (args.warmup_steps ** -1.5))
            return warmup_factor * max(decay_factor, 0.1)  # Minimum LR factor
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = None

    # Set best validation loss
    best_val = min(val_losses) if val_losses else float("inf")

    print("Starting training...")
    total_epochs = start_epoch + args.epochs - 1
    for epoch in range(start_epoch, start_epoch + args.epochs):
        print(f"\nEpoch {epoch}/{total_epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, args.clip_grad, args.accum_steps, args.log_batches)
        val_loss = eval_epoch(model, val_loader, criterion, device)

        if scheduler:
            scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, lr={current_lr:.2e}")

        # Check for NaN losses
        if math.isnan(train_loss) or math.isnan(val_loss):
            print("NaN loss detected! Stopping training.")
            break

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
            "src_stoi": src_stoi,
            "src_itos": src_itos,
            "tgt_stoi": tgt_stoi,
            "tgt_itos": tgt_itos,
            "config": vars(args),
        }
        atomic_save(checkpoint, os.path.join(save_dir, "last_model.pt"))

        if val_loss < best_val:
            best_val = val_loss
            atomic_save(checkpoint, os.path.join(save_dir, "best_model.pt"))
            print(f"Saved best_model.pt (val_loss={val_loss:.4f})")

    test_loss = eval_epoch(model, test_loader, criterion, device)
    print(f"Test loss: {test_loss:.4f}")

    # Plot training curve
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train")
    plt.plot(range(1, len(val_losses) + 1), val_losses, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Curve - {pos_encoding.upper()}")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, f"training_curve_{pos_encoding}.png"))
    plt.close()

    checkpoint["test_loss"] = test_loss
    atomic_save(checkpoint, os.path.join(save_dir, "final_model.pt"))
    print("Saved final_model.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Transformer for NMT (Finnish->English)")

    parser.add_argument("--data_path", type=str, default=None,
                        help="Path to parallel corpus file (src\\tgt)")
    parser.add_argument("--src_file", type=str, default=None, help="Path to source file (Finnish)")
    parser.add_argument("--tgt_file", type=str, default=None, help="Path to target file (English)")

    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_frac", type=float, default=0.05)
    parser.add_argument("--test_frac", type=float, default=0.05)

    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=5000)
    parser.add_argument("--src_vocab_size", type=int, default=30000)
    parser.add_argument("--tgt_vocab_size", type=int, default=30000)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=4000)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--accum_steps", type=int, default=1, help="Steps to accumulate gradients (simulate larger batch size)")
    parser.add_argument("--log_batches", type=int, default=500, help="Log training status every N batches")

    # Resume functionality
    parser.add_argument("--resume", type=str, default=None, 
                        help="Path to checkpoint to resume from (e.g., checkpoints_rope/model_rope/best_model.pt)")
    parser.add_argument("--resume_epoch_offset", type=int, default=0,
                        help="Offset to add to resumed epoch numbers for logging")

    # Changed to allow no positional encoding (sinusoidal default)
    parser.add_argument("--use_rope", action="store_true", help="Use RoPE positional encoding")
    parser.add_argument("--use_rpb", action="store_true", help="Use Relative Position Bias")

    parser.add_argument("--no_cuda", action="store_true")

    args = parser.parse_args()

    if not args.resume and not args.data_path and not (args.src_file and args.tgt_file):
        parser.error("Must provide either --resume or --data_path or both --src_file and --tgt_file")
    
    if args.use_rope and args.use_rpb:
        parser.error("Cannot use both --use_rope and --use_rpb simultaneously")

    main(args)
