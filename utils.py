import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from typing import List
from torch.utils.data import Dataset

# --------------------------------------------------
# Sinusoidal Positional Encoding (Standard Transformer)
# --------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:seq_len, :, :].transpose(0, 1)

# --------------------------------------------------
# Rotary Positional Embeddings (RoPE)
# --------------------------------------------------
def apply_rope(x):
    batch, num_heads, seq_len, d_k = x.size()
    assert d_k % 2 == 0, "d_k must be even for RoPE"

    pos = torch.arange(seq_len, dtype=torch.float, device=x.device)
    dim = torch.arange(0, d_k, 2, dtype=torch.float, device=x.device)
    freq = torch.exp(-math.log(10000.0) * dim / d_k)

    angles = pos[:, None] * freq[None, :]
    cos = torch.cos(angles).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(angles).unsqueeze(0).unsqueeze(0)

    x1 = x[..., ::2]
    x2 = x[..., 1::2]

    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

# --------------------------------------------------
# Relative Position Bias (RPB)
# --------------------------------------------------
class RelativePositionBias(nn.Module):
    def __init__(self, num_heads, max_len=5000):
        super().__init__()
        self.num_heads = num_heads
        self.max_len = max_len
        self.bias_table = nn.Parameter(torch.zeros(2 * max_len - 1, num_heads))
        nn.init.normal_(self.bias_table, std=0.02)

    def forward(self, q_len, k_len=None):
        if k_len is None:
            k_len = q_len
        q_pos = torch.arange(q_len, dtype=torch.long, device=self.bias_table.device)
        k_pos = torch.arange(k_len, dtype=torch.long, device=self.bias_table.device)
        rel_pos = q_pos[:, None] - k_pos[None, :]
        rel_pos_shifted = rel_pos + self.max_len - 1
        rel_pos_shifted = rel_pos_shifted.clamp(0, 2 * self.max_len - 2)
        bias = self.bias_table[rel_pos_shifted]
        return bias.permute(2, 0, 1)

# --------------------------------------------------
# Scaled Dot-Product Attention
# --------------------------------------------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k, rpb=None, use_rope=False, causal=False):
        super().__init__()
        self.d_k = d_k
        self.rpb = rpb
        self.use_rope = use_rope
        self.causal = causal

    def forward(self, Q, K, V, mask=None):
        bsz, n_heads, q_len, d_k = Q.size()
        k_len = K.size(2)

        if self.use_rope:
            Q = apply_rope(Q)
            K = apply_rope(K)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if self.rpb is not None:
            bias = self.rpb(q_len, k_len)
            scores = scores + bias.unsqueeze(0)

        if self.causal:
            causal_mask = torch.triu(torch.ones((q_len, k_len), device=scores.device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        scores = torch.clamp(scores, min=-1e4, max=1e4)
        attn_weights = F.softmax(scores, dim=-1)
        if self.training:
            attn_weights = F.dropout(attn_weights, p=0.1, training=True)
        
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

# --------------------------------------------------
# Multi-Head Attention
# --------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, use_rope=False, use_rpb=False, max_len=5000, causal=False):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self._init_weights()

        rpb = RelativePositionBias(num_heads, max_len) if use_rpb else None
        self.attention = ScaledDotProductAttention(self.d_k, rpb, use_rope, causal)

    def _init_weights(self):
        for module in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        Q_proj = self.W_q(Q)
        K_proj = self.W_k(K)
        V_proj = self.W_v(V)

        Qh = Q_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        Kh = K_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        Vh = V_proj.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        output, attn_weights = self.attention(Qh, Kh, Vh, mask)

        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.W_o(output), attn_weights

# --------------------------------------------------
# Feed Forward Network
# --------------------------------------------------
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

# --------------------------------------------------
# Helper: subsequent (causal) mask
# --------------------------------------------------
def create_subsequent_mask(tgt_len, device=None):
    mask = torch.triu(torch.ones((tgt_len, tgt_len), device=device), diagonal=1).bool()
    return (mask == 0).unsqueeze(0).unsqueeze(0)

# ==================================================
# === NEWLY ADDED UTILS FROM TRAIN + TEST ===========
# ==================================================

# ------------------------------
# Atomic save
# ------------------------------
def atomic_save(obj, path):
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path, _use_new_zipfile_serialization=False)
    os.replace(tmp_path, path)

# ------------------------------
# Special tokens
# ------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3

# ------------------------------
# Tokenizer + vocab
# ------------------------------
def tokenize(text: str) -> List[str]:
    return text.strip().split()

def build_vocab(sentences: List[str], max_size: int = 30000, min_freq: int = 1):
    counter = Counter()
    for s in sentences:
        counter.update(tokenize(s))
    most_common = [(tok, freq) for tok, freq in counter.items() if freq >= min_freq]
    most_common.sort(key=lambda x: -x[1])
    most_common = most_common[: max(0, max_size - len(SPECIAL_TOKENS))]
    itos = SPECIAL_TOKENS + [tok for tok, _ in most_common]
    stoi = {tok: i for i, tok in enumerate(itos)}
    return stoi, itos

def encode_sentence(s: str, stoi, add_sos_eos: bool = True):
    toks = tokenize(s)
    ids = [stoi.get(t, UNK_IDX) for t in toks]
    if add_sos_eos:
        ids = [SOS_IDX] + ids + [EOS_IDX]
    return ids

# ------------------------------
# Dataset + collate
# ------------------------------
class ParallelDataset(Dataset):
    def __init__(self, src_texts: List[str], tgt_texts: List[str], src_stoi, tgt_stoi):
        assert len(src_texts) == len(tgt_texts)
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_stoi = src_stoi
        self.tgt_stoi = tgt_stoi

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src_ids = encode_sentence(self.src_texts[idx], self.src_stoi, add_sos_eos=True)
        tgt_ids = encode_sentence(self.tgt_texts[idx], self.tgt_stoi, add_sos_eos=True)
        return torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)

def collate_batch(batch):
    srcs, tgts = zip(*batch)
    src_lens = [len(s) for s in srcs]
    tgt_lens = [len(t) for t in tgts]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    padded_src = torch.full((len(srcs), max_src), PAD_IDX, dtype=torch.long)
    padded_tgt = torch.full((len(tgts), max_tgt), PAD_IDX, dtype=torch.long)
    for i, s in enumerate(srcs):
        padded_src[i, : src_lens[i]] = s
    for i, t in enumerate(tgts):
        padded_tgt[i, : tgt_lens[i]] = t

    return padded_src, padded_tgt

# ------------------------------
# Mask helpers
# ------------------------------
def make_padding_mask(seq, pad_idx=PAD_IDX):
    return (seq != pad_idx).unsqueeze(1).unsqueeze(1)

def make_tgt_mask(tgt_seq):
    batch, tgt_len = tgt_seq.size()
    subsequent = create_subsequent_mask(tgt_len, device=tgt_seq.device)
    padding = (tgt_seq != PAD_IDX).unsqueeze(1).unsqueeze(-1)
    padding_broadcast = padding.expand(-1, -1, -1, tgt_len)
    return subsequent.to(padding_broadcast.device) & padding_broadcast

def make_memory_mask(tgt_seq, src_seq):
    batch, tgt_len = tgt_seq.size()
    src_len = src_seq.size(1)
    src_padding = (src_seq != PAD_IDX).unsqueeze(1).unsqueeze(1)
    return src_padding.expand(-1, -1, tgt_len, -1)

# ------------------------------
# Data readers
# ------------------------------
def read_parallel_files(src_path, tgt_path):
    with open(src_path, encoding="utf-8") as f_src, open(tgt_path, encoding="utf-8") as f_tgt:
        src_lines = [line.strip() for line in f_src if line.strip()]
        tgt_lines = [line.strip() for line in f_tgt if line.strip()]
    assert len(src_lines) == len(tgt_lines)
    return src_lines, tgt_lines

def read_parallel_file(file_path, delimiter="\t"):
    src_lines, tgt_lines = [], []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(delimiter, 1)
            if len(parts) == 2:
                src_lines.append(parts[0].strip())
                tgt_lines.append(parts[1].strip())
    return src_lines, tgt_lines

# ------------------------------
# Decoding strategies
# ------------------------------
def greedy_decode(model, src, src_mask, max_len, sos_idx=SOS_IDX, eos_idx=EOS_IDX):
    device = src.device
    memory, _ = model.encoder(src, src_mask)
    ys = torch.ones(src.size(0), 1, dtype=torch.long, device=device).fill_(sos_idx)
    for _ in range(max_len - 1):
        logits = model.decoder(ys, memory, None, None)[0]
        logits = model.output_proj(logits[:, -1])
        next_word = logits.argmax(dim=-1).unsqueeze(1)
        ys = torch.cat([ys, next_word], dim=1)
        if (next_word == eos_idx).all():
            break
    return ys

def beam_search_decode(model, src, src_mask, max_len, beam_size=5, sos_idx=SOS_IDX, eos_idx=EOS_IDX):
    device = src.device
    memory, _ = model.encoder(src, src_mask)
    beams = [(torch.tensor([[sos_idx]], device=device), 0.0)]
    for _ in range(max_len - 1):
        new_beams = []
        for seq, score in beams:
            if seq[0, -1].item() == eos_idx:
                new_beams.append((seq, score))
                continue
            logits = model.decoder(seq, memory, None, None)[0]
            logits = model.output_proj(logits[:, -1])
            probs = torch.log_softmax(logits, dim=-1)
            topk_scores, topk_ids = probs.topk(beam_size, dim=-1)
            for i in range(beam_size):
                new_seq = torch.cat([seq, topk_ids[:, i].unsqueeze(1)], dim=1)
                new_beams.append((new_seq, score + topk_scores[0, i].item()))
        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]
    return beams[0][0]

def topk_sampling_decode(model, src, src_mask, max_len, k=10, sos_idx=SOS_IDX, eos_idx=EOS_IDX):
    device = src.device
    memory, _ = model.encoder(src, src_mask)
    ys = torch.ones(src.size(0), 1, dtype=torch.long, device=device).fill_(sos_idx)
    for _ in range(max_len - 1):
        logits = model.decoder(ys, memory, None, None)[0]
        logits = model.output_proj(logits[:, -1])
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_idx = probs.topk(k, dim=-1)
        next_word = topk_idx.gather(1, torch.multinomial(topk_probs, 1))
        ys = torch.cat([ys, next_word], dim=1)
        if (next_word == eos_idx).all():
            break
    return ys

# ------------------------------
# Helpers
# ------------------------------
def decode_sentence(tokens, itos):
    words = []
    for tok in tokens:
        if tok == EOS_IDX:
            break
        if tok not in (SOS_IDX, PAD_IDX):
            words.append(itos[tok])
    return " ".join(words)

def save_bleu_scores(config_name, decoding_strategy, bleu_scores, num_samples, results_dir="bleu_results"):
    import datetime
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{config_name}_{decoding_strategy}_samples{num_samples}_{timestamp}.txt"
    filepath = os.path.join(results_dir, filename)
    with open(filepath, 'w') as f:
        f.write("BLEU Score Results\n==================\n")
        f.write(f"Configuration: {config_name}\n")
        f.write(f"Decoding Strategy: {decoding_strategy}\n")
        f.write(f"Number of Samples: {num_samples}\n")
        f.write(f"BLEU-1: {bleu_scores[0]:.4f}\n")
        f.write(f"BLEU-2: {bleu_scores[1]:.4f}\n")
        f.write(f"BLEU-3: {bleu_scores[2]:.4f}\n")
        f.write(f"BLEU-4: {bleu_scores[3]:.4f}\n")
    print(f"Results saved to: {filepath}")
    return filepath

def get_config_name(ckpt_dir, config):
    model_type = "RoPE" if config["use_rope"] else "RPB" if config["use_rpb"] else "Standard"
    return f"{model_type}_d{config['d_model']}_h{config['num_heads']}_l{config['num_layers']}"
