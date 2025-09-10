# decoder.py
import torch
import torch.nn as nn
import math
from utils import MultiHeadAttention, PositionwiseFeedForward, create_subsequent_mask, PositionalEncoding

# --------------------------------------------------
# Decoder Layer
# --------------------------------------------------
class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1,
                 use_rope=False, use_rpb=False, max_len=5000):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, use_rope, use_rpb, max_len, causal=True)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, use_rope, use_rpb, max_len, causal=False)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        self_attn_output, self_attn_weights = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = self.norm1(tgt + self.dropout1(self_attn_output))
        cross_attn_output, cross_attn_weights = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = self.norm2(tgt + self.dropout2(cross_attn_output))
        ffn_output = self.ffn(tgt)
        tgt = self.norm3(tgt + self.dropout3(ffn_output))
        return tgt, self_attn_weights, cross_attn_weights


# --------------------------------------------------
# Decoder
# --------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers,
                 dropout=0.1, max_len=5000, use_rope=False, use_rpb=False):
        super().__init__()
        self.d_model = d_model
        self.use_rope = use_rope
        self.use_rpb = use_rpb
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Add sinusoidal positional encoding for non-RoPE cases
        if not use_rope:
            self.pos_encoding = PositionalEncoding(d_model, max_len)
        else:
            self.pos_encoding = None
            
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout, use_rope, use_rpb, max_len)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        nn.init.normal_(self.embedding.weight, mean=0, std=d_model**-0.5)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        x = self.embedding(tgt) * math.sqrt(self.d_model)
        
        # Add positional encoding for non-RoPE cases
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
            
        x = self.dropout(x)
        
        all_self_attn, all_cross_attn = [], []
        for layer in self.layers:
            x, self_attn_w, cross_attn_w = layer(x, memory, tgt_mask, memory_mask)
            all_self_attn.append(self_attn_w)
            all_cross_attn.append(cross_attn_w)
        return x, all_self_attn, all_cross_attn


if __name__ == "__main__":
    batch_size, src_len, tgt_len = 2, 12, 8
    vocab_size, d_model, num_heads, d_ff, num_layers = 1000, 512, 8, 2048, 6
    memory = torch.randn(batch_size, src_len, d_model)
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))
    tgt_mask = create_subsequent_mask(tgt_len, device=tgt.device)
    decoder = Decoder(vocab_size, d_model, num_heads, d_ff, num_layers, use_rope=True)
    out, _, _ = decoder(tgt, memory, tgt_mask)
    print("Decoder output:", out.shape)