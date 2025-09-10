# encoder.py
import torch
import torch.nn as nn
import math
from utils import MultiHeadAttention, PositionwiseFeedForward, PositionalEncoding

# --------------------------------------------------
# Encoder Layer
# --------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, use_rope=False, use_rpb=False, max_len=5000):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, use_rope, use_rpb, max_len, causal=False)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_output))
        return x, attn_weights


# --------------------------------------------------
# Encoder
# --------------------------------------------------
class Encoder(nn.Module):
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
            EncoderLayer(d_model, num_heads, d_ff, dropout, use_rope, use_rpb, max_len)
            for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        nn.init.normal_(self.embedding.weight, mean=0, std=d_model**-0.5)

    def forward(self, src, mask=None):
        x = self.embedding(src) * math.sqrt(self.d_model)
        
        # Add positional encoding for non-RoPE cases
        if self.pos_encoding is not None:
            x = self.pos_encoding(x)
            
        x = self.dropout(x)
        
        attn_weights_all = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            attn_weights_all.append(attn_weights)
        return x, attn_weights_all


if __name__ == "__main__":
    import math
    batch_size, seq_len = 2, 10
    vocab_size, d_model, num_heads, d_ff, num_layers = 1000, 512, 8, 2048, 6
    encoder_rope = Encoder(vocab_size, d_model, num_heads, d_ff, num_layers, use_rope=True)
    src = torch.randint(0, vocab_size, (batch_size, seq_len))
    output, _ = encoder_rope(src)
    print("RoPE Encoder output:", output.shape)
    encoder_rpb = Encoder(vocab_size, d_model, num_heads, d_ff, num_layers, use_rpb=True)
    output, _ = encoder_rpb(src)
    print("RPB Encoder output:", output.shape)