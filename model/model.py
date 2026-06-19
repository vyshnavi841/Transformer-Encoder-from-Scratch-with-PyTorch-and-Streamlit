import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, mask=None):
    """
    Computes the fundamental attention weights and context vectors.
    Formula: softmax( (Q * K^T) / sqrt(d_k) ) * V
    """
    d_k = q.size(-1)
    
    # Calculate raw similarity scores: (B, H, T, d_k) x (B, H, d_k, T) -> (B, H, T, T)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    
    # Apply optional masking for padding or causality
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
        
    # Convert scores to a valid probability distribution
    attention_weights = F.softmax(scores, dim=-1)
    
    # Compute weighted combination of value vectors
    output = torch.matmul(attention_weights, v)
    
    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Splits features into multiple representation subspaces to process attention in parallel.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        
        # Projection matrices
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        # Project inputs and reshape to isolate heads: (B, T, d_model) -> (B, H, T, d_head)
        q = self.q_linear(q).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.num_heads, self.d_head).transpose(1, 2)
        
        # Run core attention engine
        output, attention_weights = scaled_dot_product_attention(q, k, v, mask=mask)
        
        # Merge heads back together: (B, H, T, d_head) -> (B, T, d_model)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Apply final mixing projection
        return self.out_linear(output), attention_weights


class PositionalEncoding(nn.Module):
    """
    Injects absolute position data into text embeddings using Sinusoidal waves or Learned parameters.
    """
    def __init__(self, d_model, max_len=5000, encoding_type="sinusoidal"):
        super().__init__()
        self.d_model = d_model
        self.encoding_type = encoding_type.lower()
        
        if self.encoding_type == "sinusoidal":
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe.unsqueeze(0))
            
        elif self.encoding_type == "learned":
            self.position_embeddings = nn.Embedding(max_len, d_model)
            
        else:
            raise ValueError("Choose either 'sinusoidal' or 'learned'.")

    def forward(self, x):
        seq_len = x.size(1)
        if self.encoding_type == "sinusoidal":
            return x + self.pe[:, :seq_len, :]
        elif self.encoding_type == "learned":
            positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device).unsqueeze(0).expand(x.size(0), -1)
            return x + self.position_embeddings(positions)


class EncoderLayer(nn.Module):
    """
    A single structural Transformer layer containing Multihead Attention and Feed-Forward Blocks.
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-LayerNorm routing with residual connections
        attn_out, weights = self.mha(self.norm1(x), self.norm1(x), self.norm1(x), mask=mask)
        x = x + self.dropout1(attn_out)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return x, weights


class TransformerEncoder(nn.Module):
    """
    Complete stacked Transformer Encoder network.
    """
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, max_len=100, encoding_type="sinusoidal"):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, encoding_type)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        x = self.dropout(self.pos_encoding(self.token_embedding(x)))
        
        all_layer_weights = []
        for layer in self.layers:
            x, weights = layer(x, mask=mask)
            all_layer_weights.append(weights)
            
        return x, all_layer_weights