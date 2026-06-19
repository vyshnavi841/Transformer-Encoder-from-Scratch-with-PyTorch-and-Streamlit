import os
import json
import torch
from model.model import MultiHeadAttention, PositionalEncoding

def run_checks():
    os.makedirs("verification", exist_ok=True)
    
    # 1. Attention Verification
    # Fixed Test Case Setup: Batch=1, Length=10, Dim=128, Heads=4
    mha = MultiHeadAttention(d_model=128, num_heads=4)
    dummy_input = torch.randn(1, 10, 128)
    out, weights = mha(dummy_input, dummy_input, dummy_input)
    
    attention_data = {
        "input_shape": list(dummy_input.shape),
        "output_shape": list(out.shape),
        "attention_weights_shape": list(weights.shape)
    }
    
    with open("verification/attention_output.json", "w") as f:
        json.dump(attention_data, f, indent=2)
        
    # 2. Encodings Verification
    # Fixed Test Case Setup: Length=20, Dim=128
    dummy_seq = torch.randn(1, 20, 128)
    sin_enc = PositionalEncoding(d_model=128, encoding_type="sinusoidal")
    lrn_enc = PositionalEncoding(d_model=128, encoding_type="learned")
    
    encoding_data = {
        "sinusoidal_encoding_shape": list(sin_enc(dummy_seq).shape),
        "learned_encoding_shape": list(lrn_enc(dummy_seq).shape)
    }
    
    with open("verification/encodings_output.json", "w") as f:
        json.dump(encoding_data, f, indent=2)

    print("Verification metrics safely exported to verification/ directory.")

if __name__ == "__main__":
    run_checks()