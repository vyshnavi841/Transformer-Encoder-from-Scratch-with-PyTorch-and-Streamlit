import os
import csv
import json
import torch
import torch.nn as nn
import torch.optim as optim
from model.model import TransformerEncoder

# Hyperparameters
VOCAB_SIZE = 1000
D_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 256
BATCH_SIZE = 4
SEQ_LEN = 10
EPOCHS = 20

# Short text dataset for sentiment classification
CORPUS = [
    # Positive (label 1)
    ("i love this movie it is great", 1),
    ("the film was amazing and beautiful", 1),
    ("highly recommended positive vibes", 1),
    ("a masterpiece of modern cinema", 1),
    ("truly fantastic and superb acting", 1),
    ("i absolutely loved this beautiful show", 1),
    ("highly engaging and very entertaining", 1),
    ("wonderful storytelling and plot", 1),
    ("brilliant performances from everyone", 1),
    ("this is an excellent production", 1),
    # Negative (label 0)
    ("i hate this movie it is bad", 0),
    ("the film was terrible and boring", 0),
    ("waste of time not recommended", 0),
    ("a disaster of modern cinema", 0),
    ("truly awful and horrible acting", 0),
    ("i absolutely hated this boring show", 0),
    ("highly disappointing and very dull", 0),
    ("worst storytelling and plot", 0),
    ("bad performances from everyone", 0),
    ("this is a terrible production", 0),
]

class Vocabulary:
    def __init__(self):
        self.w2i = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2}
        self.i2w = {0: "<PAD>", 1: "<UNK>", 2: "<CLS>"}
        
    def add_word(self, word):
        if word not in self.w2i:
            idx = len(self.w2i)
            if idx < VOCAB_SIZE:
                self.w2i[word] = idx
                self.i2w[idx] = word
            
    def build(self, corpus):
        for text, _ in corpus:
            for word in text.lower().split():
                self.add_word(word)
                
    def tokenize(self, text, max_len=10):
        tokens = text.lower().split()
        token_ids = [self.w2i["<CLS>"]] + [self.w2i.get(w, self.w2i["<UNK>"]) for w in tokens]
        token_ids = token_ids[:max_len]
        while len(token_ids) < max_len:
            token_ids.append(self.w2i["<PAD>"])
        return token_ids

def compute_entropy(weights):
    """Calculates Shannon Entropy: -sum(p * log(p))"""
    clipped_weights = torch.clamp(weights, min=1e-9)
    entropy = -torch.sum(clipped_weights * torch.log(clipped_weights), dim=-1)
    return entropy.mean().item()

def train():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("snapshots", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # 1. Build and save vocabulary
    vocab = Vocabulary()
    vocab.build(CORPUS)
    with open("models/vocab.json", "w") as f:
        json.dump(vocab.w2i, f, indent=2)
    
    # 2. Tokenize corpus
    tokenized_corpus = []
    for text, label in CORPUS:
        token_ids = vocab.tokenize(text, max_len=SEQ_LEN)
        tokenized_corpus.append((torch.tensor(token_ids), torch.tensor(label)))
        
    # Init tracking log
    csv_file = open("logs/training_metrics.csv", "w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(["epoch", "layer", "head", "attention_entropy"])
    
    # Initialize Model components
    model = TransformerEncoder(VOCAB_SIZE, D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, max_len=SEQ_LEN)
    classifier_head = nn.Linear(D_MODEL, 2)
    
    # Optimizer and Custom learning rate scheduler with warmup
    optimizer = optim.Adam(list(model.parameters()) + list(classifier_head.parameters()), lr=1e-3)
    
    # Warmup scheduler: linear warmup for the first 20 steps, then decay
    warmup_steps = 20
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return max(0.1, 0.95 ** ((step - warmup_steps) // 5))
        
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    criterion = nn.CrossEntropyLoss()
    
    # Create batches
    batches = []
    for i in range(0, len(tokenized_corpus), BATCH_SIZE):
        batch = tokenized_corpus[i:i+BATCH_SIZE]
        inputs = torch.stack([x[0] for x in batch])
        labels = torch.stack([x[1] for x in batch])
        batches.append((inputs, labels))
        
    step = 0
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0
        epoch_correct = 0
        epoch_total = 0
        
        for inputs, labels in batches:
            optimizer.zero_grad()
            
            # Forward Pass
            features, layer_weights = model(inputs)
            # Pool by taking the CLS token representation (first token)
            pooled = features[:, 0, :]
            outputs = classifier_head(pooled)
            loss = criterion(outputs, labels)
            
            # Backward step
            loss.backward()
            
            # Regularization constraint: Gradient Clipping
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(classifier_head.parameters()), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            step += 1
            epoch_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(outputs, dim=-1)
            epoch_correct += (preds == labels).sum().item()
            epoch_total += inputs.size(0)
            
        # Log telemetry tracking evaluations
        for layer_idx, weights in enumerate(layer_weights):
            for head_idx in range(NUM_HEADS):
                head_w = weights[:, head_idx, :, :]
                entropy_val = compute_entropy(head_w)
                writer.writerow([epoch, layer_idx + 1, head_idx, entropy_val])
                
        # Save snapshot maps at checkpoints
        if epoch == 1:
            torch.save(layer_weights, "snapshots/epoch_1_weights.pt")
        elif epoch == EPOCHS:
            torch.save(layer_weights, "snapshots/final_epoch_weights.pt")
            
        print(f"Epoch {epoch}/{EPOCHS} - Loss: {epoch_loss/epoch_total:.4f} - Acc: {epoch_correct/epoch_total:.4f}")
            
    # Serialize final model weight parameters
    torch.save(model.state_dict(), "models/final_model.pth")
    # Also save the classifier head so we can use it in Streamlit if desired
    torch.save(classifier_head.state_dict(), "models/classifier_head.pth")
    csv_file.close()
    print("Training phase finished. Evaluation parameters logged completely.")

if __name__ == "__main__":
    train()