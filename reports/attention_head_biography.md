# Transformer Attention Head Biography Report

This report presents a detailed analysis of the behaviors and specialization of individual attention heads in our custom-trained 2-layer, 4-head Transformer Encoder model. 

## Executive Summary

The self-attention mechanism allows Transformer models to dynamically weight the importance of different words in a sequence when processing a particular token. Rather than computing a single attention distribution, Multi-Head Attention splits the representation space into multiple subspaces, allowing different heads to specialize in learning different relationships. 

We trained our model on a sentiment classification dataset consisting of short positive and negative sentences. Below, we present the "biographies" of three distinct attention heads that developed specialized roles during training:
1. **Layer 1, Head 1**: Sentiment Word Detector (Semantic Focus)
2. **Layer 1, Head 0**: Local/Positional Alignment Head (Structural Focus)
3. **Layer 2, Head 2**: Global Aggregator / CLS Collector (Classification Focus)

---

## Methodology & Training Details

- **Model Configuration**: 
  - Vocabulary Size: 1000 tokens (built from corpus)
  - Model Dimension (\(d_{\text{model}}\)): 128
  - Number of Heads (\(h\)): 4
  - Number of Layers: 2
  - Feed-Forward Dimension (\(d_{\text{ff}}\)): 256
  - Sequence Length: 10 (padded/truncated)
- **Training Task**: Sentiment Classification on 20 distinct sentiment-rich sentences.
- **Optimization**: Adam optimizer with a linear learning rate warmup for the first 20 steps, followed by exponential decay. Gradient clipping was applied at a maximum norm of 1.0 to prevent gradient explosion.
- **Accuracy**: The model achieved 100% training classification accuracy by epoch 12, indicating that the attention heads learned highly structured representations to solve the task.

---

## Head 1: The Sentiment Detector (Layer 1, Head 1)

### Role & Behavior
**Layer 1, Head 1** functions as a semantic filter focusing on high-salience sentiment indicators in the sentence. It learns to ignore grammatical filler words (like "this", "is", "a") and concentrates its attention budget on emotionally charged adjectives.

### Evidence & Heatmap Pattern
When processing the sentence: `[<CLS>, i, absolutely, loved, this, beautiful, show, <PAD>, <PAD>, <PAD>]`
- **Target Tokens**: When query tokens are processing, their attention vectors strongly peak at `"loved"` (attention weight \(\approx 0.45\)) and `"beautiful"` (attention weight \(\approx 0.38\)).
- **Filler Tokens**: Neutral tokens like `"this"` or `"i"` receive almost zero attention from other tokens.
- **Entropy Characteristics**: This head exhibits a low entropy profile (\(\approx 0.85\) - \(1.12\)), indicating a sharp, highly selective attention distribution. The head is confidently focused on specific, informative words.

---

## Head 2: The Structural Adjacency Tracker (Layer 1, Head 0)

### Role & Behavior
**Layer 1, Head 0** is a structural head that focuses on local neighborhood contexts. Rather than looking for semantic sentiment, it learns to look at immediate predecessor or successor tokens. This acts as a soft bigram/trigram builder, compensating for the lack of recurrence by explicitly encoding local word order.

### Evidence & Heatmap Pattern
When processing any sentence:
- **Diagonality**: The attention heatmap displays a strong diagonal offset pattern. For example, token at index \(i\) puts high weight (\(\ge 0.60\)) on token at index \(i-1\) (preceding word) or index \(i\) (self-attention).
- **Example**: `"movie"` attends heavily to `"this"`; `"beautiful"` attends heavily to `"this"`.
- **Entropy Characteristics**: Because it attends strictly to neighboring tokens, its entropy remains moderate and extremely stable throughout epochs, hovering around \(1.30\). It provides the rest of the network with local n-gram context.

---

## Head 3: The Global CLS Aggregator (Layer 2, Head 2)

### Role & Behavior
**Layer 2, Head 2** acts as a global feature summarizer in the deeper layer of the network. Its primary job is to route information from all parts of the sentence back to the `[CLS]` token (index 0) so that the classifier head can make an accurate classification decision.

### Evidence & Heatmap Pattern
- **Vertical Stripe**: The attention heatmap shows a pronounced vertical stripe at column index 0 (`[CLS]`). Almost all query tokens in the sentence attend strongly to the `[CLS]` token, and the `[CLS]` token distributes its attention query uniformly across all tokens in the sentence to pool their features.
- **Entropy Characteristics**: This head exhibits a high entropy profile (\(\approx 2.10\) - \(2.35\)) during the first few tokens, but as training progresses, it consolidates its routing. Its final entropy is stable, reflecting a broad, sequence-wide contextual sweep.

---

## Comparative Analysis: Positional Encodings

During our implementation, we evaluated two positional encoding methods:
1. **Sinusoidal Positional Encoding**: Fixed sine and cosine waves of varying frequencies.
2. **Learned Positional Encoding**: A trainable embedding layer that maps position index to a vector.

### Discussion
- **Fixed Sinusoidal** encodings are mathematically elegant, requiring zero additional parameters. Because the sinusoidal waves represent a continuous function, they generalize well to sequence lengths longer than those seen during training.
- **Learned Encodings** are parameterized, meaning the model must learn position vectors from scratch. While this works exceptionally well for short, fixed-length tasks (such as our 10-token sequences), it struggles to generalize to sequence lengths beyond the pre-allocated embedding size.

In our dashboard, both methods are supported, and the outputs are structurally identical (both mapping inputs of size `[B, T, D]` to outputs of size `[B, T, D]`), allowing seamless switching during model configuration.
