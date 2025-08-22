import numpy as np

print("--- Day 3: Simplified Self-Attention ---")

# --- 1. Simplified Input: Word Embeddings ---
# Let's imagine we have 2 words, each represented by a 4-dimensional embedding.
# In a real model, this would come from an embedding layer.
input_embeddings = np.array([
    [1.1, 0.2, 3.5, 0.8],  # Embedding for Word 1 (e.g., "The")
    [2.3, 1.5, 0.1, 4.2]   # Embedding for Word 2 (e.g., "cat")
])
print("\n1. Input Embeddings (Shape: words x embedding_dim):\n", input_embeddings)
print("   Number of words:", input_embeddings.shape[0])
print("   Embedding Dimension (d_model):", input_embeddings.shape[1])

# Determine d_model (dimension of the embedding/hidden state)
d_model = input_embeddings.shape[1]
# For self-attention, typically d_k (dimension of Q/K) is often d_model or d_model / num_heads
# For this simplified example, let's assume d_k = d_model
d_k = d_model

# --- 2. Learnable Weight Matrices for Q, K, V ---
# In a real Transformer, these are learned during training.
# We'll initialize them randomly here.
# Shape: (input_dim, output_dim). Here, input_dim is d_model, output_dim is d_k
np.random.seed(42) # for reproducibility
W_q = np.random.rand(d_model, d_k) * 0.1
W_k = np.random.rand(d_model, d_k) * 0.1
W_v = np.random.rand(d_model, d_k) * 0.1 # V can have a different dimension (d_v), but often d_v=d_k

print("\n2. Learnable Weight Matrices (Randomly Initialized):")
print("   W_q (Query Weights) shape:", W_q.shape)
print("   W_k (Key Weights) shape:", W_k.shape)
print("   W_v (Value Weights) shape:", W_v.shape)

# --- 3. Compute Q, K, V matrices ---
# Q = Input_Embeddings * W_q (Matrix multiplication)
Q = np.dot(input_embeddings, W_q)
K = np.dot(input_embeddings, W_k)
V = np.dot(input_embeddings, W_v)

print("\n3. Q (Queries) shape:", Q.shape, "\n", Q)
print("   K (Keys) shape:", K.shape, "\n", K)
print("   V (Values) shape:", V.shape, "\n", V)

# --- 4. Calculate Raw Attention Scores (Q dot K_transpose) ---
# Q is (num_words, d_k), K.T is (d_k, num_words)
# Result is (num_words, num_words)
raw_attention_scores = np.dot(Q, K.T)
print("\n4. Raw Attention Scores (Q @ K.T) shape:", raw_attention_scores.shape, "\n", raw_attention_scores)

# --- 5. Apply Scaling Factor ---
scaling_factor = np.sqrt(d_k)
scaled_attention_scores = raw_attention_scores / scaling_factor
print("\n5. Scaled Attention Scores (divided by sqrt(d_k)):\n", scaled_attention_scores)

# --- 6. Apply Softmax to get Attention Weights ---
# Define a simple softmax function
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True)) # for numerical stability
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

attention_weights = softmax(scaled_attention_scores)
print("\n6. Attention Weights (after Softmax) - Each row sums to 1:\n", attention_weights)
print("   (Example: Sum of first row:", np.sum(attention_weights[0])) # Should be close to 1

# --- 7. Compute the Final Output (Attention Output) ---
# This is the weighted sum of Value vectors
# attention_weights is (num_words, num_words)
# V is (num_words, d_k)
# Result is (num_words, d_k) - same shape as input_embeddings
output_attention = np.dot(attention_weights, V)
print("\n7. Output after Scaled Dot-Product Attention (Shape: words x d_k):\n", output_attention)

print("\n--- End of Day 3 ---")
