# Neural Machine Translation from Scratch: Transformer and BiLSTM with Attention

French-to-English translation with two models built in PyTorch for an NLP course assignment: an encoder–decoder Transformer written from scratch, and a BiLSTM sequence-to-sequence baseline with additive (Bahdanau) attention.

## Transformer (`transformer_nmt.py`, `Transformer.ipynb`)

- Encoder–decoder Transformer with vectorized multi-head attention, written without `nn.MultiheadAttention`
- Learned positional embeddings and weight tying between the decoder input embeddings and the output projection
- BPE tokenization, masking and batching
- Beam search decoding (beam size 4), BLEU with sacrebleu, attention-weight visualization
- Small configuration: hidden size 32, 4 attention heads, 3 encoder and 3 decoder layers

## BiLSTM baseline (`RNN.ipynb`)

- Bidirectional LSTM encoder and LSTM decoder with additive (Bahdanau) attention
- Embedding size 256, hidden size 512, beam search decoding (beam size 5)

## Results

| Model | Test BLEU |
|---|---|
| Transformer (hidden size 32) | 28.62 |
| BiLSTM + Bahdanau attention (hidden size 512) | 50.83 |

The Transformer reached a validation perplexity of 4.91 after 10 epochs. The BiLSTM scores higher here mainly because it is much larger: its hidden size is 512, while the Transformer uses a hidden size of 32.

## Files

- `transformer_nmt.py`: Transformer model, training, decoding and evaluation
- `Transformer.ipynb`: Transformer training run and test results
- `RNN.ipynb`: BiLSTM with attention baseline
- `checkpoints/transformer/best.pt`: best Transformer checkpoint
