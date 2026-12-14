"""
NLP Assignment 3 — Part 1: Transformer-Based Neural Machine Translation
French → English

Architecture:
  • Encoder-Decoder Transformer
  • Learned positional embeddings
  • No dropout in embedding or attention weights
  • Weight tying: decoder input embeddings ↔ output projection
  • Vectorized multi-head attention (no nn.MultiheadAttention)
  • Beam search decoding
  • BLEU evaluation via sacrebleu
  • Attention weight visualization
  • Checkpoint save / load
"""

import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerFast
from datasets import load_from_disk
import sacrebleu
import matplotlib
#matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

#  Hyper-parameters
CONFIG = {
    "hidden_size":         32,
    "intermediate_size":   32 * 4,   # 128
    "num_attention_heads": 4,
    "num_encoder_layers":  3,
    "num_decoder_layers":  3,
    "max_seq_length":      32,
    "hidden_dropout_prob": 0.1,
    "batch_size":          32,
    "learning_rate":       1e-3,
    "max_epochs":          10,
}

# Column names inside the HuggingFace dataset rows
SRC_COL = "text_fr"   # French  → encoder input
TGT_COL = "text_en"   # English → decoder target



# DATA LOADING
def load_tokenizers(data_root: str):
    """
    Load BPE tokenizers bundled with the dataset.

    Layout expected:
        <data_root>/tokenizer_fr/tokenizer.json
        <data_root>/tokenizer_en/tokenizer.json
    """
    fr_tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(data_root, "tokenizer_fr", "tokenizer.json"))
    en_tok = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(data_root, "tokenizer_en", "tokenizer.json"))

    for tok, label in [(fr_tok, "fr"), (en_tok, "en")]:
        missing = {}
        if tok.pad_token is None: missing["pad_token"] = "[PAD]"
        if tok.bos_token is None: missing["bos_token"] = "[BOS]"
        if tok.eos_token is None: missing["eos_token"] = "[EOS]"
        if tok.unk_token is None: missing["unk_token"] = "[UNK]"
        if missing:
            tok.add_special_tokens(missing)
            print(f"  [{label}] added special tokens: {missing}")

    return fr_tok, en_tok


def load_hf_dataset(data_root: str) -> dict:
    """
    Load the HuggingFace DatasetDict from arrow files.

    Layout expected:
        <data_root>/parallel_en_fr_corpus/
            train/      dataset.arrow …
            validation/ dataset.arrow …
            test/       dataset.arrow …
    """
    corpus_path  = os.path.join(data_root, "parallel_en_fr_corpus")
    dataset_dict = load_from_disk(corpus_path)
    # HF uses 'validation'; we normalise to 'val' internally
    return {
        "train": dataset_dict["train"],
        "val":   dataset_dict["validation"],
        "test":  dataset_dict["test"],
    }



# PYTORCH DATASET WRAPPER
class TranslationDataset(Dataset):
    """
    Wraps one split of the HuggingFace dataset.
    Returns (src_ids, tgt_ids) — both zero-padded to max_length.
    Target sequences are wrapped BOS … EOS so teacher-forcing works
    with a single left-shift.
    """
    def __init__(self, hf_split, src_tokenizer, tgt_tokenizer,
                 max_length: int,
                 src_col: str = SRC_COL, tgt_col: str = TGT_COL):
        self.data       = hf_split
        self.src_tok    = src_tokenizer
        self.tgt_tok    = tgt_tokenizer
        self.max_length = max_length
        self.src_col    = src_col
        self.tgt_col    = tgt_col
        self._bos       = tgt_tokenizer.bos_token or ""
        self._eos       = tgt_tokenizer.eos_token or ""

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row      = self.data[idx]
        src_text = row["text_fr"]
        tgt_text = row["text_en"]

        src_enc = self.src_tok(
            src_text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt")

        tgt_wrapped = f"{self._bos} {tgt_text} {self._eos}".strip()
        tgt_enc = self.tgt_tok(
            tgt_wrapped, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt")

        return (src_enc["input_ids"].squeeze(0),
                tgt_enc["input_ids"].squeeze(0))


def make_pad_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Bool tensor: True where token == pad_id."""
    return ids == pad_id


def build_dataloaders(splits: dict, src_tok, tgt_tok, config: dict):
    """Return (train_loader, val_loader, test_loader)."""
    max_len = config["max_seq_length"]
    bs      = config["batch_size"]

    def _loader(name, shuffle):
        ds = TranslationDataset(splits[name], src_tok, tgt_tok, max_len)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                          num_workers=0, pin_memory=True)

    return _loader("train", True), _loader("val", False), _loader("test", False)


# MODEL COMPONENTS

class TransformerEmbedding(nn.Module):
    """
    h_i^(0) = E[t_i] + P[i]
    Learned token + learned positional embeddings. No dropout (per spec).
    """
    def __init__(self, vocab_size: int, hidden_size: int, max_seq_length: int):
        super().__init__()
        self.token_emb    = nn.Embedding(vocab_size,     hidden_size)
        self.position_emb = nn.Embedding(max_seq_length, hidden_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, n = input_ids.shape
        pos  = torch.arange(n, device=input_ids.device).unsqueeze(0).expand(B, -1)
        return self.token_emb(input_ids) + self.position_emb(pos)


class MultiHeadAttention(nn.Module):
    """
    Fully vectorised MHA — no nn.MultiheadAttention, no
    F.scaled_dot_product_attention, no dropout on attention weights.

    q_i = W^q h_i,  k_i = W^k h_i,  v_i = W^v h_i
    Split into H heads of d_H = d/H each.
    Scaled dot-product per head, concatenate and project with W^o.
    """
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.H   = num_heads
        self.d   = hidden_size
        self.d_H = hidden_size // num_heads
        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False) 
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_o = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query, key, value, mask=None, return_weights=False):
        B, n_q, _ = query.shape
        n_k       = key.shape[1]

        def _proj_split(W, x, n):
            return W(x).view(B, n, self.H, self.d_H).transpose(1, 2)

        Q = _proj_split(self.W_q, query, n_q)  # (B,H,n_q,d_H)
        K = _proj_split(self.W_k, key,   n_k)  # (B,H,n_k,d_H)
        V = _proj_split(self.W_v, value, n_k)  # (B,H,n_k,d_H)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_H)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))

        attn_w = F.softmax(scores, dim=-1)     # no dropout — per spec

        ctx = torch.matmul(attn_w, V)                                  # (B,H,n_q,d_H)
        ctx = ctx.transpose(1, 2).contiguous().view(B, n_q, self.d)   # (B,n_q,d)
        out = self.W_o(ctx)

        return (out, attn_w) if return_weights else out


class FeedForward(nn.Module):
    """h_i^(l) = Dropout( W^(2) ReLU( W^(1) h_i^(l-1) ) )"""
    def __init__(self, hidden_size: int, intermediate_size: int, dropout_prob: float):
        super().__init__()
        self.W1      = nn.Linear(hidden_size, intermediate_size)
        self.W2      = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        return self.dropout(self.W2(F.relu(self.W1(x))))


class EncoderLayer(nn.Module):
    """Self-Attn → Add&Norm → FFN → Add&Norm"""
    def __init__(self, hidden_size, num_heads, intermediate_size, dropout_prob):
        super().__init__()
        self.self_attn = MultiHeadAttention(hidden_size, num_heads)
        self.ff        = FeedForward(hidden_size, intermediate_size, dropout_prob)
        self.norm1     = nn.LayerNorm(hidden_size)
        self.norm2     = nn.LayerNorm(hidden_size)

    def forward(self, x, src_pad_mask=None, return_weights=False):
        mask = src_pad_mask.unsqueeze(1).unsqueeze(2) if src_pad_mask is not None else None
        if return_weights:
            a, w = self.self_attn(x, x, x, mask=mask, return_weights=True)
        else:
            a, w = self.self_attn(x, x, x, mask=mask), None
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return (x, w) if return_weights else x


class DecoderLayer(nn.Module):
    """Masked Self-Attn → Add&Norm → Cross-Attn → Add&Norm → FFN → Add&Norm"""
    def __init__(self, hidden_size, num_heads, intermediate_size, dropout_prob):
        super().__init__()
        self.self_attn  = MultiHeadAttention(hidden_size, num_heads)
        self.cross_attn = MultiHeadAttention(hidden_size, num_heads)
        self.ff         = FeedForward(hidden_size, intermediate_size, dropout_prob)
        self.norm1      = nn.LayerNorm(hidden_size)
        self.norm2      = nn.LayerNorm(hidden_size)
        self.norm3      = nn.LayerNorm(hidden_size)

    @staticmethod
    def _causal_mask(n, device):
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, x, enc_out, tgt_pad_mask=None, src_pad_mask=None, return_weights=False):
        n_t    = x.shape[1]
        causal = self._causal_mask(n_t, x.device).unsqueeze(0).unsqueeze(0)
        smask  = (causal | tgt_pad_mask.unsqueeze(1).unsqueeze(2)
                  if tgt_pad_mask is not None else causal)
        x = self.norm1(x + self.self_attn(x, x, x, mask=smask))

        cmask = src_pad_mask.unsqueeze(1).unsqueeze(2) if src_pad_mask is not None else None
        if return_weights:
            ca, cw = self.cross_attn(x, enc_out, enc_out, mask=cmask, return_weights=True)
        else:
            ca, cw = self.cross_attn(x, enc_out, enc_out, mask=cmask), None
        x = self.norm2(x + ca)
        x = self.norm3(x + self.ff(x))
        return (x, cw) if return_weights else x


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_heads, intermediate_size,
                 num_layers, max_seq_length, dropout_prob):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, hidden_size, max_seq_length)
        self.layers    = nn.ModuleList([
            EncoderLayer(hidden_size, num_heads, intermediate_size, dropout_prob)
            for _ in range(num_layers)])

    def forward(self, src_ids, src_pad_mask=None, return_weights=False):
        x, ws = self.embedding(src_ids), []
        for layer in self.layers:
            if return_weights:
                x, w = layer(x, src_pad_mask=src_pad_mask, return_weights=True)
                ws.append(w)
            else:
                x = layer(x, src_pad_mask=src_pad_mask)
        return (x, ws) if return_weights else x


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_heads, intermediate_size,
                 num_layers, max_seq_length, dropout_prob):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, hidden_size, max_seq_length)
        self.layers    = nn.ModuleList([
            DecoderLayer(hidden_size, num_heads, intermediate_size, dropout_prob)
            for _ in range(num_layers)])

    def forward(self, tgt_ids, enc_out, tgt_pad_mask=None,
                src_pad_mask=None, return_weights=False):
        x, cws = self.embedding(tgt_ids), []
        for layer in self.layers:
            if return_weights:
                x, cw = layer(x, enc_out, tgt_pad_mask=tgt_pad_mask,
                               src_pad_mask=src_pad_mask, return_weights=True)
                cws.append(cw)
            else:
                x = layer(x, enc_out, tgt_pad_mask=tgt_pad_mask,
                           src_pad_mask=src_pad_mask)
        return (x, cws) if return_weights else x


class TransformerNMT(nn.Module):
    """
    Encoder-Decoder Transformer for French → English NMT.
    Weight tying: output_proj.weight ≡ decoder.embedding.token_emb.weight
    """
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, config: dict):
        super().__init__()
        d, h, dff  = config["hidden_size"], config["num_attention_heads"], config["intermediate_size"]
        ne, nd     = config["num_encoder_layers"], config["num_decoder_layers"]
        ml, drop   = config["max_seq_length"], config["hidden_dropout_prob"]

        self.encoder = TransformerEncoder(src_vocab_size, d, h, dff, ne, ml, drop)
        self.decoder = TransformerDecoder(tgt_vocab_size, d, h, dff, nd, ml, drop)

        self.output_proj = nn.Linear(d, tgt_vocab_size, bias=False)
        # ── Weight tying ─────────────────────────────────────────────
        self.output_proj.weight = self.decoder.embedding.token_emb.weight

    def forward(self, src_ids, tgt_ids,
                src_pad_mask=None, tgt_pad_mask=None, return_weights=False):
        if return_weights:
            enc_out, enc_ws = self.encoder(src_ids, src_pad_mask=src_pad_mask, return_weights=True)
            dec_out, dec_ws = self.decoder(tgt_ids, enc_out, tgt_pad_mask=tgt_pad_mask,
                                            src_pad_mask=src_pad_mask, return_weights=True)
        else:
            enc_out = self.encoder(src_ids, src_pad_mask=src_pad_mask)
            dec_out = self.decoder(tgt_ids, enc_out, tgt_pad_mask=tgt_pad_mask,
                                    src_pad_mask=src_pad_mask)
            enc_ws = dec_ws = None

        logits = self.output_proj(dec_out)
        return (logits, enc_ws, dec_ws) if return_weights else logits



# TRAINING / EVALUATION
def train_epoch(model, loader, optimizer, criterion, device, src_pad_id, tgt_pad_id):
    model.train()
    total_loss = total_tok = 0
    for src_ids, tgt_ids in tqdm(loader, desc="  train", leave=False):
        src_ids = src_ids.to(device);  tgt_ids = tgt_ids.to(device)
        tgt_in  = tgt_ids[:, :-1];    tgt_out = tgt_ids[:, 1:]
        sp = make_pad_mask(src_ids, src_pad_id)
        tp = make_pad_mask(tgt_in,  tgt_pad_id)

        logits = model(src_ids, tgt_in, src_pad_mask=sp, tgt_pad_mask=tp)
        B, T, V = logits.shape
        loss   = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))

        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        n = (tgt_out != tgt_pad_id).sum().item()
        total_loss += loss.item() * n;  total_tok += n

    return total_loss / max(total_tok, 1)


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device, src_pad_id, tgt_pad_id):
    model.eval()
    total_loss = total_tok = 0
    for src_ids, tgt_ids in tqdm(loader, desc="  eval ", leave=False):
        src_ids = src_ids.to(device);  tgt_ids = tgt_ids.to(device)
        tgt_in  = tgt_ids[:, :-1];    tgt_out = tgt_ids[:, 1:]
        sp = make_pad_mask(src_ids, src_pad_id)
        tp = make_pad_mask(tgt_in,  tgt_pad_id)

        logits = model(src_ids, tgt_in, src_pad_mask=sp, tgt_pad_mask=tp)
        B, T, V = logits.shape
        loss   = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))

        n = (tgt_out != tgt_pad_id).sum().item()
        total_loss += loss.item() * n;  total_tok += n

    return total_loss / max(total_tok, 1)


# BEAM SEARCH

@torch.no_grad()
def beam_search(model, src_ids, src_pad_mask,
                bos_id, eos_id, pad_id, max_length, beam_size, device):
    """Length-normalised beam search for a single (1, n) source sequence."""
    model.eval()
    enc_out   = model.encoder(src_ids, src_pad_mask=src_pad_mask)
    beams     = [(0.0, [bos_id])]
    completed = []

    for _ in range(max_length):
        if not beams: break
        cands = []
        for score, tokens in beams:
            if tokens[-1] == eos_id:
                completed.append((score, tokens)); continue

            tgt    = torch.tensor([tokens], device=device)
            tp     = make_pad_mask(tgt, pad_id)
            dec_h  = model.decoder(tgt, enc_out, tgt_pad_mask=tp,
                                    src_pad_mask=src_pad_mask)
            lp     = F.log_softmax(model.output_proj(dec_h)[0, -1, :], dim=-1)
            top_s, top_ids = lp.topk(beam_size)
            for s, tok in zip(top_s.tolist(), top_ids.tolist()):
                cands.append((score + s, tokens + [tok]))

        cands.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
        beams = cands[:beam_size]

    completed.extend(beams)
    completed.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
    best = completed[0][1]
    if best and best[0] == bos_id: best = best[1:]
    if eos_id in best:             best = best[:best.index(eos_id)]
    return best



# BLEU
def compute_bleu(model, loader, tgt_tokenizer, device,
                 bos_id, eos_id, src_pad_id, tgt_pad_id,
                 max_length, beam_size=6):
    model.eval()
    hyps, refs = [], []
    for src_ids, tgt_ids in tqdm(loader, desc="  BLEU ", leave=False):
        for i in range(src_ids.shape[0]):
            src  = src_ids[i].unsqueeze(0).to(device)
            sp   = make_pad_mask(src, src_pad_id)
            pred = beam_search(model, src, sp, bos_id, eos_id, tgt_pad_id,
                                max_length, beam_size, device)
            ref_ids = [t for t in tgt_ids[i].tolist()
                       if t not in (tgt_pad_id, bos_id, eos_id)]
            hyps.append(tgt_tokenizer.decode(pred,    skip_special_tokens=True))
            refs.append(tgt_tokenizer.decode(ref_ids, skip_special_tokens=True))

    result = sacrebleu.corpus_bleu(hyps, [refs])
    return result.score, hyps, refs


#  ATTENTION VISUALISATION
def visualize_attention(attn_weights, src_tokens, tgt_tokens,
                        title="Attention", save_path=None, show=False):
    """
    attn_weights : (H, n_tgt, n_src)  tensor or ndarray
    Returns the matplotlib Figure.
    """
    if isinstance(attn_weights, torch.Tensor):
        attn_weights = attn_weights.cpu().float().numpy()

    H   = attn_weights.shape[0]
    fig, axes = plt.subplots(1, H, figsize=(4 * H, max(4, len(tgt_tokens) * 0.45 + 1)))
    if H == 1: axes = [axes]

    for h, ax in enumerate(axes):
        im = ax.imshow(attn_weights[h], aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"Head {h + 1}", fontsize=9)
        ax.set_xlabel("Source (French)", fontsize=8)
        ax.set_ylabel("Target (English)", fontsize=8)
        ax.set_xticks(range(len(src_tokens)))
        ax.set_xticklabels(src_tokens, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(tgt_tokens)))
        ax.set_yticklabels(tgt_tokens, fontsize=7)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig



# CHECKPOINT

def save_checkpoint(model, optimizer, epoch, val_loss, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "val_loss": val_loss}, path)
    print(f"  [ckpt] saved  epoch={epoch}  val_loss={val_loss:.4f}  → {path}")


def load_checkpoint(model, optimizer, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    print(f"  [ckpt] loaded epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f}")
    return ckpt["epoch"], ckpt["val_loss"]


# HIGH-LEVEL HELPERS  (used by the notebook)

def get_attention_for_sample(model, src_text, tgt_text,
                              src_tok, tgt_tok, device, config):
    """
    Forward-pass one sentence pair and return trimmed attention weights.

    Returns
    -------
    enc_ws     : list of (H, s_len, s_len) tensors — one per encoder layer
    dec_ws     : list of (H, t_len, s_len) tensors — one per decoder layer (cross-attn)
    src_tokens : list[str]
    tgt_tokens : list[str]
    """
    max_len = config["max_seq_length"]
    bos, eos = tgt_tok.bos_token or "", tgt_tok.eos_token or ""

    s_enc = src_tok(src_text, return_tensors="pt",
                    truncation=True, max_length=max_len)
    t_enc = tgt_tok(f"{bos} {tgt_text} {eos}".strip(),
                    return_tensors="pt", truncation=True, max_length=max_len)

    s_ids = s_enc["input_ids"].to(device)
    t_in  = t_enc["input_ids"][:, :-1].to(device)
    sp    = make_pad_mask(s_ids, src_tok.pad_token_id)
    tp    = make_pad_mask(t_in,  tgt_tok.pad_token_id)

    model.eval()
    with torch.no_grad():
        _, enc_ws, dec_ws = model(s_ids, t_in, src_pad_mask=sp,
                                   tgt_pad_mask=tp, return_weights=True)

    s_len = (s_ids[0] != src_tok.pad_token_id).sum().item()
    t_len = (t_in[0]  != tgt_tok.pad_token_id).sum().item()

    src_tokens = src_tok.convert_ids_to_tokens(s_ids[0].tolist())[:s_len]
    tgt_tokens = tgt_tok.convert_ids_to_tokens(t_in[0].tolist())[:t_len]

    enc_ws_trim = [w[0, :, :s_len, :s_len] for w in enc_ws]
    dec_ws_trim = [w[0, :, :t_len, :s_len] for w in dec_ws]

    return enc_ws_trim, dec_ws_trim, src_tokens, tgt_tokens


def translate_sentence(model, src_text, src_tok, tgt_tok, device, config,
                        beam_size: int = 6) -> str:
    """Translate a single French sentence string to English."""
    max_len = config["max_seq_length"]
    s_enc   = src_tok(src_text, return_tensors="pt",
                      truncation=True, max_length=max_len)
    s_ids   = s_enc["input_ids"].to(device)
    sp      = make_pad_mask(s_ids, src_tok.pad_token_id)

    pred_ids = beam_search(
        model, s_ids, sp,
        tgt_tok.bos_token_id, tgt_tok.eos_token_id, tgt_tok.pad_token_id,
        max_len, beam_size, device,
    )
    return tgt_tok.decode(pred_ids, skip_special_tokens=True)


# COMMAND-LINE ENTRY POINT

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    print("Loading tokenisers …")
    fr_tok, en_tok = load_tokenizers(args.data_root)
    src_pad_id = fr_tok.pad_token_id;  tgt_pad_id = en_tok.pad_token_id
    tgt_bos_id = en_tok.bos_token_id;  tgt_eos_id = en_tok.eos_token_id
    src_vocab  = fr_tok.vocab_size;    tgt_vocab  = en_tok.vocab_size
    print(f"  fr vocab={src_vocab}   en vocab={tgt_vocab}")

    print("Loading dataset …")
    splits = load_hf_dataset(args.data_root)
    print(f"  train={len(splits['train'])}  val={len(splits['val'])}  "
          f"test={len(splits['test'])}")

    train_loader, val_loader, test_loader = build_dataloaders(
        splits, fr_tok, en_tok, CONFIG)

    model    = TransformerNMT(src_vocab, tgt_vocab, CONFIG).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Transformer — trainable parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_id, label_smoothing=0.1)

    ckpt_dir  = os.path.join(args.checkpoint_dir, "transformer")
    best_path = os.path.join(ckpt_dir, "best.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    start_epoch = 1
    if args.resume and os.path.exists(best_path):
        start_epoch, _ = load_checkpoint(model, optimizer, best_path, device)
        start_epoch   += 1

    best_val = float("inf")
    history  = {"train_loss": [], "val_loss": []}

    for epoch in range(start_epoch, CONFIG["max_epochs"] + 1):
        print(f"\nEpoch {epoch}/{CONFIG['max_epochs']}")
        tr  = train_epoch(model, train_loader, optimizer, criterion,
                          device, src_pad_id, tgt_pad_id)
        val = evaluate_loss(model, val_loader, criterion,
                            device, src_pad_id, tgt_pad_id)
        history["train_loss"].append(tr)
        history["val_loss"].append(val)
        print(f"  train_loss={tr:.4f}  val_loss={val:.4f}  val_ppl={math.exp(val):.2f}")

        if val < best_val:
            best_val = val
            save_checkpoint(model, optimizer, epoch, val, best_path)
        save_checkpoint(model, optimizer, epoch, val,
                        os.path.join(ckpt_dir, f"epoch_{epoch:02d}.pt"))

    os.makedirs(args.output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], marker="o", label="Train Loss")
    ax.plot(history["val_loss"],   marker="s", label="Val Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Transformer — Training Curves"); ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "transformer_loss_curve.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    print("\nLoading best checkpoint …")
    load_checkpoint(model, optimizer, best_path, device)

    print("Computing BLEU on test set …")
    bleu, hyps, refs = compute_bleu(
        model, test_loader, en_tok, device,
        tgt_bos_id, tgt_eos_id, src_pad_id, tgt_pad_id,
        max_length=CONFIG["max_seq_length"], beam_size=6)
    print(f"\n  Test BLEU = {bleu:.2f}")

    with open(os.path.join(args.output_dir, "transformer_samples.txt"),
              "w", encoding="utf-8") as f:
        for h, r in zip(hyps[:20], refs[:20]):
            f.write(f"REF : {r}\nHYP : {h}\n\n")

    print("\nVisualising attention …")
    sample = splits["test"][0]
    enc_ws, dec_ws, src_toks, tgt_toks = get_attention_for_sample(
        model, sample[SRC_COL], sample[TGT_COL],
        fr_tok, en_tok, device, CONFIG)

    visualize_attention(
        dec_ws[-1], src_toks, tgt_toks,
        title="Transformer Cross-Attention — Last Decoder Layer",
        save_path=os.path.join(args.output_dir, "transformer_cross_attn_last.png"))
    visualize_attention(
        enc_ws[-1], src_toks, src_toks,
        title="Transformer Encoder Self-Attention — Last Layer",
        save_path=os.path.join(args.output_dir, "transformer_enc_self_attn_last.png"))

    print(f"\nDone ✓   outputs in: {args.output_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Part 1 — Transformer NMT (fr→en)")
    ap.add_argument("--data_root",      default="en-to-fr-data")
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--output_dir",     default="outputs")
    ap.add_argument("--resume",         action="store_true")
    main(ap.parse_args())