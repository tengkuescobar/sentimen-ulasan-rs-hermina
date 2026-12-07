# -*- coding: utf-8 -*-
"""Inference helper for the RS Hermina Daan Mogot sentiment model."""
import json, re, html, unicodedata
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
LEXICON_DEFAULT = {
    "gak":"tidak", "ga":"tidak", "nggak":"tidak", "ngga":"tidak",
    "enggak":"tidak", "engga":"tidak", "gk":"tidak", "tdk":"tidak",
    "bgt":"banget", "yg":"yang", "dgn":"dengan", "utk":"untuk", "rs":"rumah sakit"
}
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

def normalize_text(text, lexicon=None):
    if not isinstance(text, str):
        raise TypeError("Input text harus berupa string.")
    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " [URL] ", text, flags=re.IGNORECASE)
    lexicon = lexicon or LEXICON_DEFAULT
    for src, dst in sorted(lexicon.items(), key=lambda x: len(x[0]), reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(src) + r"(?!\w)", dst, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()

def tokenize_basic(text):
    return TOKEN_PATTERN.findall(str(text).lower())

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout, num_classes=3, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)
    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        rep = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(self.dropout(rep))

class SentimentPredictor:
    def __init__(self, model_dir, device=None):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with open(self.model_dir / "inference_config.json", encoding="utf-8") as f:
            self.config = json.load(f)
        lex_path = self.model_dir / "normalization_lexicon.json"
        self.lexicon = json.load(open(lex_path, encoding="utf-8")) if lex_path.exists() else LEXICON_DEFAULT
        self.model_type = self.config["model_type"]
        if self.model_type == "indobert":
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir, local_files_only=True)
            self.model.to(self.device).eval()
        elif self.model_type == "bilstm":
            with open(self.model_dir / "vocab.json", encoding="utf-8") as f:
                self.vocab = json.load(f)
            with open(self.model_dir / "model_config.json", encoding="utf-8") as f:
                self.model_config = json.load(f)
            c = self.model_config
            self.model = BiLSTMClassifier(c["vocab_size"], c["embedding_dim"], c["hidden_dim"],
                                          c["dropout"], num_classes=3, pad_id=c.get("pad_id", 0))
            try:
                state = torch.load(self.model_dir / "model_state_dict.pt", map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(self.model_dir / "model_state_dict.pt", map_location=self.device)
            self.model.load_state_dict(state)
            self.model.to(self.device).eval()
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def predict(self, text):
        clean = normalize_text(text, self.lexicon)
        if not clean:
            raise ValueError("Teks ulasan kosong setelah preprocessing.")
        with torch.inference_mode():
            if self.model_type == "indobert":
                enc = self.tokenizer(clean, truncation=True, padding="max_length",
                                     max_length=self.config["max_length"], return_tensors="pt")
                enc = {k:v.to(self.device) for k,v in enc.items() if k in {"input_ids", "attention_mask"}}
                logits = self.model(**enc).logits
            else:
                tokens = tokenize_basic(clean)[:self.config["max_length"]]
                ids = [self.vocab.get(t, self.config.get("unk_id", 1)) for t in tokens] or [self.config.get("unk_id", 1)]
                input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                lengths = torch.tensor([len(ids)], dtype=torch.long, device=self.device)
                logits = self.model(input_ids, lengths)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()
        label_id = int(max(range(len(probs)), key=lambda i: probs[i]))
        return {
            "label": LABELS[label_id],
            "label_id": label_id,
            "confidence": float(probs[label_id]),
            "probabilities": {LABELS[i]: float(probs[i]) for i in range(3)},
            "model_version": self.config.get("model_version", self.model_type + "-hermina-v1")
        }

def load_predictor(model_dir, device=None):
    return SentimentPredictor(model_dir, device=device)

def predict_sentiment(text, predictor):
    """Wrapper sederhana untuk dipanggil dari aplikasi/dashboard."""
    return predictor.predict(text)
