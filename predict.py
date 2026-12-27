"""Score new URLs or HDFS log sequences with the saved detectors.

Usage:  python predict.py INPUT.csv OUTPUT.csv [--models models]

INPUT.csv needs a column 'url' (scored by the character CNN) or a column
'events' (scored by the LSTM), e.g. "E5 E22 E5 E11 E9".
OUTPUT.csv has the same rows plus: score (0 to 1) and alert (0 or 1).
URLs are treated as plain strings and are never opened.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

BATCH = 1024


class CharCNN(nn.Module):                      # same layers as the CNN notebook
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2))).amax(dim=2)
        return self.fc(self.drop(h)).squeeze(1)


class LogLSTM(nn.Module):                      # same layers as the RNN notebook
    def __init__(self, vocab_size, emb_dim=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.out(h[-1]).squeeze(1)


def encode(sequences, vocab, L):
    """Map tokens to indices (0 = padding, 1 = unknown) and cut or pad to L."""
    X = np.zeros((len(sequences), L), dtype=np.int64)
    n = np.ones(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        ids = [vocab.get(token, 1) for token in seq[:L]] or [1]   # empty input -> one unknown token
        X[i, :len(ids)] = ids
        n[i] = len(ids)
    return torch.from_numpy(X), torch.from_numpy(n)


@torch.no_grad()
def run(model, *tensors):
    model.eval()
    parts = [torch.sigmoid(model(*(t[i:i + BATCH] for t in tensors)))
             for i in range(0, len(tensors[0]), BATCH)]
    return torch.cat(parts).numpy().astype('float64') if parts else np.array([])


def score_urls(values, models_dir):
    ck = torch.load(os.path.join(models_dir, 'cnn_url.pt'), map_location='cpu', weights_only=True)
    model = CharCNN(len(ck['stoi']) + 2)
    model.load_state_dict(ck['state_dict'])
    X, _ = encode([v.strip() for v in values], ck['stoi'], ck['L'])
    return run(model, X), ck['threshold']


def score_events(values, models_dir):
    ck = torch.load(os.path.join(models_dir, 'hdfs_lstm.pt'), map_location='cpu', weights_only=True)
    model = LogLSTM(len(ck['event2idx']) + 2, ck['emb_dim'], ck['hidden'])
    model.load_state_dict(ck['state_dict'])
    sequences = [re.findall(r'E\d+', v.upper()) for v in values]   # accepts "E5 E22" and "[E5,E22]"
    X, n = encode(sequences, ck['event2idx'], ck['L'])
    return run(model, X, n), ck['threshold']


def main():
    ap = argparse.ArgumentParser(description='Score URLs or HDFS event sequences.')
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--models', default='models', help='folder with cnn_url.pt and hdfs_lstm.pt')
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    columns = {c.strip().lower(): c for c in df.columns}
    if ('url' in columns) == ('events' in columns):
        sys.exit("The input CSV needs exactly one of the columns 'url' or 'events'.")

    kind = 'url' if 'url' in columns else 'events'
    values = df[columns[kind]].tolist()
    empty = sum(not v.strip() for v in values)
    if empty:
        print(f'Warning: {empty} empty {kind} value(s); their scores are not meaningful.')

    score, threshold = (score_urls if kind == 'url' else score_events)(values, args.models)
    df['score'] = score
    df['alert'] = (score >= threshold).astype(int)
    df.to_csv(args.output, index=False)
    print(f"{len(df)} rows ({kind}) | threshold {threshold:.4f} | alerts {df['alert'].sum()} | saved {args.output}")


if __name__ == '__main__':
    main()
