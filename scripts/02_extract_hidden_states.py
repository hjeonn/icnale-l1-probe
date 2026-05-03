import os
import argparse

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModel, AutoTokenizer,
    BertModel, BertTokenizer,
    XLMRobertaModel, XLMRobertaTokenizer,
)


MODEL_REGISTRY = {
    "mbert":    ("bert-base-multilingual-cased",  BertTokenizer,      BertModel),
    "xlmr":     ("xlm-roberta-base",              XLMRobertaTokenizer, XLMRobertaModel),
    "mdeberta": ("microsoft/mdeberta-v3-base",    AutoTokenizer,       AutoModel),
}


def extract_hidden_states(texts, model, tokenizer,
                           device="cuda", batch_size=16, max_length=512):
    model.eval()
    model.to(device)
    all_hidden = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded, output_hidden_states=True)

        cls_layers = torch.stack(
            [h[:, 0, :] for h in outputs.hidden_states], dim=1
        ).cpu().numpy()

        all_hidden.append(cls_layers)

        if (i // batch_size) % 5 == 0:
            print(f"  {i + len(batch)}/{len(texts)}")

    return np.concatenate(all_hidden, axis=0)


def main(args):
    os.makedirs("data", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    df = pd.read_csv("data/df_primary_v2.csv")
    texts = df["text"].tolist()
    labels = df["l1"].tolist()
    print(f"Essays: {len(texts)}")

    models_to_run = args.models if args.models else list(MODEL_REGISTRY.keys())

    for key in models_to_run:
        model_name, tok_cls, model_cls = MODEL_REGISTRY[key]
        print(f"\nLoading {key} ({model_name})...")
        tokenizer = tok_cls.from_pretrained(model_name)
        model = model_cls.from_pretrained(model_name)

        print(f"Extracting hidden states...")
        hs = extract_hidden_states(texts, model, tokenizer, device=device,
                                   batch_size=args.batch_size)
        print(f"Shape: {hs.shape}")

        out_path = f"data/{key}_hidden_states_v2.npy"
        np.save(out_path, hs)
        print(f"Saved: {out_path}")

        del model
        torch.cuda.empty_cache()

    np.save("data/labels_v2.npy", np.array(labels))
    print("\nSaved: data/labels_v2.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY.keys()),
                        help="Models to run (default: all)")
    parser.add_argument("--batch_size", type=int, default=16)
    main(parser.parse_args())
