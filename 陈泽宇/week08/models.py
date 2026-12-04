"""A shared-weight Bi-Encoder and an order-symmetrized Cross-Encoder."""
from contextlib import nullcontext

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

BASE_MODEL = "google-bert/bert-base-chinese"
LAYERS = 8
SINGLE_MAX = 64
PAIR_MAX = 128
MARGIN = 0.3


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    return device


def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


class Matcher(nn.Module):
    def __init__(self, kind, base, layers=LAYERS):
        super().__init__()
        self.kind = kind
        config = AutoConfig.from_pretrained(base, num_hidden_layers=layers, return_dict=True)
        encoder = AutoModel.from_pretrained(base, config=config, add_pooling_layer=False)
        self.encoder = get_peft_model(encoder, LoraConfig(
            task_type="FEATURE_EXTRACTION", r=12, lora_alpha=24, lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
        ))
        if self.kind == "cross":
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(config.hidden_size, 1))

    def embedding(self, tokenizer, texts, device):
        batch = tokenizer(texts, padding=True, truncation=True, max_length=SINGLE_MAX,
                          return_tensors="pt", return_special_tokens_mask=True).to(device)
        mask = ((batch["attention_mask"] == 1) & (batch.pop("special_tokens_mask") == 0)).unsqueeze(-1)
        states = self.encoder(**batch).last_hidden_state.float()
        return F.normalize((states * mask).sum(1) / mask.sum(1).clamp_min(1), dim=-1)

    def cross_logits(self, tokenizer, left, right, device):
        batch = tokenizer(left, right, padding=True, truncation=True, max_length=PAIR_MAX,
                          return_tensors="pt").to(device)
        states = self.encoder(**batch).last_hidden_state
        return self.head(states[:, 0]).squeeze(-1).float()

    def loss(self, tokenizer, left, right, target, device):
        if self.kind == "bi":
            vectors = self.embedding(tokenizer, left + right, device)
            return F.cosine_embedding_loss(vectors[:len(left)], vectors[len(left):],
                                           target * 2 - 1, margin=MARGIN)
        logits = self.cross_logits(tokenizer, left, right, device)
        return F.binary_cross_entropy_with_logits(logits, target)

    def scores(self, tokenizer, left, right, device):
        if self.kind == "bi":
            vectors = self.embedding(tokenizer, left + right, device)
            return (vectors[:len(left)] * vectors[len(left):]).sum(-1).clamp(-1, 1)
        # Both orders are scored in one batch and combined in logit space.
        logits = self.cross_logits(tokenizer, left + right, right + left, device)
        return ((logits[:len(left)] + logits[len(left):]) * 0.5).sigmoid()


def checkpoint_state(model):
    return {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}


def load_matcher(path, base, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = Matcher(saved["kind"], base, saved["layers"])
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if expected != set(saved["state"]):
        raise ValueError("Checkpoint does not match the configured model")
    model.load_state_dict(saved["state"], strict=False)
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True)
    return model.to(device).eval(), tokenizer, saved
