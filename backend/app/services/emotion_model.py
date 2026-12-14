"""RoBERTa emotion classifier network, shared by training (training/train_emotion_classifier.py)
and inference (services/classifier.py) so both always use the exact same architecture.

Requires the optional ML dependencies (torch, transformers): see backend/requirements-ml.txt.
"""
from __future__ import annotations

import torch.nn as nn
from transformers import RobertaConfig, RobertaModel


class EmotionClassifier(nn.Module):
    """roberta-base encoder -> pooled [CLS] representation -> dropout -> linear layer over emotion labels."""

    def __init__(
        self,
        num_classes: int,
        *,
        base_model: str = "roberta-base",
        config: RobertaConfig | None = None,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        if pretrained:
            # Training: start from the pretrained encoder weights.
            self.roberta = RobertaModel.from_pretrained(base_model)
        else:
            # Inference: build the empty architecture; the fine-tuned state_dict supplies every weight,
            # so the 500 MB pretrained checkpoint never has to be downloaded at serving time.
            self.roberta = RobertaModel(config or RobertaConfig.from_pretrained(base_model))
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.roberta.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        pooled = self.roberta(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return self.classifier(self.dropout(pooled))
