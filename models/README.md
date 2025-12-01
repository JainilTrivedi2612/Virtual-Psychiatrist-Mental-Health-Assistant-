# Model weights

Put the fine-tuned RoBERTa emotion classifier here (not committed to git, it is ~500 MB):

```
models/emotion_classifier/
├── model.pth      # state_dict saved by training/train_emotion_classifier.py
└── labels.json    # emotion labels in the classifier's output order
```

Produce them with `python training/train_emotion_classifier.py` (a GPU is strongly recommended).
When they are present and the ML dependencies are installed (`backend/requirements-ml.txt`),
the backend loads RoBERTa automatically. Without them it falls back to a similar-case classifier.
