"""Train MobileNetV3-small on the 25-class Indian food images (CPU).

Run from the project folder:
    python train_food.py

Data: data/food/images/train and data/food/images/valid (ImageFolder layout).
Outputs (data/food/):
    food_cnn.pt, class_names.json, food_cnn_results.json
Note: there is no separate test split, so the reported accuracy is on the
'valid' folder, which is also used to pick the best epoch (slightly optimistic).
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torchvision import datasets, models, transforms

SEED = 42
EPOCHS = 10
BATCH = 64
IMG = 224
ROOT = Path("C:/food_images")
OUT = Path("data/food")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, torch.get_num_threads()))

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG, scale=(0.5, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_ds = datasets.ImageFolder(ROOT / "train", train_tf)
valid_ds = datasets.ImageFolder(ROOT / "valid", eval_tf)
assert train_ds.classes == valid_ds.classes, "train/valid class folders differ"
classes = train_ds.classes
print(f"{len(classes)} classes, {len(train_ds)} train, {len(valid_ds)} valid")

train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
valid_dl = torch.utils.data.DataLoader(valid_ds, batch_size=BATCH, shuffle=False, num_workers=0)

model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))

opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.CrossEntropyLoss()


def evaluate():
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in valid_dl:
            preds += model(x).argmax(1).tolist()
            labels += y.tolist()
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    return acc, labels, preds


best_acc, best_state = 0.0, None
for ep in range(1, EPOCHS + 1):
    model.train()
    t0, total, n = time.time(), 0.0, 0
    for x, y in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        n += len(y)
    sched.step()
    acc, labels, preds = evaluate()
    print(f"epoch {ep}/{EPOCHS}  loss {total / n:.4f}  valid acc {acc:.4f}  ({time.time() - t0:.0f}s)")
    if acc > best_acc:
        best_acc = acc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
acc, labels, preds = evaluate()
report = classification_report(labels, preds, target_names=classes, output_dict=True, zero_division=0)

torch.save(model.state_dict(), OUT / "food_cnn.pt")
(OUT / "class_names.json").write_text(json.dumps(classes, indent=2))
(OUT / "food_cnn_results.json").write_text(json.dumps({
    "valid_accuracy": acc,
    "macro_f1": report["macro avg"]["f1-score"],
    "epochs": EPOCHS, "img_size": IMG, "seed": SEED,
    "per_class_f1": {c: report[c]["f1-score"] for c in classes},
}, indent=2))
print(f"\nBest valid acc {acc:.4f}, macro F1 {report['macro avg']['f1-score']:.4f}")
print("Saved food_cnn.pt, class_names.json, food_cnn_results.json in data/food/")

