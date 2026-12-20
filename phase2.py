#!/usr/bin/env python3
"""
PFA — Phase 2 : Baseline MLP centralisé
Charge les données de Phase 1, entraîne un MLP centralisé,
évalue sur le test set commun, sauvegarde le modèle et les métriques.
"""
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix, precision_score, recall_score)
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Reproductibilité
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

DATA_DIR = Path('/home/ubuntu/pfa/output')
OUT_DIR  = Path('/home/ubuntu/pfa/phase2_output')
OUT_DIR.mkdir(exist_ok=True, parents=True)

# 1. Charger les données
print("=" * 60)
print("PHASE 2 — Baseline MLP centralisé")
print("=" * 60)

train = np.load(DATA_DIR / 'centralized_train.npz')
test  = np.load(DATA_DIR / 'server_test.npz')
with open(DATA_DIR / 'metadata.pkl', 'rb') as f:
    meta = pickle.load(f)

X_train, y_train = train['X'], train['y']
X_test,  y_test  = test['X'],  test['y']
N_FEATURES = meta['n_features']
N_CLASSES  = meta['n_classes']
CLASSES    = meta['classes']

print(f"\nTrain: {X_train.shape}   Test: {X_test.shape}")
print(f"Classes ({N_CLASSES}): {CLASSES}")
print(f"\nDistribution train:")
for c, n in zip(CLASSES, np.bincount(y_train, minlength=N_CLASSES)):
    print(f"  {c:25s} {n:>4}")

# 2. Définir le MLP
class MLP(nn.Module):
    def __init__(self, n_in, n_classes, hidden=(64, 32), dropout=0.2):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, n_classes)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nDevice: {device}")

model = MLP(N_FEATURES, N_CLASSES).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Modèle: {model}")
print(f"Total params: {n_params:,}")

# 3. Pondération des classes (gestion du déséquilibre)
class_counts = np.bincount(y_train, minlength=N_CLASSES)
class_weights = (len(y_train) / (N_CLASSES * np.maximum(class_counts, 1))).astype(np.float32)
class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
print(f"\nClass weights: {dict(zip(CLASSES, class_weights.round(2).tolist()))}")

# 4. Préparer les loaders
X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32, device=device)
y_test_t  = torch.tensor(y_test,  dtype=torch.long, device=device)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

# 5. Entraînement
EPOCHS = 100
LR = 1e-3
WD = 1e-4

criterion = nn.CrossEntropyLoss(weight=class_weights_t)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)

print(f"\nEntraînement: {EPOCHS} epochs, lr={LR}, batch=32")
history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'test_acc': [], 'test_f1': []}

for ep in range(1, EPOCHS + 1):
    model.train()
    losses = []
    for xb, yb in train_loader:
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    # Évaluation
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train_t).argmax(dim=1).cpu().numpy()
        test_pred  = model(X_test_t).argmax(dim=1).cpu().numpy()
    train_acc = accuracy_score(y_train, train_pred)
    test_acc  = accuracy_score(y_test,  test_pred)
    test_f1   = f1_score(y_test, test_pred, average='macro', zero_division=0)

    history['epoch'].append(ep)
    history['train_loss'].append(float(np.mean(losses)))
    history['train_acc'].append(train_acc)
    history['test_acc'].append(test_acc)
    history['test_f1'].append(test_f1)

    if ep % 10 == 0 or ep == 1:
        print(f"  Epoch {ep:3d} | loss {np.mean(losses):.4f} | train_acc {train_acc:.3f} | "
              f"test_acc {test_acc:.3f} | test_f1 {test_f1:.3f}")

# 6. Évaluation finale
print("\n" + "=" * 60)
print("ÉVALUATION FINALE")
print("=" * 60)

model.eval()
with torch.no_grad():
    y_pred = model(X_test_t).argmax(dim=1).cpu().numpy()

acc      = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_w     = f1_score(y_test, y_pred, average='weighted', zero_division=0)
prec_m   = precision_score(y_test, y_pred, average='macro', zero_division=0)
rec_m    = recall_score(y_test, y_pred, average='macro', zero_division=0)

print(f"\nAccuracy        : {acc:.4f}")
print(f"F1 macro        : {f1_macro:.4f}")
print(f"F1 weighted     : {f1_w:.4f}")
print(f"Precision macro : {prec_m:.4f}")
print(f"Recall macro    : {rec_m:.4f}")

print("\nClassification report par classe:")
report = classification_report(y_test, y_pred, target_names=CLASSES,
                               zero_division=0, digits=3)
print(report)

cm = confusion_matrix(y_test, y_pred, labels=list(range(N_CLASSES)))
print("Matrice de confusion:")
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string())

# 7. Sauvegarder modèle + figures + rapport
torch.save({
    'model_state': model.state_dict(),
    'arch': {'n_in': N_FEATURES, 'n_classes': N_CLASSES, 'hidden': (64, 32)},
    'classes': CLASSES,
    'feature_cols': meta['feature_cols'],
    'metrics': {
        'accuracy': float(acc),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_w),
        'precision_macro': float(prec_m),
        'recall_macro': float(rec_m),
    },
}, OUT_DIR / 'mlp_centralized.pt')

# Courbes d'apprentissage
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history['epoch'], history['train_loss'], label='train loss')
axes[0].set_xlabel('epoch'); axes[0].set_ylabel('loss'); axes[0].legend(); axes[0].grid()
axes[0].set_title('Loss')
axes[1].plot(history['epoch'], history['train_acc'], label='train acc')
axes[1].plot(history['epoch'], history['test_acc'],  label='test acc')
axes[1].plot(history['epoch'], history['test_f1'],   label='test F1 macro')
axes[1].set_xlabel('epoch'); axes[1].set_ylabel('score'); axes[1].legend(); axes[1].grid()
axes[1].set_title('Accuracy / F1')
plt.tight_layout()
plt.savefig(OUT_DIR / 'training_curves.png', dpi=120)
plt.close()

# Matrice de confusion
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASSES, yticklabels=CLASSES, cbar=True)
plt.xlabel('Prédiction'); plt.ylabel('Vérité')
plt.title(f'Matrice de confusion — Baseline centralisé\n'
          f'Accuracy={acc:.3f} | F1 macro={f1_macro:.3f}')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT_DIR / 'confusion_matrix.png', dpi=120)
plt.close()

# Rapport markdown
md_lines = [
    "# Phase 2 — Baseline MLP centralisé",
    "",
    "## Architecture",
    f"- Input: {N_FEATURES} features",
    f"- Hidden: 64 → 32 (ReLU + Dropout 0.2)",
    f"- Output: {N_CLASSES} classes",
    f"- Params totaux: {n_params:,}",
    "",
    "## Hyperparamètres",
    f"- Epochs: {EPOCHS}",
    f"- Learning rate: {LR}",
    f"- Weight decay: {WD}",
    f"- Batch size: 32",
    f"- Optimizer: Adam",
    f"- Loss: CrossEntropy avec class weights",
    "",
    "## Métriques sur server_test",
    f"- **Accuracy** : {acc:.4f}",
    f"- **F1 macro** : {f1_macro:.4f}",
    f"- **F1 weighted** : {f1_w:.4f}",
    f"- **Precision macro** : {prec_m:.4f}",
    f"- **Recall macro** : {rec_m:.4f}",
    "",
    "## Classification report",
    "```",
    report,
    "```",
    "",
    "## Matrice de confusion",
    "Lignes = vérité, colonnes = prédiction",
    "```",
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string(),
    "```",
    "",
    "## Fichiers",
    "- `mlp_centralized.pt` — modèle PyTorch entraîné",
    "- `training_curves.png` — courbes loss/accuracy/F1",
    "- `confusion_matrix.png` — matrice de confusion",
    "- `metrics.json` — métriques au format JSON",
    "- `report.md` — ce rapport",
]
(OUT_DIR / 'report.md').write_text('\n'.join(md_lines))

with open(OUT_DIR / 'metrics.json', 'w') as f:
    json.dump({
        'accuracy': float(acc),
        'f1_macro': float(f1_macro),
        'f1_weighted': float(f1_w),
        'precision_macro': float(prec_m),
        'recall_macro': float(rec_m),
        'history': history,
    }, f, indent=2)

print(f"\n✓ Sauvegardé dans {OUT_DIR}")
import os
os.system(f'ls -lh {OUT_DIR}')
