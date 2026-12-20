# PFA — Phase 1 Output

Données générées à partir du dataset OTRF Security-Datasets (Mordor) pour la détection d'attaques AD via Federated Learning + Secure Aggregation.

## Fichiers

| Fichier | Contenu | Utilisation |
|---|---|---|
| `centralized_train.npz` | X_train + y_train (181 fenêtres) | Phase 2 — baseline MLP centralisé |
| `server_test.npz` | X_test + y_test (46 fenêtres) | Phases 2/3/4/6 — évaluation |
| `client01_train.npz` | Partition non-IID (64 fenêtres) | Phase 3 — FL Client01 |
| `client02_train.npz` | Partition non-IID (68 fenêtres) | Phase 3 — FL Client02 |
| `client03_train.npz` | Partition non-IID (49 fenêtres) | Phase 3 — FL Client03 |
| `metadata.pkl` | LabelEncoder, StandardScaler, feature names | Toutes phases |

## Format

Chaque `.npz` contient :
- `X` : array float32 de shape `(n_samples, 29)`
- `y` : array int64 de shape `(n_samples,)`

## 29 features extraites par fenêtre de 30s par hostname

**AD Security (12)** : `n_events`, `n_logon_ok`, `n_logon_fail`, `n_tgt`, `n_tgs`, `n_tgs_rc4`, `n_ds_access`, `n_priv`, `n_explicit_logon`, `n_acct_new`, `n_acct_mod`, `n_logon_type_3`, `n_logon_type_10`

**Sysmon (7)** : `n_proc_create`, `n_net_conn`, `n_img_loaded`, `n_proc_access`, `n_file_create`, `n_reg_create`, `n_reg_setvalue`

**PowerShell (3)** : `n_psh800`, `n_psh4103`, `n_psh4104`

**Suspicious (3)** : `n_suspicious_proc`, `n_distinct_targets`, `n_distinct_procs`

**Time (3)** : `ratio_fail_succ`, `hour`, `is_night`

## 9 classes (label_enc 0-8)

| Index | Classe | MITRE |
|---|---|---|
| 0 | apt29 | Chaîne complète APT29 |
| 1 | cred_dump_mimikatz | T1003.001 |
| 2 | dcsync_covenant | T1003.006 |
| 3 | dcsync_empire | T1003.006 |
| 4 | ntds_dump | T1003.003 |
| 5 | pass_the_hash | T1550.002 |
| 6 | pass_the_ticket | T1550.003 |
| 7 | rubeus_asktgt | T1558 |
| 8 | sam_dump | T1003.002 |

## Source

Datasets OTRF Security-Datasets parsés :
- `compound/apt29/day1` et `day2`
- `atomic/windows/credential_access/host/` (9 scénarios d'attaques)

826 251 events bruts → 656 fenêtres → 227 fenêtres après downsampling de la classe apt29 (cap à 120).

## Comment charger

```python
import numpy as np
import pickle

data = np.load('client01_train.npz')
X, y = data['X'], data['y']

with open('metadata.pkl', 'rb') as f:
    meta = pickle.load(f)
classes = meta['classes']  # ['apt29', 'cred_dump_mimikatz', ...]
feats = meta['feature_cols']  # liste des 29 noms de features
```
