# PFA — Federated Learning pour la détection d'attaques Active Directory

Projet de Fin d'Année (PFA) : **apprentissage fédéré sécurisé** sur des données de sécurité AD,
avec authentification **RADIUS/NPS**, authentification mutuelle **mTLS (AD CS)** et agrégation
sécurisée **SecAgg+**, implémenté avec [Flower](https://flower.ai/).

> 📄 Rapport complet : [`Rapport_PFA/main.pdf`](Rapport_PFA/main.pdf)

## 🎯 Contexte

La détection d'intrusion dans les environnements Active Directory repose sur des journaux
d'événements sensibles. Centraliser ces données pose des problèmes de confidentialité.
Ce projet entraîne un modèle de classification **sans jamais centraliser les données** :
chaque client FL entraîne localement le modèle, seul le gradient chiffré (agrégation
sécurisée) transite vers le serveur.

- **Dataset** : OTRF Security-Datasets (Mordor) — 826 251 events → 227 fenêtres de 30 s
- **29 features** extraites par fenêtre (AD Security, Sysmon, PowerShell, Suspicious, Time)
- **9 classes** d'attaques (MITRE ATT&CK) : APT29, DCSync, Pass-the-Hash, Mimikatz, Rubeus…
- **3 clients** en partition **non-IID** (64 / 68 / 49 fenêtres)

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────┐
│ DC01.nord.corp (192.168.0.47)                              │
│  ├─ AD DS — domaine nord.corp + groupe FL-Participants     │
│  ├─ AD CS — CA "FL-Root-CA" (auto-enrollment GPO)          │
│  └─ NPS RADIUS (1812/1813 UDP)                             │
└──────────────┬─────────────────────────────────────────────┘
               │ RADIUS Access-Request (PAP)
┌──────────────▼─────────────────────────────────────────────┐
│ FL Server Ubuntu (192.168.0.1)                             │
│  ├─ Auth Server HTTPS (8443, mTLS) → token HMAC            │
│  └─ Flower gRPC (8444, mTLS, FedAvg + SecAgg+)             │
└──────────────▲─────────────────────────────────────────────┘
               │ gRPC + token HMAC
    ┌──────────┼─────────────┬─────────────┐
┌───┴───┐ ┌───┴───┐ ┌───────┴┐
│CLIENT01│ │CLIENT02│ │CLIENT03│   (partitions non-IID)
└────────┘ └────────┘ └────────┘
```

**Sécurité en 3 étapes** :
1. **RADIUS** — le client prouve son identité à l'annuaire (groupe `FL-Participants`)
2. **mTLS** — certificats AD CS signés par la CA `FL-Root-CA` (auto-enrollment GPO)
3. **SecAgg+** — les mises à jour sont agrégées de façon cryptographique : le serveur
   ne voit jamais la contribution individuelle d'un client

## 📂 Structure du dépôt

```
├── config.py                  # Config centralisée (phases 3-4) — secrets via variables d'env
├── phase2.py                  # Baseline MLP centralisé (phase 2)
├── fl_client.py / fl_strategy.py   # Scripts phases 1-2
├── Rapport_PFA/               # Rapport LaTeX (sources + figs + main.pdf)
└── projet_pfa/
    ├── fl_server.py / fl_client.py / split_data.py   # Scripts de la phase 2
    ├── data/README.md         # Description des données (.npz non versionnés)
    └── phase3/                # ★ Cœur du projet
        ├── DEPLOY.md          # Guide de déploiement complet
        ├── requirements.txt
        ├── common/            # config, auth RADIUS, modèle MLP, SecAgg+
        ├── server/            # auth_server (8443), fl_server Flower (8444), stratégie
        ├── client/            # client FL (auth RADIUS → token → entraînement)
        └── attacks/           # serveur curieux + property inference (évaluation)
```

## 🚀 Installation

```bash
git clone https://github.com/mohamed200356/PFA-Federated-Learning-.git
cd PFA-Federated-Learning-/projet_pfa/phase3
pip install -r requirements.txt
```

Dépendances : Python 3.10, `flwr==1.13.0`, `torch==2.4.1`, `numpy`, `scikit-learn`, `pyrad`.

## ⚙️ Configuration (variables d'environnement)

Les secrets **ne sont pas versionnés** — à définir avant le lancement :

```bash
export RADIUS_SECRET='<votre-secret-radius>'
export SESSION_SECRET='<votre-secret-session>'
```

Le reste de la configuration (IP, ports, hyperparamètres FL, SecAgg+) est dans
[`config.py`](config.py) et surchargeable par variables d'environnement.

## 📖 Déploiement

Suivre le guide complet : **[`projet_pfa/phase3/DEPLOY.md`](projet_pfa/phase3/DEPLOY.md)**
1. Setup FL Server (Ubuntu) : répertoires, données, certificats
2. Configuration AD (DC01) : groupe, GPO, CA, policy NPS
3. Lancement : `fl_server` → `auth_server` → 3 clients
4. Évaluation : métriques F1 par ronde, attaques (property inference, serveur curieux)

## 📊 Données

Les fichiers `.npz` ne sont **pas versionnés** (poids). Générez-les avec `split_data.py`
à partir des datasets OTRF, voir [`projet_pfa/data/README.md`](projet_pfa/data/README.md)
pour le format détaillé et le chargement.

## ✍️ Auteur

**Mohamed Benlfakih** — [github.com/mohamed200356](https://github.com/mohamed200356)
