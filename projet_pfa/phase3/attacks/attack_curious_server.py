"""
Attaque #1 - Honest-but-Curious Server.

Demontre que SANS SecAgg, le serveur a acces en clair aux parametres
individuels de chaque client. Avec SecAgg, il ne verrait que la somme
masquee (impossible d'isoler les contributions individuelles).

Usage:
  python -m phase3.attacks.attack_curious_server [--round 1] [--top 5]

Pre-requis:
  - Avoir lance un run FL avec ATTACK_LOG_UPDATES=1
  - Les fichiers round_XX_updates.npz doivent etre dans output_phase3/attack_logs/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ..common import config


LAYER_NAMES = [
    "fc1.weight (29 -> 64)",
    "fc1.bias (64,)",
    "fc2.weight (64 -> 32)",
    "fc2.bias (32,)",
    "fc3.weight (32 -> 9)",
    "fc3.bias (9,)",
]


def load_round_updates(round_num, log_dir):
    path = log_dir / f"round_{round_num:02d}_updates.npz"
    if not path.exists():
        print(f"[!] Fichier introuvable: {path}", file=sys.stderr)
        print(f"    Verifie que tu as lance le serveur avec ATTACK_LOG_UPDATES=1",
              file=sys.stderr)
        sys.exit(1)
    print(f"[+] Chargement de {path}")
    return dict(np.load(path))


def extract_clients(data):
    cids = set()
    for k in data.keys():
        if k.startswith("client_") and "_layer_" in k:
            cid = k.split("_layer_")[0].replace("client_", "", 1)
            cids.add(cid)
    return sorted(cids)


def banner(title):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def display_parameters(data, cids, top_k):
    banner("ATTAQUE #1 - Le serveur curieux a TOUT en clair")
    print(f"\n[+] Clients detectes dans cette ronde: {len(cids)}")
    for cid in cids:
        print(f"    - cid = {cid[:16]}...")

    n_layers = sum(1 for k in data.keys()
                   if k.startswith(f"client_{cids[0]}_layer_"))

    for layer_idx in range(n_layers):
        name = (LAYER_NAMES[layer_idx]
                if layer_idx < len(LAYER_NAMES)
                else f"layer_{layer_idx}")
        banner(f"Layer {layer_idx} - {name}")
        for cid in cids:
            arr = data[f"client_{cid}_layer_{layer_idx}"]
            flat = arr.flatten()
            print(f"\n  Client {cid[:12]}... | shape={arr.shape}")
            print(f"    {top_k} premiers poids: {flat[:top_k]}")
            print(f"    norme L2: {np.linalg.norm(flat):.4f}")
            print(f"    moyenne:  {flat.mean():+.6f}")
            print(f"    ecart-type: {flat.std():.6f}")


def compare_clients(data, cids):
    banner("FUITE D'INFORMATION - distances entre clients")

    n_layers = sum(1 for k in data.keys()
                   if k.startswith(f"client_{cids[0]}_layer_"))
    last_layer = n_layers - 1

    print(f"\nDistance L2 sur le dernier layer (fc3.bias):")
    print(f"  -> chaque colonne du dernier layer represente une classe")
    print(f"  -> les differences entre clients revelent leurs donnees locales\n")

    print(f"  {'':16}", end="")
    for cid in cids:
        print(f"{cid[:8]:>12}", end="")
    print()

    for cid_a in cids:
        a = data[f"client_{cid_a}_layer_{last_layer}"].flatten()
        print(f"  {cid_a[:14]:>14}  ", end="")
        for cid_b in cids:
            b = data[f"client_{cid_b}_layer_{last_layer}"].flatten()
            d = np.linalg.norm(a - b)
            print(f"{d:>12.4f}", end="")
        print()


def conclusion():
    banner("CONCLUSION")
    print("""
  SANS SecAgg (situation actuelle):
     -> Le serveur voit en CLAIR les parametres de chaque client.
     -> Il peut comparer les clients, deduire leurs donnees locales,
        identifier des patterns, faire de l'inference de proprietes.
     -> Le canal mTLS protege uniquement EN TRANSIT, pas au niveau du serveur.

  AVEC SecAgg+ (apres integration):
     -> Chaque client masque ses params avec un secret partage.
     -> Le serveur ne peut dechiffrer QUE la SOMME (les masques s'annulent).
     -> Impossible d'isoler les contributions individuelles.
     -> Cette attaque (lecture des params individuels) ECHOUE.

  -> SecAgg+ est essentiel pour la confidentialite face a un serveur curieux.
""")


def main():
    parser = argparse.ArgumentParser(description="Attaque honest-but-curious server")
    parser.add_argument("--round", type=int, default=1,
                        help="Numero de la ronde a inspecter (defaut: 1)")
    parser.add_argument("--top", type=int, default=5,
                        help="Nombre de poids a afficher par layer (defaut: 5)")
    parser.add_argument("--log-dir", type=Path,
                        default=config.OUT_DIR / "attack_logs",
                        help="Repertoire des logs d'attaque")
    args = parser.parse_args()

    data = load_round_updates(args.round, args.log_dir)
    cids = extract_clients(data)
    if not cids:
        print("[!] Aucun client detecte dans le fichier", file=sys.stderr)
        sys.exit(1)

    display_parameters(data, cids, args.top)
    compare_clients(data, cids)
    conclusion()


if __name__ == "__main__":
    main()
