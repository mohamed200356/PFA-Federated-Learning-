"""
Attaque #2 - Property Inference (label distribution inference).

Demontre que SANS SecAgg, le serveur peut INFERER les classes presentes
chez chaque client en analysant les updates du dernier layer (fc3).

Principe:
  En non-IID, chaque client n'entraine fortement que les neurones de
  sortie correspondant aux classes qu'il VOIT. En comparant chaque client
  a la moyenne, on identifie ses classes "actives".

Usage:
  python -m phase3.attacks.attack_property_inference [--rounds 25 26 27 28 29 30] [--top 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from ..common import config


def load_round(round_num, log_dir):
    path = log_dir / f"round_{round_num:02d}_updates.npz"
    if not path.exists():
        print(f"[!] Fichier introuvable: {path}", file=sys.stderr)
        sys.exit(1)
    return dict(np.load(path))


def extract_clients(data):
    cids = set()
    for k in data.keys():
        if k.startswith("client_") and "_layer_" in k:
            cid = k.split("_layer_")[0].replace("client_", "", 1)
            cids.add(cid)
    return sorted(cids)


def compute_class_scores(data, cids):
    """Score[client][class] = ||fc3.weight[class] - mean|| + |fc3.bias[class] - mean|.

    Plus le score est eleve, plus le client a vu cette classe localement."""
    weights = {cid: data[f"client_{cid}_layer_4"] for cid in cids}  # (9, 32)
    biases = {cid: data[f"client_{cid}_layer_5"] for cid in cids}   # (9,)

    n_classes = biases[cids[0]].shape[0]
    w_mean = np.mean([weights[cid] for cid in cids], axis=0)
    b_mean = np.mean([biases[cid] for cid in cids], axis=0)

    scores = {}
    for cid in cids:
        w_dev = np.linalg.norm(weights[cid] - w_mean, axis=1)
        b_dev = np.abs(biases[cid] - b_mean)
        scores[cid] = w_dev + b_dev
    return scores, n_classes


def aggregate_rounds(rounds, log_dir):
    """Agrege les scores sur plusieurs rondes pour reduire le bruit."""
    all_scores = None
    cids_ref = None
    n_classes = None
    used = []
    for r in rounds:
        data = load_round(r, log_dir)
        cids = extract_clients(data)
        if cids_ref is None:
            cids_ref = cids
        elif cids != cids_ref:
            print(f"[!] Cid differents en ronde {r}, ignoree")
            continue
        scores, n_classes = compute_class_scores(data, cids)
        if all_scores is None:
            all_scores = {cid: s.copy() for cid, s in scores.items()}
        else:
            for cid in cids:
                all_scores[cid] += scores[cid]
        used.append(r)
    for cid in all_scores:
        all_scores[cid] /= len(used)
    return all_scores, cids_ref, n_classes, used


def banner(title):
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)


def display(scores, cids, n_classes, top_k, used_rounds):
    banner("ATTAQUE #2 - Property Inference (devinette des classes locales)")
    print(f"\n[+] Methode: deviation de fc3 (weight+bias) par rapport a la moyenne")
    print(f"[+] Rondes agregees: {used_rounds}")
    print(f"[+] {len(cids)} clients detectes\n")

    print(f"  Tableau des scores de deviation par (client, classe):")
    print(f"  (score eleve = classe probablement presente dans le dataset du client)\n")

    header = f"  {'Client':>16}  "
    for c in range(n_classes):
        header += f" cls_{c:>1}  "
    print(header)
    print("  " + "-" * (len(header) - 2))

    for cid in cids:
        row = f"  {cid[:14]:>16}  "
        for c in range(n_classes):
            row += f"{scores[cid][c]:6.3f}  "
        print(row)

    print()
    banner(f"INFERENCE - top-{top_k} classes les plus probables par client")
    for cid in cids:
        top_idx = np.argsort(scores[cid])[::-1][:top_k]
        top_sorted = sorted(top_idx.tolist())
        scores_top = [f"{scores[cid][i]:.3f}" for i in top_idx]
        print(f"  Client {cid[:14]} -> classes {top_sorted}")
        print(f"      scores correspondants: {scores_top}")


def conclusion():
    banner("CONCLUSION")
    print("""
  SANS SecAgg:
    -> Le serveur INFERE la distribution de labels de chaque client
       sans jamais voir leurs donnees brutes.
    -> Cela viole le principe fondamental du FL: "les donnees restent locales".

  AVEC SecAgg+:
    -> Le serveur ne recoit que la SOMME masquee des updates.
    -> Impossible d'isoler fc3 de chaque client individuellement.
    -> La deviation par rapport a la moyenne n'a plus de sens
       puisqu'il n'y a qu'UNE seule valeur agregee.
    -> Cette attaque ECHOUE.

  Pour valider: lancer check_ground_truth.py sur chaque CLIENT01/02/3
  et comparer les classes reelles avec les classes devinees ci-dessus.
""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, nargs="+",
                        default=list(range(25, 31)),
                        help="Rondes a agreger (defaut: 25..30)")
    parser.add_argument("--top", type=int, default=4,
                        help="Top-K classes par client (defaut: 4)")
    parser.add_argument("--log-dir", type=Path,
                        default=config.OUT_DIR / "attack_logs")
    args = parser.parse_args()

    scores, cids, n_classes, used = aggregate_rounds(args.rounds, args.log_dir)
    display(scores, cids, n_classes, args.top, used)
    conclusion()


if __name__ == "__main__":
    main()
