"""
Test unitaire SecAgg+ - verifie que les masques s'annulent par sommation.

Lancer depuis ~/projet_pfa avec:
    source venv/bin/activate
    python test_secagg.py
"""
import numpy as np

from phase3.common.secagg import (
    generate_keypair, derive_pairwise_seed, apply_masks, aggregate_unmasked
)

print("=" * 60)
print("Test SecAgg+ : 3 clients, 2 tenseurs de parametres")
print("=" * 60)

# Setup 3 clients (chacun genere sa paire X25519)
sk_a, pk_a = generate_keypair()
sk_b, pk_b = generate_keypair()
sk_c, pk_c = generate_keypair()

print(f"pk_a = {pk_a.hex()[:24]}...")
print(f"pk_b = {pk_b.hex()[:24]}...")
print(f"pk_c = {pk_c.hex()[:24]}...")
print()

# Verifier la symetrie DH: derive(sk_a, pk_b) == derive(sk_b, pk_a)
s_ab = derive_pairwise_seed(sk_a, pk_b)
s_ba = derive_pairwise_seed(sk_b, pk_a)
print("Symetrie DH (s_ab == s_ba):", s_ab == s_ba)
assert s_ab == s_ba, "ERREUR: DH non-symetrique"
print()

# Vrais params (a la fin de l'entrainement local)
P_A = [np.array([5.0, 1.0]), np.array([[2.0, 3.0]])]
P_B = [np.array([3.0, 2.0]), np.array([[1.0, 4.0]])]
P_C = [np.array([8.0, 4.0]), np.array([[5.0, 6.0]])]

# Echange de pk + derivation des seeds (cote chaque client)
seeds_A = {pk_b: derive_pairwise_seed(sk_a, pk_b),
           pk_c: derive_pairwise_seed(sk_a, pk_c)}
seeds_B = {pk_a: derive_pairwise_seed(sk_b, pk_a),
           pk_c: derive_pairwise_seed(sk_b, pk_c)}
seeds_C = {pk_a: derive_pairwise_seed(sk_c, pk_a),
           pk_b: derive_pairwise_seed(sk_c, pk_b)}

# Masquage (scale=1.0 pour bien voir le bruit)
M_A = apply_masks(P_A, pk_a, seeds_A, scale=1.0)
M_B = apply_masks(P_B, pk_b, seeds_B, scale=1.0)
M_C = apply_masks(P_C, pk_c, seeds_C, scale=1.0)

print("Params A originaux:", P_A[0])
print("Params A masques  :", M_A[0])
print("--> Le serveur voit M_A, pas P_A. M_A != P_A => OK")
print()

# Le serveur ne voit jamais P_A, P_B, P_C separement
# Il agrege M_A, M_B, M_C
moyenne = aggregate_unmasked([M_A, M_B, M_C])
moyenne_attendue = [(P_A[i] + P_B[i] + P_C[i]) / 3 for i in range(len(P_A))]

print("Moyenne calculee :", moyenne[0])
print("Moyenne attendue :", moyenne_attendue[0])
match0 = np.allclose(moyenne[0], moyenne_attendue[0], atol=1e-5)
match1 = np.allclose(moyenne[1], moyenne_attendue[1], atol=1e-5)
print()
print(f"Tenseur 0 - MATCH: {match0}")
print(f"Tenseur 1 - MATCH: {match1}")
print()

if match0 and match1:
    print("=" * 60)
    print("TEST OK: SecAgg+ fonctionne mathematiquement.")
    print("Le serveur recupere la MOYENNE sans voir les params individuels.")
    print("=" * 60)
else:
    print("ECHEC du test")
    raise SystemExit(1)
