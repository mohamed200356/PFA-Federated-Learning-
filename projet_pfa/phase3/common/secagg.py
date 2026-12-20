"""
Secure Aggregation (SecAgg+) - PFA Phase 4.6.

Principe (Bonawitz 2017 + Bell 2020):
    1. Chaque client genere une paire X25519 (sk, pk)
    2. Echange des pk via le serveur (route /pubkey + /pubkeys)
    3. Pour chaque paire (i, j):
       seed_ij = HKDF(X25519(sk_i, pk_j))   <- meme valeur des deux cotes
    4. Client i ajoute aux params:
         + PRG(seed_ij) si pk_i < pk_j (lex)
         - PRG(seed_ij) si pk_i > pk_j
    5. Serveur somme les params masques: les masques s'annulent par paires
       => serveur voit Sum(params_i), jamais params_i isole.
"""
from __future__ import annotations

import hashlib
import hmac
import struct
from typing import Dict, List, Tuple

import numpy as np

from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey, X25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding, NoEncryption, PrivateFormat, PublicFormat,
)
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes


# ===== CLES =====

def generate_keypair() -> Tuple[bytes, bytes]:
    """Genere (sk, pk) X25519. sk reste secret, pk est partagee."""
    sk = X25519PrivateKey.generate()
    sk_b = sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pk_b = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return sk_b, pk_b


def derive_pairwise_seed(my_priv: bytes, peer_pub: bytes,
                         info: bytes = b"PFA-FL-SecAgg+") -> bytes:
    """X25519(sk_me, pk_peer) puis HKDF -> 32 bytes de seed."""
    sk = X25519PrivateKey.from_private_bytes(my_priv)
    peer = X25519PublicKey.from_public_bytes(peer_pub)
    shared = sk.exchange(peer)
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info)
    return hkdf.derive(shared)


# ===== PRG (deterministic random generator) =====

def _prg_block(seed: bytes, counter: int, n_floats: int) -> np.ndarray:
    """Genere n_floats floats uniformes [-1, 1] depuis (seed, counter)."""
    out = np.empty(n_floats, dtype=np.float32)
    pos = 0
    while pos < n_floats:
        digest = hmac.new(seed, struct.pack(">Q", counter), hashlib.sha256).digest()
        # 8 floats par bloc HMAC (8 x 4 bytes)
        floats = np.frombuffer(digest, dtype=np.uint32).astype(np.float64)
        floats = (floats / 0xFFFFFFFF) * 2.0 - 1.0
        n = min(8, n_floats - pos)
        out[pos:pos + n] = floats[:n].astype(np.float32)
        pos += n
        counter += 1
    return out


def generate_mask_for_param(seed: bytes, shape, scale: float = 0.01) -> np.ndarray:
    """Masque deterministe de meme shape que le parametre."""
    n = int(np.prod(shape))
    flat = _prg_block(seed, 0, n) * scale
    return flat.reshape(shape).astype(np.float32)


# ===== MASQUAGE =====

def apply_masks(parameters: List[np.ndarray],
                my_pk: bytes,
                peer_seeds: Dict[bytes, bytes],
                scale: float = 0.01) -> List[np.ndarray]:
    """
    parameters : liste numpy de mes params locaux (apres entrainement)
    my_pk      : ma pk publique (pour determiner le sign)
    peer_seeds : dict {peer_pk: seed_partagee} (sans moi-meme)
    scale      : amplitude des masques (sera annule par sommation)
    """
    masked = [p.astype(np.float32).copy() for p in parameters]
    for peer_pk, seed in peer_seeds.items():
        if peer_pk == my_pk:
            continue
        sign = 1.0 if my_pk < peer_pk else -1.0
        for i, p in enumerate(masked):
            mask = generate_mask_for_param(seed, p.shape, scale=scale)
            masked[i] = (p + sign * mask).astype(np.float32)
    return masked


def aggregate_unmasked(client_params: List[List[np.ndarray]]) -> List[np.ndarray]:
    """Moyenne des params (les masques s'annulent par paires lors de la somme)."""
    if not client_params:
        raise ValueError("No client parameters")
    n = len(client_params)
    summed = [np.zeros_like(p) for p in client_params[0]]
    for cp in client_params:
        for i, p in enumerate(cp):
            summed[i] += p.astype(np.float32)
    return [(s / n).astype(np.float32) for s in summed]
