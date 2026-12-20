"""
Configuration centralisée Phase 3-4 PFA.
"""
import os
from pathlib import Path


# ─────────────── Réseau ───────────────
FL_SERVER_HOST = os.getenv("FL_SERVER_HOST", "flserver.nord.corp")
FL_SERVER_IP = os.getenv("FL_SERVER_IP", "192.168.0.1")
FL_AUTH_PORT = int(os.getenv("FL_AUTH_PORT", "8443"))   # auth RADIUS pre-FL
FL_TRAIN_PORT = int(os.getenv("FL_TRAIN_PORT", "8444")) # Flower gRPC

# ─────────────── RADIUS / NPS ───────────────
RADIUS_HOST = os.getenv("RADIUS_HOST", "192.168.0.47")  # DC01
RADIUS_PORT = int(os.getenv("RADIUS_PORT", "1812"))
RADIUS_SECRET = os.getenv("RADIUS_SECRET", "")  # obligatoire : définir la var d'env RADIUS_SECRET
RADIUS_NAS_IP = os.getenv("RADIUS_NAS_IP", FL_SERVER_IP)
RADIUS_TIMEOUT = int(os.getenv("RADIUS_TIMEOUT", "5"))
RADIUS_RETRIES = int(os.getenv("RADIUS_RETRIES", "3"))

# ─────────────── Active Directory (LDAP) ───────────────
AD_DOMAIN = os.getenv("AD_DOMAIN", "nord.corp")
AD_GROUP = os.getenv("AD_GROUP", "FL-Participants")

# ─────────────── Certificats AD CS / mTLS ───────────────
CERTS_DIR = Path(os.getenv("CERTS_DIR", "/etc/flower/certs"))
CA_CERT = CERTS_DIR / "FL-Root-CA.pem"
SERVER_CERT = CERTS_DIR / "server.crt"
SERVER_KEY = CERTS_DIR / "server.key"

# Côté Windows clients, certif machine dans Cert:\LocalMachine\My
# Sera exporté en .pfx + extrait en .crt+.key au déploiement
CLIENT_CERT_DIR = Path(os.getenv("CLIENT_CERT_DIR", "C:/PFA/certs"))

# ─────────────── Token de session ───────────────
SESSION_SECRET = os.getenv("SESSION_SECRET", "")  # obligatoire : définir la var d'env SESSION_SECRET
SESSION_TTL_SEC = int(os.getenv("SESSION_TTL_SEC", "3600"))  # 1 h

# ─────────────── Hyperparamètres FL ───────────────
# NOTE anti-collapse (valide par ablation locale sur les 3 partitions):
#   Le collapse a F1=0.078 (modele predit toujours apt29) venait d'un
#   apprentissage trop faible par ronde, PAS des masques SecAgg.
#   Config validee : F1 passe de 0.078 a ~0.51 (6 classes predites).
#   - LEARNING_RATE=2e-3 (au lieu de 1e-3) : updates plus fortes -> sort
#     du minimum trivial "tout est apt29".
#   - LOCAL_EPOCHS=3 : conserve (1 epoch DEGRADE a 0.12, teste).
#   - NUM_ROUNDS=60 : le meilleur modele apparait vers la ronde 50.
NUM_ROUNDS = int(os.getenv("NUM_ROUNDS", "60"))
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
MIN_FIT_CLIENTS = int(os.getenv("MIN_FIT_CLIENTS", "3"))
MIN_AVAILABLE_CLIENTS = int(os.getenv("MIN_AVAILABLE_CLIENTS", "3"))
LOCAL_EPOCHS = int(os.getenv("LOCAL_EPOCHS", "3"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-3"))

# ─────────────── SecAgg+ ───────────────
SECAGG_NUM_SHARES = int(os.getenv("SECAGG_NUM_SHARES", "3"))
SECAGG_RECONSTRUCTION_THRESHOLD = int(os.getenv("SECAGG_RECONSTRUCTION_THRESHOLD", "2"))
SECAGG_MAX_WEIGHT = float(os.getenv("SECAGG_MAX_WEIGHT", "1000.0"))
SECAGG_TIMEOUT = float(os.getenv("SECAGG_TIMEOUT", "30.0"))

# ─────────────── Données / sortie ───────────────
DATA_DIR = Path(os.getenv("DATA_DIR", "/opt/pfa/data"))
OUT_DIR = Path(os.getenv("OUT_DIR", "/opt/pfa/output_phase3"))


def print_config():
    """Affiche la config au démarrage pour debug."""
    print("=" * 70)
    print("Configuration Phase 3-4 — PFA Federated Learning AD")
    print("=" * 70)
    print(f"  FL Server     : {FL_SERVER_HOST} ({FL_SERVER_IP})")
    print(f"  Auth port     : {FL_AUTH_PORT}  (TLS, RADIUS pre-auth)")
    print(f"  FL train port : {FL_TRAIN_PORT}  (mTLS, Flower gRPC + SecAgg+)")
    print(f"  RADIUS NPS    : {RADIUS_HOST}:{RADIUS_PORT}")
    print(f"  AD domain     : {AD_DOMAIN}")
    print(f"  AD group req. : {AD_GROUP}")
    print(f"  Certs dir     : {CERTS_DIR}")
    print(f"  Rondes        : {NUM_ROUNDS}  ({MIN_FIT_CLIENTS} clients min)")
    print(f"  SecAgg+       : threshold={SECAGG_RECONSTRUCTION_THRESHOLD}/{SECAGG_NUM_SHARES}")
    print("=" * 70)
