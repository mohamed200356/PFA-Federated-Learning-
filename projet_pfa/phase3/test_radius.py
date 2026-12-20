"""
Script de test indépendant — vérifie que le RADIUS répond.

Usage:
    python -m phase3.test_radius fl-client01 'PfaFL!Client01@2026'
"""
import logging
import sys

from .common.auth import radius_authenticate
from .common import config


def main():
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if len(sys.argv) < 3:
        print("Usage: python -m phase3.test_radius <username> <password>")
        sys.exit(1)
    username, password = sys.argv[1], sys.argv[2]
    print(f"Test RADIUS: user={username} → {config.RADIUS_HOST}:{config.RADIUS_PORT}")
    r = radius_authenticate(username, password)
    if r.accepted:
        print(f"✓ Access-Accept (reply={r.reply_message})")
        sys.exit(0)
    else:
        print(f"✗ Access-Reject ou erreur: {r.reply_message or r.error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
