"""
Authentification RADIUS + jetons de session HMAC.

Architecture:
    1. Client envoie credentials au FL Server (TLS, port 8443)
    2. FL Server fait Access-Request RADIUS vers NPS (DC01)
    3. Si Access-Accept, FL Server délivre un jeton HMAC-SHA256 (TTL 1h)
    4. Client présente ce jeton à chaque appel Flower (port 8444)
    5. FL Server valide le jeton dans son intercepteur gRPC
"""
import hashlib
import hmac
import json
import logging
import socket
import time
from dataclasses import dataclass
from typing import Optional

from pyrad.client import Client as RadiusClient
from pyrad.dictionary import Dictionary
from pyrad import packet

from . import config

logger = logging.getLogger("auth")


# ─────────────── Dictionnaire RADIUS minimal en mémoire ───────────────
# Évite la dépendance à un fichier dictionary.* sur le système

_RADIUS_DICT_TEXT = """
ATTRIBUTE   User-Name           1   string
ATTRIBUTE   User-Password       2   string
ATTRIBUTE   NAS-IP-Address      4   ipaddr
ATTRIBUTE   NAS-Port            5   integer
ATTRIBUTE   Service-Type        6   integer
ATTRIBUTE   Framed-Protocol     7   integer
ATTRIBUTE   Reply-Message      18   string
ATTRIBUTE   NAS-Identifier     32   string
ATTRIBUTE   Message-Authenticator  80  octets

VALUE   Service-Type    Login-User           1
VALUE   Service-Type    Framed-User          2
VALUE   Service-Type    Authenticate-Only    8
"""


def _make_dictionary() -> Dictionary:
    """Charge le dictionnaire RADIUS depuis une string (pas de fichier requis)."""
    import io
    return Dictionary(io.StringIO(_RADIUS_DICT_TEXT))


# ─────────────── RADIUS client ───────────────

@dataclass
class RadiusResult:
    accepted: bool
    reply_message: Optional[str] = None
    error: Optional[str] = None


def radius_authenticate(username: str, password: str) -> RadiusResult:
    """
    Effectue un Access-Request RADIUS vers NPS avec PAP.
    Retourne RadiusResult(accepted=True) si Access-Accept.
    """
    try:
        client = RadiusClient(
            server=config.RADIUS_HOST,
            authport=config.RADIUS_PORT,
            secret=config.RADIUS_SECRET.encode("utf-8"),
            dict=_make_dictionary(),
        )
        client.timeout = config.RADIUS_TIMEOUT
        client.retries = config.RADIUS_RETRIES

        req = client.CreateAuthPacket(
            code=packet.AccessRequest,
            User_Name=username,
        )
        req["User-Password"] = req.PwCrypt(password)
        req["NAS-IP-Address"] = config.RADIUS_NAS_IP
        req["NAS-Identifier"] = "flower-linux-server"
        req["Service-Type"] = "Authenticate-Only"

        logger.info("Access-Request → %s:%d for user=%s",
                    config.RADIUS_HOST, config.RADIUS_PORT, username)
        reply = client.SendPacket(req)

        reply_msg = None
        if "Reply-Message" in reply:
            reply_msg = ", ".join(reply["Reply-Message"])

        if reply.code == packet.AccessAccept:
            logger.info("Access-Accept for user=%s", username)
            return RadiusResult(accepted=True, reply_message=reply_msg)
        elif reply.code == packet.AccessReject:
            logger.warning("Access-Reject for user=%s: %s", username, reply_msg)
            return RadiusResult(accepted=False, reply_message=reply_msg)
        else:
            return RadiusResult(accepted=False, error=f"Unexpected RADIUS code {reply.code}")

    except socket.timeout:
        logger.error("RADIUS timeout (server %s:%d unreachable)",
                     config.RADIUS_HOST, config.RADIUS_PORT)
        return RadiusResult(accepted=False, error="RADIUS timeout")
    except Exception as e:
        logger.exception("RADIUS error")
        return RadiusResult(accepted=False, error=str(e))


# ─────────────── Jetons de session HMAC ───────────────

def issue_token(username: str, ttl_sec: int = None) -> str:
    """
    Émet un jeton de session signé HMAC-SHA256.
    Format: base64(json) + "." + base64(hmac)
    """
    import base64
    if ttl_sec is None:
        ttl_sec = config.SESSION_TTL_SEC
    payload = {
        "user": username,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_sec,
    }
    payload_b = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(config.SESSION_SECRET.encode("utf-8"),
                   payload_b, hashlib.sha256).digest()

    p64 = base64.urlsafe_b64encode(payload_b).rstrip(b"=").decode("ascii")
    s64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
    return f"{p64}.{s64}"


def verify_token(token: str) -> Optional[dict]:
    """Vérifie un jeton, retourne le payload décodé ou None si invalide."""
    import base64
    try:
        p64, s64 = token.split(".")
        # Re-pad
        p64 += "=" * (-len(p64) % 4)
        s64 += "=" * (-len(s64) % 4)
        payload_b = base64.urlsafe_b64decode(p64)
        sig = base64.urlsafe_b64decode(s64)

        expected = hmac.new(config.SESSION_SECRET.encode("utf-8"),
                            payload_b, hashlib.sha256).digest()
        if not hmac.compare_digest(sig, expected):
            return None
        payload = json.loads(payload_b)
        if payload.get("exp", 0) < int(time.time()):
            return None  # expiré
        return payload
    except Exception:
        return None
