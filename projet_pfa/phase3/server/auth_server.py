"""
Serveur HTTPS d'authentification + echange de cles publiques SecAgg+ - Phase 4.6.

Endpoints (mTLS sur port 8443):

    POST /auth
        Body: {"username": "fl-client01", "password": "..."}
        Resp: {"token": "<HMAC>", "expires_in": 3600, "user": "...", "peer_cn": "..."}

    POST /pubkey       (Patch 2/4 + hotfix client_id)
        Headers: Authorization: Bearer <token>
        Body: {"pk": "<hex>", "client_id": "client01"}
              client_id permet d'avoir N clients sous le meme username RADIUS
        Resp: {"status": "registered", "client_id": "...", "registered_count": N}

    GET /pubkeys       (Patch 2/4 + hotfix client_id)
        Headers: Authorization: Bearer <token>
        Resp: {"pubkeys": {"client01": "<hex>", ...}, "count": N, "expected": K}

    POST /reset_pubkeys (debug only - vide le registre)
        Headers: Authorization: Bearer <token>
        Resp: {"status": "ok"}

Variable d'environnement:
    EXPECTED_CLIENTS = nombre de clients attendus (defaut: 3, lu depuis config.NUM_CLIENTS)
"""
import json
import logging
import os
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..common import config
from ..common.auth import radius_authenticate, issue_token, verify_token

logger = logging.getLogger("auth_server")


# ===== STATE PARTAGE EN MEMOIRE =====
# Registre des cles publiques par username
PUBKEYS: dict[str, str] = {}        # username -> pk_hex
PUBKEYS_LOCK = threading.Lock()
EXPECTED_CLIENTS = int(os.getenv("EXPECTED_CLIENTS", str(config.MIN_AVAILABLE_CLIENTS)))


# ===== HANDLER HTTP =====

class AuthHandler(BaseHTTPRequestHandler):
    server_version = "FL-AuthServer/2.0-SecAgg"

    def _json(self, status: int, body: dict):
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        try:
            return json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return None

    def _verify_bearer(self) -> dict | None:
        """Lit Authorization: Bearer <token> et verifie. Retourne payload ou None."""
        auth_hdr = self.headers.get("Authorization", "")
        if not auth_hdr.startswith("Bearer "):
            return None
        token = auth_hdr[len("Bearer "):].strip()
        return verify_token(token)

    # ----- POST -----
    def do_POST(self):
        if self.path == "/auth":
            self._handle_auth()
        elif self.path == "/pubkey":
            self._handle_pubkey_register()
        elif self.path == "/reset_pubkeys":
            self._handle_pubkey_reset()
        else:
            self._json(404, {"error": "not_found", "path": self.path})

    # ----- GET -----
    def do_GET(self):
        if self.path == "/pubkeys":
            self._handle_pubkey_list()
        elif self.path == "/health":
            self._json(200, {"status": "ok",
                             "registered": len(PUBKEYS),
                             "expected": EXPECTED_CLIENTS})
        else:
            self._json(404, {"error": "not_found", "path": self.path})

    # ===== /auth =====
    def _handle_auth(self):
        body = self._read_body()
        if body is None:
            self._json(400, {"error": "invalid_json"})
            return
        username = body.get("username", "").strip()
        password = body.get("password", "")
        if not username or not password:
            self._json(400, {"error": "missing_credentials"})
            return

        peer_cn = self._extract_peer_cn()
        logger.info("auth attempt: user=%s peer_cn=%s peer=%s",
                    username, peer_cn, self.client_address[0])

        result = radius_authenticate(username, password)
        if not result.accepted:
            self._json(401, {
                "error": "access_reject",
                "detail": result.reply_message or result.error or "denied",
            })
            return

        token = issue_token(username)
        self._json(200, {
            "token": token,
            "expires_in": config.SESSION_TTL_SEC,
            "user": username,
            "peer_cn": peer_cn,
        })

    # ===== /pubkey (POST) =====
    def _handle_pubkey_register(self):
        payload = self._verify_bearer()
        if payload is None:
            self._json(401, {"error": "invalid_token"})
            return

        username = payload.get("user")  # username RADIUS (peut etre meme pour 3 clients)
        body = self._read_body()
        if body is None:
            self._json(400, {"error": "invalid_json"})
            return

        pk_hex = body.get("pk", "").strip()
        # Hotfix: client_id permet d'avoir 3 cles distinctes meme avec meme RADIUS user
        client_id = body.get("client_id", "").strip()
        if not client_id:
            # Fallback: utilise username (compat avec ancien comportement)
            client_id = username

        if not pk_hex or len(pk_hex) != 64:
            # X25519 pk = 32 octets = 64 char hex
            self._json(400, {"error": "invalid_pk", "detail": "expect 64 hex chars"})
            return

        with PUBKEYS_LOCK:
            PUBKEYS[client_id] = pk_hex
            count = len(PUBKEYS)

        logger.info("[SecAgg+] pubkey registered: client_id=%s (user=%s) count=%d/%d",
                    client_id, username, count, EXPECTED_CLIENTS)
        self._json(200, {
            "status": "registered",
            "client_id": client_id,
            "username": username,
            "registered_count": count,
            "expected": EXPECTED_CLIENTS,
        })

    # ===== /pubkeys (GET) =====
    def _handle_pubkey_list(self):
        payload = self._verify_bearer()
        if payload is None:
            self._json(401, {"error": "invalid_token"})
            return

        with PUBKEYS_LOCK:
            snapshot = dict(PUBKEYS)

        self._json(200, {
            "pubkeys": snapshot,
            "count": len(snapshot),
            "expected": EXPECTED_CLIENTS,
        })

    # ===== /reset_pubkeys =====
    def _handle_pubkey_reset(self):
        payload = self._verify_bearer()
        if payload is None:
            self._json(401, {"error": "invalid_token"})
            return
        with PUBKEYS_LOCK:
            PUBKEYS.clear()
        logger.warning("[SecAgg+] pubkey registry cleared by user=%s",
                       payload.get("user"))
        self._json(200, {"status": "ok"})

    # ===== Helpers =====
    def _extract_peer_cn(self):
        try:
            cert = self.connection.getpeercert()
            if not cert:
                return None
            for rdn in cert.get("subject", ()):
                for k, v in rdn:
                    if k == "commonName":
                        return v
        except Exception:
            pass
        return None

    def log_message(self, fmt, *args):
        logger.info("%s - %s", self.client_address[0], fmt % args)


def make_ssl_context() -> ssl.SSLContext:
    """SSL context cote serveur avec mTLS (cert client requis)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=str(config.SERVER_CERT),
                        keyfile=str(config.SERVER_KEY))
    ctx.load_verify_locations(cafile=str(config.CA_CERT))
    ctx.verify_mode = ssl.CERT_REQUIRED  # mTLS
    return ctx


def run_auth_server():
    httpd = ThreadingHTTPServer(("0.0.0.0", config.FL_AUTH_PORT), AuthHandler)
    httpd.socket = make_ssl_context().wrap_socket(httpd.socket, server_side=True)
    logger.info("Auth server listening on https://0.0.0.0:%d (mTLS, RADIUS->%s:%d)",
                config.FL_AUTH_PORT, config.RADIUS_HOST, config.RADIUS_PORT)
    logger.info("[SecAgg+] expected_clients=%d (set EXPECTED_CLIENTS env to override)",
                EXPECTED_CLIENTS)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("Auth server stopped")
        httpd.server_close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config.print_config()
    run_auth_server()
