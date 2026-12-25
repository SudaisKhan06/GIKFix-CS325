"""
Vercel Serverless Entrypoint for GIKFix.
Adapts the stdlib GIKFixRequestHandler for Vercel's Python runtime (`BaseHTTPRequestHandler`)
using `/tmp` for ephemeral SQLite storage and uploaded images.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Vercel serverless filesystem is read-only outside /tmp
if os.environ.get("VERCEL") or not os.access(os.path.join(PROJECT_ROOT, "backend"), os.W_OK):
    os.environ.setdefault("GIKFIX_DB_PATH", "/tmp/gikfix.db")
    try:
        import vision.yolo_detector as _yd
        _yd.UPLOADS_DIR = "/tmp/gikfix_uploads"
    except Exception:
        pass

from backend.db import init_db
from backend.server import GIKFixRequestHandler
from ai.nlp_router import global_router

init_db()
if not global_router.trained:
    global_router.train()


class handler(GIKFixRequestHandler):
    """Vercel Python runtime expects a BaseHTTPRequestHandler subclass named `handler`."""

    def do_GET(self):
        # Ensure DB is initialized on cold start if /tmp was cleared
        db_path = os.environ.get("GIKFIX_DB_PATH")
        if db_path and not os.path.exists(db_path):
            init_db()
        return super().do_GET()

    def do_POST(self):
        db_path = os.environ.get("GIKFIX_DB_PATH")
        if db_path and not os.path.exists(db_path):
            init_db()
        return super().do_POST()

    def do_PUT(self):
        db_path = os.environ.get("GIKFIX_DB_PATH")
        if db_path and not os.path.exists(db_path):
            init_db()
        return super().do_PUT()
