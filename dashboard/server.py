"""
RevGuard AI - Lightweight Dashboard Server
Serves the single-page dashboard UI and provides JSON APIs for metrics and per-transaction audit histories.
"""

import os
import json
import sqlite3
import urllib.parse
from typing import Any
from http.server import HTTPServer, SimpleHTTPRequestHandler

PORT = 8000
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))

class RevGuardDashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/metrics":
            self.handle_get_metrics()
        elif path == "/api/cases":
            self.handle_get_cases()
        elif path.startswith("/api/audit/"):
            txn_id = path.split("/api/audit/")[1].strip()
            self.handle_get_audit(txn_id)
        else:
            # Serve static files from dashboard/
            super().do_GET()

    def handle_get_metrics(self):
        metrics_file = os.path.join(DATA_DIR, "evaluation_results.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._send_json(data)
        else:
            self._send_json({"error": "Evaluation results not found. Run evaluate_batch.py first."}, status=404)

    def handle_get_cases(self):
        cases_file = os.path.join(DATA_DIR, "batch_cases.json")
        if os.path.exists(cases_file):
            with open(cases_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._send_json(data)
        else:
            self._send_json({"error": "Batch cases not found."}, status=404)

    def handle_get_audit(self, txn_id: str):
        db_path = os.path.join(DATA_DIR, "batch_audit.db")
        if not os.path.exists(db_path):
            db_path = os.path.join(DATA_DIR, "audit_trail.db")

        if not os.path.exists(db_path):
            self._send_json({"error": "Audit database not found."}, status=404)
            return

        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, transaction_id, timestamp, stage, details_json, reasoning
                FROM audit_events
                WHERE transaction_id = ?
                ORDER BY id ASC
            """, (txn_id,))
            rows = cursor.fetchall()
            events = []
            for row in rows:
                events.append({
                    "id": row["id"],
                    "transaction_id": row["transaction_id"],
                    "timestamp": row["timestamp"],
                    "stage": row["stage"],
                    "details": json.loads(row["details_json"]),
                    "reasoning": row["reasoning"]
                })
            self._send_json({"transaction_id": txn_id, "events": events})

    def _send_json(self, data: Any, status: int = 200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

def start_server(port=PORT):
    server_address = ("", port)
    httpd = HTTPServer(server_address, RevGuardDashboardHandler)
    print(f"\n=======================================================")
    print(f"  RevGuard AI Dashboard Server Running on Port {port}")
    print(f"  Open in Browser: http://localhost:{port}")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
        httpd.server_close()

if __name__ == "__main__":
    start_server()
