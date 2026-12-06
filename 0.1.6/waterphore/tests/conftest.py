import functools
import http.server
import json
import threading
import urllib.parse

import pytest

from synth import write_dataset


@pytest.fixture(scope="session")
def served(tmp_path_factory):
    """Local HTTP server that mimics the ISDA download endpoint."""
    root = tmp_path_factory.mktemp("isda_files")
    ids, csv_text = write_dataset(root)
    hits = []

    records = [{"PDB ID": i, "Organism": ["Severe acute respiratory syndrome coronavirus 2"] if k % 4 else ["Homo sapiens"],
                "method": "X-RAY DIFFRACTION" if k % 5 else "ELECTRON MICROSCOPY",
                "Resolution": [1.27, 1.8, 2.4, "N/A", None][k % 5],
                "Ligand": [["No ligand"], ["DMS", "GOL"], ["N3"], None, "ZN, DMS", []][k % 6]} for k, i in enumerate(ids)]
    searches = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path.startswith("/isda/api/search/"):
                q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).items()}
                searches.append(q)
                per, page = int(q["per_page"]), int(q["page_num"])
                body = json.dumps({"data": records[(page - 1) * per: page * per],
                                   "max_pages": -(-len(records) // per)}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            super().do_GET()

        def log_message(self, *a):
            pass

    handler = functools.partial(Handler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    yield {"template": f"http://127.0.0.1:{port}/download.{{pdb_id}}.{{ext}}",
           "root": root, "ids": ids, "csv": csv_text, "hits": hits, "port": port,
           "search_url": f"http://127.0.0.1:{port}/isda/api/search/", "searches": searches, "records": records}
    srv.shutdown()


@pytest.fixture(autouse=True)
def _no_ccd(monkeypatch):
    # keep tests offline: never contact the Chemical Component Dictionary
    import waterphore.ensemble as ens
    monkeypatch.setattr(ens, "CCD_URL_TEMPLATE", "")
