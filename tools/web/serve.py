# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
"""A local server for the web build: the page cross-origin isolated, as wasm threads need.

    python tools/web/serve.py build/web [--port 8642] [--iwad-dir DIR] [--captures DIR] [--cache VALUE]

--iwad-dir serves DIR's files under /iwad/ (index.html?iwad=/iwad/DOOM.WAD: a test without the
file picker; the IWADs are not ours to put on a public server). --captures takes POST
/capture/<name> bodies into DIR, for frames a test page reads back. Responses say Cache-Control:
no-store, so an edit shows at the next reload; --cache no-cache sends what a host should (the
browser asks again each time and keeps the file, and its compiled code, while it is unchanged).
"""
import argparse
import http.server
import os
import re


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", self.server.cache)
        super().end_headers()

    def translate_path(self, path):
        if self.server.iwads and path.startswith("/iwad/"):
            return os.path.join(self.server.iwads, os.path.basename(path.split("?")[0]))
        return super().translate_path(path)

    def do_POST(self):
        name = os.path.basename(self.path)
        if not self.server.captures or not self.path.startswith("/capture/") or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            return self.send_error(404)
        os.makedirs(self.server.captures, exist_ok=True)
        with open(os.path.join(self.server.captures, name), "wb") as f:
            f.write(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        self.send_response(204)
        self.end_headers()

    def log_message(self, format, *args):
        if self.server.verbose:
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root")
    parser.add_argument("--port", type=int, default=8642)
    parser.add_argument("--iwad-dir")
    parser.add_argument("--captures")
    parser.add_argument("--cache", default="no-store", help="the Cache-Control of every response")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    handler = lambda *a, **k: Handler(*a, directory=args.root, **k)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    server.iwads, server.captures, server.verbose = args.iwad_dir, args.captures, args.verbose
    server.cache = args.cache
    print(f"http://127.0.0.1:{args.port}/ serves {args.root}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
