# The web build's page

`index.html` and `boot.js` are copied beside `doom.js` and `doom.wasm` by the web build (`AGENTS.md`, Build and run). Those four files are the whole site: put them in one folder of any static host.

## What the server must do

The game uses WebAssembly threads, which a browser allows only on a cross-origin isolated page. Every response for the folder needs two headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Also:

- HTTPS (or `localhost`): a browser gives `SharedArrayBuffer` and WebGPU to secure contexts only.
- `doom.wasm` served as `application/wasm`, so it compiles while it downloads.
- Compression for `.wasm` and `.js` (brotli or gzip): gzip takes the 1.4 MB wasm to 0.45 MB.
- With `require-corp` the page can load nothing from another origin unless that origin allows it (`Cross-Origin-Resource-Policy` or CORS). The page loads nothing of the kind; keep analytics and fonts on the same origin or leave them out.

nginx:

```nginx
location /doom/ {
    add_header Cross-Origin-Opener-Policy same-origin always;
    add_header Cross-Origin-Embedder-Policy require-corp always;
    types { application/wasm wasm; text/javascript js; text/html html; }
    gzip on;
    gzip_types application/wasm text/javascript;
}
```

Apache (`.htaccess`, with `mod_headers`):

```apache
Header always set Cross-Origin-Opener-Policy "same-origin"
Header always set Cross-Origin-Embedder-Policy "require-corp"
AddType application/wasm .wasm
AddOutputFilterByType DEFLATE application/wasm text/javascript
```

GitHub Pages can't set these headers, so it can't host the page.

When a header is missing the page says so instead of starting; it also names a browser without JSPI (Chrome and Edge 137, Firefox 153, Safari 27 have it).

## The game data

None of it is on the server, and none may be put there: the IWADs are id's, not ours. A visitor chooses their own `DOOM.WAD`, `DOOM2.WAD` or a free one (Freedoom); the file stays in that browser's IndexedDB, with the config and the savegames.

## Locally

`python tools/web/serve.py build/web` serves the build at `http://127.0.0.1:8642/` with the headers. `--iwad-dir <folder>` adds the folder's WADs under `/iwad/` for tests (`?iwad=/iwad/DOOM.WAD`), and `?args=<command line>` passes options to the game.
