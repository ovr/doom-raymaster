# The web build's page

The web build (`AGENTS.md`, Build and run) copies `index.html` and `boot.js` beside `doom.js` and `doom.wasm`, and puts just those four files in `build/web/site`. That folder is the whole site: copy it to any static host. Nothing else belongs there, and no game data (below).

## What the server must do

The game uses WebAssembly threads, which a browser allows only on a cross-origin isolated page. Every response for the folder needs two headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Also:

- HTTPS (or `localhost`): a browser gives `SharedArrayBuffer` and WebGPU to secure contexts only.
- `doom.wasm` served as `application/wasm`, so it compiles while it downloads.
- Compression for `.wasm` and `.js` (brotli or gzip): gzip takes the 3.0 MB wasm to 0.76 MB and the 0.28 MB `doom.js` to 0.07 MB.
- `Cache-Control: no-cache` (with an `ETag` or `Last-Modified`, which static hosts send): the browser asks each time, gets a short 304 while nothing changed, and keeps the file with its compiled code. The file names carry no version, so a long `max-age` would keep visitors on an old build, and `index.html` with a new `doom.js` beside an old `doom.wasm` does not start. `no-store`, which the local server sends by default, makes every visit download and compile it all again.
- With `require-corp` the page can load nothing from another origin unless that origin allows it (`Cross-Origin-Resource-Policy` or CORS). The page loads nothing of the kind; keep analytics and fonts on the same origin or leave them out.

nginx:

```nginx
location /doom/ {
    add_header Cross-Origin-Opener-Policy same-origin always;
    add_header Cross-Origin-Embedder-Policy require-corp always;
    types { application/wasm wasm; text/javascript js; text/html html; }
    add_header Cache-Control no-cache always;
    gzip on;
    gzip_types application/wasm text/javascript;
}
```

Apache (`.htaccess`, with `mod_headers`):

```apache
Header always set Cross-Origin-Opener-Policy "same-origin"
Header always set Cross-Origin-Embedder-Policy "require-corp"
Header always set Cache-Control "no-cache"
AddType application/wasm .wasm
AddOutputFilterByType DEFLATE application/wasm text/javascript
```

GitHub Pages can't set these headers, so it can't host the page.

When a header is missing the page says so instead of starting; it also names a browser without JSPI (Chrome and Edge 137, Firefox 153, Safari 27 have it).

## The game data

None of it is on the server, and none may be put there: the IWADs are id's, not ours. A visitor chooses their own `DOOM.WAD`, `DOOM2.WAD` or a free one (Freedoom); the file stays in that browser's IndexedDB, with the config and the savegames.

## Locally

`python tools/web/serve.py build/web` serves the build at `http://127.0.0.1:8642/` with the headers and `Cache-Control: no-store`, so an edit shows at the next reload; `--cache no-cache` sends what a host should. `--iwad-dir <folder>` adds the folder's WADs under `/iwad/` for tests (`?iwad=/iwad/DOOM.WAD`; given again, the first folder that has the file serves it), `?put=<url>,<url>` writes more files beside the IWAD (a PWAD, a `-script`), and `?args=<command line>` passes options to the game. With `--captures <folder>`, `?post=1` posts the `-capture` folder and the log there when the game quits (`?post=<name>`: into a folder of that name).

## Loading

The page shows the wasm's download and compiles it while it arrives. Its log ends the start with one line: `page: doom.wasm 3.0 MB ready 0.03 s, runtime 0.05 s, renderer 0.16 s, first frame 0.18 s after the start, 0.37 s after the page opened` (Chrome, a local server, an RX 7900 XTX, everything cached). The first visit of a browser profile also compiles the WebGPU pipelines, which that browser then caches: 8.4 s in a new Edge profile on the same machine.

## What the page keeps

In the visitor's browser only: the WAD (IndexedDB `doom-iwad`), the config and the savegames (IndexedDB `/save`), the renderer, the render scale and the light's size (`localStorage`). "Forget the WAD, savegames and settings kept in this browser" under the controls removes all three. Without IndexedDB (some private windows) the page says that nothing will be kept and plays.

## Testing failures

`?test=<name>[,<name>]` stages what a visitor may meet:

- `nogpu`: no `navigator.gpu`; the page says the game needs WebGPU and does not start.
- `noadapter`: WebGPU gives no adapter (a GPU or driver the browser blocks); the same.
- `lose`: the WebGPU device is destroyed 10 s into the game; the page offers to play again.
- `nowasm`: `doom.wasm` answers 404.
- `nojspi`, `noidb`: no JSPI, no IndexedDB.
- `awake`: a hidden tab keeps playing (a tab an automation tool drives may count as hidden).

A page that is not isolated: serve the folder with `python -m http.server`, which sends no headers.
