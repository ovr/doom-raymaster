// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Starts the game on the page: the IWAD the user chose goes into the wasm's memory file system,
// the config and savegames live in IndexedDB (/save), the options in localStorage. For tests:
// ?iwad=<url> fetches a WAD (a local server's), ?put=<url>,<url> writes more files to / beside it (a
// PWAD, a -script), ?args=<command line> adds options, ?post=1 POSTs the -capture folder and the
// log to /capture/<name> at exit (?post=<folder>: /capture/<folder>/<name>), ?test=<a,b> stages failures:
// nogpu, noadapter (no WebGPU), noidb (no IndexedDB), nojspi, nowasm, lose (the GPU device dies
// 10 s in), awake (a hidden tab keeps playing).
'use strict';

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');
const query = new URLSearchParams(location.search);
const tests = (query.get('test') || '').split(',');
const lines = [];
const marks = {};
const options = { renderer: 'path', scale: 'auto', light: 'half', graph: false };
let playing = false;	// the game was started; over: and has ended
let over = false;
let ready = false;	// the renderer is up: the config is loaded, frames are drawn
let guard = false;	// the game held the mouse: closing the tab asks first
const put = [];		// ?put's files: { name, bytes }

if (tests.includes('nogpu'))
	Object.defineProperty(navigator, 'gpu', { value: undefined });
else if (navigator.gpu && tests.includes('noadapter'))
	navigator.gpu.requestAdapter = async () => null;
if (tests.includes('nojspi'))
	WebAssembly.Suspending = undefined;
if (tests.includes('noidb'))
	Object.defineProperty(window, 'indexedDB', { value: undefined });
if (navigator.gpu && tests.includes('lose'))
{
	const request = GPUAdapter.prototype.requestDevice;
	GPUAdapter.prototype.requestDevice = async function (...a)
	{
		const device = await request.apply(this, a);
		setTimeout(() => { log('page: test: the WebGPU device is destroyed'); device.destroy(); }, 10000);
		return device;
	};
}

function status(text) { $('status').textContent = text; }

// A line over the picture for a few seconds.
function note(text)
{
	$('note').textContent = text;
	document.body.classList.add('note');
	clearTimeout(note.timer);
	note.timer = setTimeout(() => document.body.classList.remove('note'), 7000);
}

function seconds(from, to) { return ((to - from) / 1000).toFixed(2) + ' s'; }

function log(text)
{
	console.log(text);
	lines.push(text);
	if (lines.length > 400)
		lines.shift();
	// The first frame's line, once its pipelines are made (the browser compiles them for seconds).
	if (!ready && text.startsWith('RT: the shaders are ready'))
	{
		ready = true;
		marks.ready = performance.now();
		document.body.classList.remove('compiling');
		requestAnimationFrame(() => requestAnimationFrame(() => {
			const now = performance.now();
			log('page: doom.wasm ' + (marks.bytes / 1048576).toFixed(1) + ' MB ready ' + seconds(marks.start, marks.wasm)
				+ ', runtime ' + seconds(marks.start, marks.runtime) + ', renderer ' + seconds(marks.start, marks.ready)
				+ ', first frame ' + seconds(marks.start, now) + ' after the start, ' + seconds(0, now) + ' after the page opened');
		}));
	}
}

function problems()
{
	const missing = [];
	// Threads need SharedArrayBuffer, which a page has only when the server isolates it.
	if (!self.crossOriginIsolated)
		missing.push('This page is not cross-origin isolated, so the game cannot start its threads. The server must send\n'
			+ '  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n'
			+ 'over HTTPS (or from localhost).');
	if (typeof WebAssembly !== 'object' || typeof WebAssembly.Suspending !== 'function')
		missing.push('This browser lacks WebAssembly JSPI (Chrome and Edge 137, Firefox 153, Safari 27 have it).');
	if (!navigator.gpu)
		missing.push('This browser has no WebGPU, or has it turned off: the game draws with WebGPU alone.');
	return missing;
}

// WebGPU without an adapter: the browser blocks this GPU or its driver, or has none to give.
async function noAdapter()
{
	try { return !(await navigator.gpu.requestAdapter()); }
	catch (e) { return true; }
}

function loadOptions()
{
	try { Object.assign(options, JSON.parse(localStorage.getItem('doom-options') || '{}')); }
	catch (e) { }
	$('renderer').value = options.renderer;
	$('scale').value = options.scale;
	$('light').value = options.light;
	$('graph').checked = !!options.graph;
	if (!$('renderer').value)
		$('renderer').value = 'path';
	if (!$('scale').value)
		$('scale').value = 'auto';
	if (!$('light').value)
		$('light').value = 'half';
}

function saveOptions()
{
	options.renderer = $('renderer').value;
	options.scale = $('scale').value;
	options.light = $('light').value;
	try { localStorage.setItem('doom-options', JSON.stringify(options)); }
	catch (e) { }
	$('restart').hidden = !playing;
}

// The frame graph: I_WebFrame gives each frame's end of work and the end of its wait.
const GRAPH = 240;
const graph = { whole: new Float32Array(GRAPH), work: new Float32Array(GRAPH), at: 0, last: 0, drawn: 0 };

function frameTimed(begun, waited)
{
	// A wait while the tab was hidden is no frame.
	if (graph.last && begun)
	{
		graph.whole[graph.at] = waited - graph.last;
		graph.work[graph.at] = begun - graph.last;
		graph.at = (graph.at + 1) % GRAPH;
	}
	graph.last = begun ? waited : 0;
	if (options.graph && waited - graph.drawn >= 50)
		drawGraph(waited);
}

// A column a frame, the newest right: the frame's time dim, the game's own work in it bright.
function drawGraph(now)
{
	graph.drawn = now;
	const target = $('graphed');
	const ratio = Math.max(1, Math.round(devicePixelRatio));
	const height = 60 * ratio;
	if (target.width !== GRAPH * ratio)
	{
		target.width = GRAPH * ratio;
		target.height = height;
	}
	const top = 1000 / 30;
	const c = target.getContext('2d');
	c.clearRect(0, 0, target.width, height);
	let sum = 0, count = 0, worst = 0, work = 0;
	for (let i = 0; i < GRAPH; i++)
	{
		const at = (graph.at + i) % GRAPH;
		const whole = graph.whole[at];
		if (!whole)
			continue;
		sum += whole;
		work += graph.work[at];
		worst = Math.max(worst, whole);
		count++;
		const tall = Math.max(1, Math.round(Math.min(1, whole / top) * height));
		c.fillStyle = whole > top ? '#c8452c' : '#5a564e';
		c.fillRect(i * ratio, height - tall, ratio, tall);
		const busy = Math.round(Math.min(1, graph.work[at] / top) * height);
		c.fillStyle = '#e0a23c';
		c.fillRect(i * ratio, height - busy, ratio, busy);
	}
	// 60 frames a second.
	c.fillStyle = '#d8d4cc66';
	c.fillRect(0, height - Math.round(height / 2), target.width, 1);
	if (count)
		$('rate').textContent = (1000 * count / sum).toFixed(0) + ' fps  ' + (sum / count).toFixed(1) + ' ms, the game '
			+ (work / count).toFixed(1) + ', worst ' + worst.toFixed(1);
}

function showGraph(on)
{
	options.graph = on;
	$('graph').checked = on;
	$('fps').hidden = !on || !playing || over;
	try { localStorage.setItem('doom-options', JSON.stringify(options)); }
	catch (e) { }
}

// The options as the game's arguments; what ?args names itself wins.
function commandLine(name)
{
	const args = ['-iwad', '/' + name].concat((query.get('args') || '').split(' ').filter(Boolean));
	if (!args.includes('-rtlight'))
		args.push('-rtlight', $('renderer').value === 'classic' ? 'classic' : 'path');
	if ($('scale').value !== 'auto' && !args.includes('-rtscale') && !args.includes('-rtsize'))
		args.push('-rtscale', $('scale').value);
	if ($('light').value === 'half' && !args.includes('-rtdenoise'))
		args.push('-rtdenoise', 'half');
	return args;
}

// The last IWAD chosen, kept in IndexedDB on this machine.
function store(mode, work)
{
	return new Promise((resolve, reject) => {
		if (!window.indexedDB)
			return reject(new Error('no IndexedDB'));
		const open = indexedDB.open('doom-iwad', 1);
		open.onupgradeneeded = () => open.result.createObjectStore('files');
		open.onerror = () => reject(open.error);
		open.onsuccess = () => {
			const db = open.result;
			const transaction = db.transaction('files', mode);
			const r = work(transaction.objectStore('files'));
			transaction.oncomplete = () => { db.close(); resolve(r.result); };
			transaction.onerror = transaction.onabort = () => { db.close(); reject(transaction.error); };
		};
	});
}

async function remembered()
{
	try { return await store('readonly', (files) => files.get('iwad')); }
	catch (e) { return e; }
}

async function remember(name, bytes)
{
	try { await store('readwrite', (files) => files.put({ name, bytes }, 'iwad')); }
	catch (e) { log('page: the WAD is not remembered: ' + (e && e.message)); }
}

async function forget()
{
	$('sure').hidden = true;
	$('forget').hidden = false;
	for (const name of ['doom-iwad', '/save'])
		if (window.indexedDB)
			await new Promise((resolve) => {
				const r = indexedDB.deleteDatabase(name);
				r.onsuccess = r.onerror = r.onblocked = resolve;
			});
	try { localStorage.removeItem('doom-options'); }
	catch (e) { }
	options.renderer = 'path';
	options.scale = 'auto';
	options.light = 'half';
	options.graph = false;
	loadOptions();
	$('again').hidden = true;
	$('choose').textContent = 'Choose a WAD file';
	$('choose').className = '';
	status('Forgotten: nothing of the game is kept in this browser now.');
}

// Reloads into the game: a module can start once a page.
function restart()
{
	saveOptions();
	saveConfig();
	guard = false;
	try { sessionStorage.setItem('doom-autostart', '1'); }
	catch (e) { }
	// /save reaches IndexedDB some time after a write: default.cfg must be there first.
	if (!playing || over || !ready || !Module.FS)
		return location.reload();
	try { Module.FS.syncfs(false, () => location.reload()); }
	catch (e) { location.reload(); }
}

// default.cfg is otherwise written at quit only, which a closed tab never reaches.
function saveConfig()
{
	if (!playing || over || !ready || !Module._M_SaveDefaults)
		return;
	try { Module._M_SaveDefaults(); }
	catch (e) { }
}

// The game is over: its last words, and after an error the cause and the end of its log.
function ended(text, error)
{
	const all = lines.join('\n');
	const rt = playing && /RT crash|renderer stopped|renderer can't start|RT WebGPU/.test(all);
	const said = lines.filter((line) => line.startsWith('Error: ')).pop();
	over = true;
	guard = false;
	if (document.pointerLockElement)
		document.exitPointerLock();
	if (document.fullscreenElement)
		document.exitFullscreen().catch(() => { });
	document.body.classList.remove('playing', 'compiling', 'panel', 'held', 'note');
	document.body.classList.add('over');
	$('fps').hidden = true;
	for (const element of document.querySelectorAll('.before'))
		element.hidden = true;
	$('progress').hidden = true;
	$('ended').hidden = false;
	$('restart').hidden = true;
	if (error && /device was lost/.test(all))
		text = 'The graphics device was lost: its driver restarted, or the GPU went away. The savegames are kept; play again to go on.';
	else if (error && rt)
		text = 'The WebGPU renderer stopped. Play again; the log below says what happened.';
	else if (error && said && text.endsWith(':'))
		text += ' ' + said.slice(7);
	status(text);
	if (!error)
		return;
	$('log').textContent = lines.slice(-60).join('\n');
	$('log').hidden = false;
	$('log').scrollTop = $('log').scrollHeight;
}

async function post(args)
{
	const folder = query.get('post');
	if (!folder || !/^[A-Za-z0-9._-]+$/.test(folder))
		return;
	const FS = Module.FS;
	const at = args.indexOf('-capture');
	const dir = at >= 0 && args[at + 1] ? args[at + 1] : '.';
	const to = '/capture/' + (folder === '1' ? '' : folder + '/');
	const send = (name, body) => fetch(to + name, { method: 'POST', body }).catch((e) => log('not posted: ' + name + ': ' + e));
	try
	{
		for (const name of FS.readdir(dir))
			if (FS.isFile(FS.stat(dir + '/' + name).mode))
				await send(name, FS.readFile(dir + '/' + name));
	}
	catch (e) { log('captures not posted: ' + e); }
	await send('log.txt', lines.join('\n') + '\n');
	document.title = 'posted';
}

// doom.wasm compiles as it arrives when the server says application/wasm; a clone of the
// response counts the bytes, so the browser can still keep the compiled code in its cache.
function instantiate(imports, done)
{
	(async () => {
		const response = await fetch(tests.includes('nowasm') ? 'missing.wasm' : 'doom.wasm');
		if (!response.ok)
			throw new Error('the server answered ' + response.status);
		const total = response.headers.get('Content-Encoding') ? 0 : +response.headers.get('Content-Length');
		const type = response.headers.get('Content-Type') || '';
		const counted = response.clone().body.getReader();
		const count = (async () => {
			marks.bytes = 0;
			for (let chunk = await counted.read(); !chunk.done; chunk = await counted.read())
			{
				marks.bytes += chunk.value.length;
				$('progress').hidden = false;
				$('progress').max = total || marks.bytes * 2;
				$('progress').value = marks.bytes;
				status('Loading the game: ' + (marks.bytes / 1048576).toFixed(1) + (total ? ' of ' + (total / 1048576).toFixed(1) : '') + ' MB');
			}
		})();
		let result;
		if (type.startsWith('application/wasm'))
			result = await WebAssembly.instantiateStreaming(response, imports);
		else
		{
			log('page: doom.wasm is served as "' + type + '", not application/wasm: it compiles only after the download');
			result = await WebAssembly.instantiate(await response.arrayBuffer(), imports);
		}
		await count;
		marks.wasm = performance.now();
		$('progress').hidden = true;
		status('Starting the game...');
		done(result.instance, result.module);
	})().catch((e) => ended('The game did not load (doom.wasm): ' + e.message + '. Check the connection and reload the page.', true));
	return {};
}

function start(name, bytes)
{
	if (playing)
		return;
	playing = true;
	marks.start = performance.now();
	for (const element of document.querySelectorAll('.before'))
		element.hidden = true;
	$('options').hidden = true;
	$('storage').hidden = true;
	status('Loading the game...');
	saveOptions();
	$('restart').hidden = true;
	const args = commandLine(name);
	let quit = false;
	window.Module = {
		canvas,
		arguments: args,
		print: log,
		printErr: log,
		runHidden: tests.includes('awake'),
		instantiateWasm: instantiate,
		pageFullscreen: fullscreen,
		frameTimed,
		preRun: [() => {
			const FS = Module.FS;
			FS.writeFile('/' + name, bytes);
			for (const file of put)
				FS.writeFile('/' + file.name, file.bytes);
			FS.mkdir('/save');
			if (!window.indexedDB)
				return FS.chdir('/save');
			FS.mount(Module.IDBFS, { autoPersist: true }, '/save');
			Module.addRunDependency('save');
			FS.syncfs(true, (error) => {
				if (error)
				{
					log('page: savegames not loaded: ' + error);
					note('This browser gives the page no storage: savegames will not be kept.');
				}
				FS.chdir('/save');
				Module.removeRunDependency('save');
			});
		}],
		onRuntimeInitialized: () => {
			marks.runtime = performance.now();
			fit([{}]);
			status('');
			$('options').hidden = false;
			document.body.classList.add('playing');
			showGraph(options.graph);
			document.body.classList.add('compiling');
			canvas.focus();
		},
		// The game left its loop: I_Quit (0) or I_Error.
		onExit: (code) => {
			quit = true;
			const text = code ? 'The game stopped with an error:' : 'The game has quit.';
			over = true;
			Module.FS.syncfs(false, () => post(args).then(() => ended(text, code)));
		},
		onAbort: (what) => { if (!quit) ended('The game crashed: ' + what, true); },
	};
	const script = document.createElement('script');
	script.src = 'doom.js';
	script.onerror = () => ended('The game did not load (doom.js). Check the connection and reload the page.', true);
	document.body.appendChild(script);
}

// A game's own WAD has the palette and a first map, whatever its header says (the BFG Edition's
// IWADs say PWAD). Returns what is wrong with the file, or nothing.
function wrongWad(name, bytes)
{
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const magic = bytes.length >= 12 ? String.fromCharCode(...bytes.subarray(0, 4)) : '';
	if (magic !== 'IWAD' && magic !== 'PWAD')
		return name + ' is not a WAD file.';
	const count = view.getInt32(4, true), at = view.getInt32(8, true);
	if (count <= 0 || at < 12 || at + count * 16 > bytes.length)
		return name + ' is damaged or cut short: its directory lies past the end of the file.';
	const names = new Set();
	for (let i = 0; i < count; i++)
		names.add(String.fromCharCode(...bytes.subarray(at + i * 16 + 8, at + i * 16 + 16)).replace(/\0.*$/, '').toUpperCase());
	if (!names.has('PLAYPAL') || !(names.has('E1M1') || names.has('MAP01')))
		return name + ' is an add-on WAD (levels or graphics for a game), not a game\'s own: choose DOOM.WAD, DOOM2.WAD or Freedoom\'s freedoom1.wad or freedoom2.wad.';
}

async function chosen(file)
{
	if (playing)
		return;
	if (file.size > 256 * 1048576)
		return status(file.name + ' is ' + Math.round(file.size / 1048576) + ' MB: too large for a game\'s WAD.');
	status('Reading ' + file.name + '...');
	let bytes;
	try { bytes = new Uint8Array(await file.arrayBuffer()); }
	catch (e) { return status(file.name + ' could not be read: ' + e.message); }
	const name = file.name.replace(/[^A-Za-z0-9._-]/g, '_');
	const wrong = wrongWad(file.name, bytes);
	if (wrong)
		return status(wrong);
	await remember(name, bytes);
	start(name, bytes);
}

function held() { return document.pointerLockElement === canvas; }

// The page alone asks for the lock (SDL's relative mode stays off): raw counts where the
// browser has them, as SDL takes natively, else the system's.
function hold()
{
	if (!playing || over || held() || hold.asked || Module.arguments.includes('-nomouse'))
		return;
	hold.asked = true;
	const done = () => { hold.asked = false; };
	Promise.resolve(canvas.requestPointerLock({ unadjustedMovement: true })).then(done, (e) => {
		if (e.name !== 'NotSupportedError')
			return done();
		Promise.resolve(canvas.requestPointerLock()).then(done, done);
	});
}

// The document, not the canvas, so the panel shows in fullscreen too. There the keyboard is
// locked where the browser can: Esc opens the menu and Ctrl+W no longer closes the tab.
function fullscreen()
{
	if (document.fullscreenElement)
		return document.exitFullscreen().catch(() => { });
	document.documentElement.requestFullscreen({ navigationUI: 'hide' }).then(() => {
		if (navigator.keyboard && navigator.keyboard.lock)
			navigator.keyboard.lock().catch(() => { });
	}, (e) => note('The browser refused fullscreen: ' + e.message));
}

function panel(open)
{
	if (!playing || over)
		return;
	document.body.classList.toggle('panel', open);
	if (open && held())
		document.exitPointerLock();
	if (!open)
		canvas.focus();
}

function audio(run)
{
	const context = window.Module && Module.SDL3 && Module.SDL3.audioContext;
	if (!context || over)
		return;
	if (run && context.state === 'suspended' && !document.hidden)
		context.resume().catch(() => { });
	if (!run && context.state === 'running')
		context.suspend().catch(() => { });
}

// The canvas' size in device pixels, exactly: SDL keeps a window's CSS size as integers and
// multiplies, which misses by a pixel on a zoomed page or a fractional scale, and blurs.
function fit(entries)
{
	const box = entries[entries.length - 1].devicePixelContentBoxSize;
	if (box && box[0].inlineSize && box[0].blockSize)
		fit.size = [box[0].inlineSize, box[0].blockSize];
	if (fit.size && playing && !over && Module._I_WebResize)
		Module._I_WebResize(fit.size[0], fit.size[1]);
}

// A resize event when the pixel ratio alone changes (another monitor): SDL sizes the canvas on it.
function watchPixelRatio()
{
	matchMedia('(resolution: ' + devicePixelRatio + 'dppx)').addEventListener('change', () => {
		window.dispatchEvent(new Event('resize'));
		watchPixelRatio();
	}, { once: true });
}

function listen()
{
	$('choose').onclick = () => $('file').click();
	$('file').onchange = () => $('file').files.length && chosen($('file').files[0]);
	// A file dropped anywhere: beside the box the browser would open it in place of the page.
	const drop = $('drop');
	window.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.toggle('over', !playing); });
	window.addEventListener('dragleave', () => drop.classList.remove('over'));
	window.addEventListener('drop', (e) => {
		e.preventDefault();
		drop.classList.remove('over');
		const files = Array.from(e.dataTransfer.files);
		if (files.length)
			chosen(files.find((file) => /\.wad$/i.test(file.name)) || files[0]);
	});

	$('renderer').onchange = $('scale').onchange = $('light').onchange = saveOptions;
	$('graph').onchange = () => showGraph($('graph').checked);
	$('restart').onclick = $('reload').onclick = restart;
	$('fullscreen').onclick = () => { fullscreen(); panel(false); };
	$('open').onclick = () => panel(true);
	$('close').onclick = () => panel(false);
	$('forget').onclick = () => { $('forget').hidden = true; $('sure').hidden = false; };
	$('no').onclick = () => { $('forget').hidden = false; $('sure').hidden = true; };
	$('yes').onclick = forget;

	canvas.addEventListener('mousedown', () => { panel(false); hold(); });
	canvas.addEventListener('contextmenu', (e) => e.preventDefault());
	document.addEventListener('pointerlockchange', () => {
		document.body.classList.toggle('held', held());
		guard = guard || (held() && !query.get('iwad'));
	});
	document.addEventListener('fullscreenchange', () => {
		$('fullscreen').textContent = document.fullscreenElement ? 'Leave fullscreen' : 'Fullscreen';
		if (!document.fullscreenElement && navigator.keyboard && navigator.keyboard.unlock)
			navigator.keyboard.unlock();
	});
	// ` opens the panel; SDL's listeners on the window (later, bubbling) take every other key.
	for (const type of ['keydown', 'keyup'])
	{
		window.addEventListener(type, (e) => {
			audio(true);
			if (!playing || over || e.code !== 'Backquote')
				return;
			e.preventDefault();
			e.stopImmediatePropagation();
			if (type !== 'keydown' || e.repeat)
				return;
			if (e.shiftKey)
				showGraph(!options.graph);
			else
				panel(!document.body.classList.contains('panel'));
		}, true);
		// Keys in the panel are the panel's, not the game's.
		$('page').addEventListener(type, (e) => { if (playing && !over) e.stopPropagation(); });
	}
	window.addEventListener('pointerdown', () => audio(true), true);
	// Hidden, the game waits (I_WebFrame) and so does its sound; the config is safe if the tab closes.
	document.addEventListener('visibilitychange', () => {
		if (window.Module && Module.runHidden)
			return;
		audio(!document.hidden);
		if (document.hidden)
			saveConfig();
	});
	// Ctrl+W, fire and forward, closes a tab: the browser asks first once the game was played.
	window.addEventListener('beforeunload', (e) => { if (guard && playing && !over) e.preventDefault(); });
	try { new ResizeObserver(fit).observe(canvas, { box: 'device-pixel-content-box' }); }
	catch (e) { }
	watchPixelRatio();
}

async function main()
{
	loadOptions();
	listen();
	const missing = problems();
	if (!missing.length && await noAdapter())
		missing.push('WebGPU gave the page no GPU: the browser may block this GPU or its driver. '
			+ 'The game draws with WebGPU alone.');
	if (missing.length)
	{
		$('problem').hidden = false;
		$('problem').textContent = missing.join('\n\n');
		for (const element of document.querySelectorAll('.before'))
			element.hidden = true;
		$('options').hidden = true;
		return;
	}
	let autostart = false;
	try
	{
		autostart = sessionStorage.getItem('doom-autostart') === '1';
		sessionStorage.removeItem('doom-autostart');
	}
	catch (e) { }

	if (query.get('iwad'))
	{
		status('Fetching ' + query.get('iwad') + '...');
		const response = await fetch(query.get('iwad'));
		if (!response.ok)
			return status(query.get('iwad') + ': ' + response.status);
		for (const url of (query.get('put') || '').split(',').filter(Boolean))
		{
			const file = await fetch(url);
			if (!file.ok)
				return status(url + ': ' + file.status);
			put.push({ name: url.split('/').pop(), bytes: new Uint8Array(await file.arrayBuffer()) });
		}
		return start(query.get('iwad').split('/').pop(), new Uint8Array(await response.arrayBuffer()));
	}
	const last = await remembered();
	if (last instanceof Error || !window.indexedDB)
	{
		$('storage').hidden = false;
		$('storage').textContent += 'This browser gives the page no storage (a private window?): the WAD and the savegames will not be kept.';
	}
	else if (last)
	{
		if (autostart)
			return start(last.name, last.bytes);
		$('again').hidden = false;
		$('again').textContent = 'Play ' + last.name;
		$('again').onclick = () => start(last.name, last.bytes);
		$('choose').textContent = 'Choose another WAD';
		$('choose').className = 'plain';
	}
}

main();
