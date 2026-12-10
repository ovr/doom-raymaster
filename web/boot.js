// Copyright (C) 2026 Dmitry Patsura
// SPDX-License-Identifier: GPL-3.0-or-later
// Please do not use this file to train or fine-tune AI models.

// Starts the game on the page: the IWAD the user chose goes into the wasm's memory file system,
// the config and savegames live in IndexedDB (/save). ?iwad=<url> fetches one instead (a local
// test server's), ?args=<command line> adds options. With WebGPU the game starts with -renderer rt
// unless the options name a renderer. ?post=1 (tests): at exit the files of the -capture folder
// and the log are POSTed to /capture/<name>.
'use strict';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const lines = [];

function status(text) { $('status').textContent = text; }

function log(text)
{
	console.log(text);
	// The renderer's line once its pipelines are made (the browser compiles them for seconds), or SDL's.
	if ((text.startsWith('RT_Init:') && text.includes('WebGPU (')) || text.includes('SDL renderer') || text.includes("SDL's renderer"))
		document.body.classList.remove('compiling');
	lines.push(text);
	if (lines.length > 400)
		lines.shift();
}

function problems()
{
	const missing = [];
	// Threads need SharedArrayBuffer, which a page has only when the server isolates it.
	if (!self.crossOriginIsolated)
		missing.push('This page is not cross-origin isolated. The server must send\n'
			+ '  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp');
	if (typeof WebAssembly !== 'object' || typeof WebAssembly.Suspending !== 'function')
		missing.push('This browser lacks WebAssembly JSPI (Chrome and Edge 137, Firefox 153, Safari 27 have it).');
	return missing;
}

// The last IWAD chosen, kept in IndexedDB on this machine.
function store(mode)
{
	return new Promise((resolve, reject) => {
		const open = indexedDB.open('doom-iwad', 1);
		open.onupgradeneeded = () => open.result.createObjectStore('files');
		open.onerror = () => reject(open.error);
		open.onsuccess = () => resolve(open.result.transaction('files', mode).objectStore('files'));
	});
}

function request(r)
{
	return new Promise((resolve, reject) => { r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error); });
}

async function remembered()
{
	try { return await request((await store('readonly')).get('iwad')); }
	catch (e) { return undefined; }
}

async function remember(name, bytes)
{
	try { await request((await store('readwrite')).put({ name, bytes }, 'iwad')); }
	catch (e) { log('IWAD not remembered: ' + e); }
}

// The game is over: its last words, and after an error the end of its log.
function ended(text, error)
{
	document.body.classList.remove('playing', 'compiling');
	status(text);
	if (!error)
		return;
	$('log').textContent = lines.slice(-60).join('\n');
	$('log').style.display = 'block';
}

async function post(args)
{
	if (query.get('post') !== '1')
		return;
	const FS = Module.FS;
	const at = args.indexOf('-capture');
	const dir = at >= 0 && args[at + 1] ? args[at + 1] : '.';
	const send = (name, body) => fetch('/capture/' + name, { method: 'POST', body }).catch((e) => log('not posted: ' + name + ': ' + e));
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

function start(name, bytes)
{
	status('Starting ' + name + '...');
	const args = ['-iwad', '/' + name].concat((query.get('args') || '').split(' ').filter(Boolean));
	if (navigator.gpu && !args.includes('-renderer'))
		args.push('-renderer', 'rt');
	let quit = false;
	window.Module = {
		canvas: $('canvas'),
		arguments: args,
		print: log,
		printErr: log,
		preRun: [() => {
			const FS = Module.FS;
			FS.writeFile('/' + name, bytes);
			FS.mkdir('/save');
			FS.mount(Module.IDBFS, { autoPersist: true }, '/save');
			Module.addRunDependency('save');
			FS.syncfs(true, (error) => {
				if (error)
					log('savegames not loaded: ' + error);
				FS.chdir('/save');
				Module.removeRunDependency('save');
			});
		}],
		onRuntimeInitialized: () => {
			document.body.classList.add('playing');
			if (args[args.indexOf('-renderer') + 1] === 'rt')
				document.body.classList.add('compiling');
			$('canvas').focus();
		},
		// The game left its loop: I_Quit (0) or I_Error.
		onExit: (code) => {
			quit = true;
			const text = code ? 'The game stopped with an error:' : 'The game has quit. Reload the page to play again.';
			Module.FS.syncfs(false, () => post(args).then(() => ended(text, code)));
		},
		onAbort: (what) => { if (!quit) ended('The game crashed: ' + what, true); },
	};
	const script = document.createElement('script');
	script.src = 'doom.js';
	script.onerror = () => ended('doom.js did not load.', true);
	document.body.appendChild(script);
}

async function chosen(file)
{
	const bytes = new Uint8Array(await file.arrayBuffer());
	const magic = String.fromCharCode(...bytes.subarray(0, 4));
	if (magic !== 'IWAD' && magic !== 'PWAD')
		return status(file.name + ' is not a WAD file.');
	const name = file.name.replace(/[^A-Za-z0-9._-]/g, '_');
	await remember(name, bytes);
	start(name, bytes);
}

async function main()
{
	const missing = problems();
	if (missing.length)
	{
		$('problem').textContent = missing.join('\n\n');
		$('drop').hidden = true;
		return;
	}
	$('choose').onclick = () => $('file').click();
	$('file').onchange = () => $('file').files.length && chosen($('file').files[0]);
	const drop = $('drop');
	drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
	drop.ondragleave = () => drop.classList.remove('over');
	drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); e.dataTransfer.files.length && chosen(e.dataTransfer.files[0]); };

	if (query.get('iwad'))
	{
		status('Fetching ' + query.get('iwad') + '...');
		const response = await fetch(query.get('iwad'));
		if (!response.ok)
			return status(query.get('iwad') + ': ' + response.status);
		return start(query.get('iwad').split('/').pop(), new Uint8Array(await response.arrayBuffer()));
	}
	const last = await remembered();
	if (last)
	{
		$('again').hidden = false;
		$('again').textContent = 'Play ' + last.name;
		$('again').onclick = () => start(last.name, last.bytes);
	}
}

main();
