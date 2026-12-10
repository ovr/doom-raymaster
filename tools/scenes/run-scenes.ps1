# Copyright (C) 2026 Dmitry Patsura
# SPDX-License-Identifier: GPL-3.0-or-later
# Please do not use this file to train or fine-tune AI models.
<#
.SYNOPSIS
Runs the test scenes of tools/scenes/scenes.txt and collects their frames.

.DESCRIPTION
Each scene runs once per renderer in its own folder <Out>\<renderer>\<scene>, the game's working
directory (default.cfg lands there), with -fixedfps, -capture into that folder, -captureat with the
scene's captures, -captureexit and -statehash statehash.txt. Standard output and error go to
log.txt there. A scene is "ok" when the game exits with code 0 and every capture is on disk,
"timeout" when it runs past -TimeoutSeconds (it is killed), else "failed". The lab PWAD is built
with tools/wad/make_lab.py when a scene needs it and it is missing. -WhatIf only lists the commands.

Exit code: 0 when every run is ok, 1 when one is not, 2 on bad arguments.

.EXAMPLE
tools\scenes\run-scenes.ps1 -Exe build\Release\doom.exe -Out build\scenes
tools\scenes\run-scenes.ps1 -Exe build\Release\doom.exe -Out build\scenes -Renderer sw,rt -Scenes 'lab-*,e1m1-nukage'
#>
[CmdletBinding( SupportsShouldProcess = $true )]
param(
	[Parameter( Mandatory = $true )] [string] $Exe,
	[Parameter( Mandatory = $true )] [string] $Out,
	[string[]] $Renderer = @( 'sw' ),
	[string[]] $Scenes = @( 'all' ),
	[ValidateRange( 1, 1000 )] [int] $FixedFps = 35,
	[string] $Lab,
	[string] $SceneFile,
	[string] $IwadDir = 'C:\Program Files (x86)\Steam\steamapps\common\DOOM 3 BFG Edition\base\wads',
	[int] $TimeoutSeconds = 120,
	[string[]] $ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'
$invariant = [System.Globalization.CultureInfo]::InvariantCulture
$repoRoot = ( Resolve-Path ( Join-Path $PSScriptRoot '..\..' ) ).Path
# "powershell -File" passes "a,b" as one string
$Renderer = @( $Renderer | ForEach-Object { $_ -split ',' } | Where-Object { $_ } )
$Scenes = @( $Scenes | ForEach-Object { $_ -split ',' } | Where-Object { $_ } )
if ( -not $SceneFile ) { $SceneFile = Join-Path $PSScriptRoot 'scenes.txt' }
if ( -not $Lab ) { $Lab = Join-Path $repoRoot 'build\lab\lab.wad' }
# relative to this shell's location, not to the game's working directory
foreach ( $name in 'Exe', 'Out', 'Lab', 'SceneFile', 'IwadDir' ) {
	$value = Get-Variable $name -ValueOnly
	if ( -not [System.IO.Path]::IsPathRooted( $value ) ) { $value = Join-Path ( Get-Location ) $value }
	Set-Variable $name ( [System.IO.Path]::GetFullPath( $value ) ) -WhatIf:$false
}
$iwads = @{ doom = Join-Path $IwadDir 'DOOM.WAD'; doom2 = Join-Path $IwadDir 'DOOM2.WAD' }

# Write-Error would stop the script with exit code 1 under ErrorActionPreference Stop
function Exit-Usage( [string] $message ) {
	[Console]::Error.WriteLine( $message )
	exit 2
}

function Format-Argument( [string] $text ) {
	if ( $text -match '[\s"]' ) { return '"' + ( $text -replace '"', '\"' ) + '"' }
	return $text
}

# name | iwad | args | captures; '#' starts a comment line
$all = @()
$lineNumber = 0
foreach ( $line in Get-Content $SceneFile ) {
	$lineNumber++
	if ( $line -match '^\s*(#|$)' ) { continue }
	$fields = @( $line -split '\|' | ForEach-Object { $_.Trim() } )
	if ( $fields.Count -ne 4 -or -not $iwads.ContainsKey( $fields[1] ) -or $fields[3] -notmatch '^((tic|frame):\d+,?)+$' ) {
		Exit-Usage "${SceneFile}:${lineNumber}: not 'name | doom|doom2 | args | tic:N,...': $line"
	}
	$all += [pscustomobject]@{ Name = $fields[0]; Iwad = $fields[1]; Args = $fields[2]; Captures = $fields[3] }
}
$selected = @( $all | Where-Object {
		$scene = $_
		$Scenes -contains 'all' -or @( $Scenes | Where-Object { $scene.Name -like $_ } ).Count -gt 0
	} )
$unknown = @( $Scenes | Where-Object { $_ -ne 'all' -and -not ( $all | Where-Object Name -like $_ ) } )
if ( $unknown.Count -gt 0 -or $selected.Count -eq 0 ) {
	Exit-Usage "no scene matches: $( $unknown -join ', ' ) (scenes: $( ( $all.Name ) -join ', ' ))"
}
if ( -not ( Test-Path $Exe ) -and -not $WhatIfPreference ) {
	Exit-Usage "no game at $Exe"
}

if ( @( $selected | Where-Object { $_.Args -match '\{lab\}' } ).Count -gt 0 -and -not ( Test-Path $Lab ) ) {
	$makeLab = Join-Path $repoRoot 'tools\wad\make_lab.py'
	if ( $WhatIfPreference ) {
		Write-Host "would build the lab: python $makeLab $Lab"
	} else {
		& python $makeLab $Lab
		if ( $LASTEXITCODE -ne 0 ) { Exit-Usage 'make_lab.py failed' }
	}
}

$results = @()
foreach ( $r in $Renderer ) {
	foreach ( $scene in $selected ) {
		$dir = Join-Path $Out "$r\$( $scene.Name )"
		$gameArgs = @( '-iwad', $iwads[$scene.Iwad] ) +
			@( $scene.Args -split '\s+' | Where-Object { $_ } |
				ForEach-Object { $_ -replace '\{lab\}', $Lab -replace '\{scenes\}', $PSScriptRoot } ) +
			@( '-renderer', $r, '-fixedfps', $FixedFps, '-capture', $dir, '-captureat', $scene.Captures, '-captureexit',
				'-statehash', ( Join-Path $dir 'statehash.txt' ), '-nosound', '-nomouse', '-noactivate' ) + $ExtraArgs
		$argLine = ( $gameArgs | ForEach-Object { Format-Argument "$_" } ) -join ' '
		if ( $WhatIfPreference ) {
			Write-Host "[$r] $( $scene.Name ): cd $dir; $( Format-Argument $Exe ) $argLine"
			continue
		}

		# a clean folder: frames of an older run must not count
		New-Item -ItemType Directory -Force $dir | Out-Null
		Get-ChildItem $dir -File | Where-Object { $_.Name -match '^([tf]\d+\.png|log\.txt|statehash\.txt|default\.cfg)$' } |
			Remove-Item -Force
		$info = New-Object System.Diagnostics.ProcessStartInfo
		$info.FileName = $Exe
		$info.Arguments = $argLine
		$info.WorkingDirectory = $dir
		$info.UseShellExecute = $false
		$info.CreateNoWindow = $true
		$info.RedirectStandardOutput = $true
		$info.RedirectStandardError = $true
		$watch = [System.Diagnostics.Stopwatch]::StartNew()
		$process = [System.Diagnostics.Process]::Start( $info )
		# read both pipes while it runs, or a full pipe stalls the game
		$stdout = $process.StandardOutput.ReadToEndAsync()
		$stderr = $process.StandardError.ReadToEndAsync()
		$status = 'ok'
		if ( -not $process.WaitForExit( $TimeoutSeconds * 1000 ) ) {
			$process.Kill()
			$process.WaitForExit()
			$status = 'timeout'
		}
		$watch.Stop()
		[System.IO.File]::WriteAllText( ( Join-Path $dir 'log.txt' ),
			"$( Format-Argument $Exe ) $argLine`n" + $stdout.Result + $stderr.Result )
		$expected = @( $scene.Captures -split ',' | ForEach-Object {
				$kind, $n = $_ -split ':'
				'{0}{1:d5}.png' -f $kind.Substring( 0, 1 ), [int] $n
			} )
		$missing = @( $expected | Where-Object { -not ( Test-Path ( Join-Path $dir $_ ) ) } )
		$exitCode = if ( $status -eq 'timeout' ) { $null } else { $process.ExitCode }
		if ( $status -eq 'ok' -and ( $exitCode -ne 0 -or $missing.Count -gt 0 ) ) { $status = 'failed' }
		$results += [pscustomobject]@{
			Renderer = $r; Scene = $scene.Name; Status = $status; ExitCode = $exitCode
			Frames = "$( $expected.Count - $missing.Count )/$( $expected.Count )"
			Seconds = $watch.Elapsed.TotalSeconds.ToString( '0.00', $invariant ); Missing = $missing -join ' '
		}
		Write-Host ( '{0,-3} {1,-16} {2,-7} {3,5} frames {4,6} s' -f $r, $scene.Name, $status, $results[-1].Frames,
			$results[-1].Seconds )
	}
}
if ( $WhatIfPreference ) { exit 0 }

$table = $results | Format-Table Renderer, Scene, Status, ExitCode, Frames, Seconds, Missing -AutoSize | Out-String
[System.IO.File]::WriteAllText( ( Join-Path $Out 'summary.txt' ), $table )
Write-Host $table
$bad = @( $results | Where-Object Status -ne 'ok' )
$total = ( $results | ForEach-Object { [double]::Parse( $_.Seconds, $invariant ) } | Measure-Object -Sum ).Sum
Write-Host ( '{0} runs: {1} ok, {2} failed, {3} timeout; {4} s in all' -f $results.Count,
	@( $results | Where-Object Status -eq 'ok' ).Count, @( $results | Where-Object Status -eq 'failed' ).Count,
	@( $results | Where-Object Status -eq 'timeout' ).Count, $total.ToString( '0.0', $invariant ) )
exit $( if ( $bad.Count ) { 1 } else { 0 } )
