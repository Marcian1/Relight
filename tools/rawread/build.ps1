# Rebuilds rawread.exe. Needs the Visual Studio C++ Build Tools and LibRaw's source folder:
#   build.ps1 <LibRaw folder>      (see README.txt for the exact version)
param([Parameter(Mandatory)][string]$LibRaw)
$ErrorActionPreference = 'Stop'
$LibRaw = (Resolve-Path $LibRaw).Path
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -all -latest -products * -property installationPath
if (-not $vs) { throw "Visual Studio C++ Build Tools were not found." }
$work = Join-Path $env:TEMP "rawread-build"; New-Item -ItemType Directory -Force $work | Out-Null
$sources = Get-ChildItem "$LibRaw\src" -Recurse -Filter *.cpp | Where-Object Name -notlike '*_ph.cpp' | ForEach-Object { '"' + $_.FullName + '"' }
$flags = '/nologo /MP /O2 /MT /EHsc /GS /guard:cf /std:c++17 /w /DLIBRAW_NODLL /DNDEBUG /DWIN32 /D_CRT_SECURE_NO_WARNINGS'
Set-Content "$work\args.rsp" (@($flags, "/I`"$LibRaw`"", "`"$PSScriptRoot\rawread.cpp`"") + $sources) -Encoding ascii
Set-Content "$work\build.cmd" "@call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul`r`n@cd /d `"$work`"`r`n@cl @args.rsp /Fe:rawread.exe /link /guard:cf ws2_32.lib" -Encoding ascii
cmd /c "`"$work\build.cmd`""
if ($LASTEXITCODE) { throw 'The build failed.' }
Copy-Item "$work\rawread.exe" $PSScriptRoot -Force
Remove-Item $work -Recurse -Force
