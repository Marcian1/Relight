# First start: puts Python, the libraries and the AI models into this folder. Safe to run again; it carries on where it stopped.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$run = 'runtime'; $python = "$run\python.exe"; $unfinished = "$run\setup-unfinished.txt"
$pythonUrl = 'https://www.python.org/ftp/python/3.14.7/python-3.14.7-embed-amd64.zip'
$pipUrl = 'https://bootstrap.pypa.io/pip/pip.pyz'

function Get-File($url, $to) {
    & "$env:SystemRoot\System32\curl.exe" -L --fail --retry 5 --retry-delay 3 --progress-bar -o $to $url
    if ($LASTEXITCODE -or -not (Test-Path $to)) { throw "Could not download $url. Check the internet connection." }
}
function Invoke-Python {
    & $python @args
    if ($LASTEXITCODE) { throw 'A download did not finish. Check the internet connection and free disk space.' }
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Relight needs 64-bit Windows.' }
    $models = Test-Path 'models\flux-gguf\flux-2-klein-4b-Q4_K_M.gguf'
    $need = if ($models) { 7 } else { 13 }
    $free = [math]::Floor((Get-Item .).PSDrive.Free / 1GB)
    if ($free -lt $need) { throw "Relight needs about $need GB of free space here, and this drive has $free GB." }

    Write-Host ''
    Write-Host 'Welcome to Relight. The first start downloads what it needs into this folder:'
    Write-Host '  Python (python.org), its libraries (pypi.org, pytorch.org): about 2.4 GB'
    if (-not $models) { Write-Host '  AI models (huggingface.co): about 5.6 GB' }
    Write-Host 'Nothing is installed on Windows itself. If it stops, start Relight again and it carries on.'
    if (-not $env:RELIGHT_SETUP_YES) { Read-Host 'Press Enter to begin, or close this window' | Out-Null }

    New-Item -ItemType Directory -Force $run | Out-Null
    Set-Content $unfinished 'Setup has not finished. Start Relight again to carry on.'
    if (-not (Test-Path "$run\python314._pth.ready")) {
        Write-Host "`n1 of 3  Python"
        Get-File $pythonUrl "$run\python.zip"
        Expand-Archive "$run\python.zip" $run -Force
        if ((Get-AuthenticodeSignature $python).Status -ne 'Valid') { throw 'The Python download is damaged. Start Relight again.' }
        Remove-Item "$run\python.zip"
        # This file makes Python ignore every other Python and setting on the PC.
        Set-Content "$run\python314._pth" -Encoding ascii "python314.zip`n.`nLib\site-packages`n..`nimport site"
        Set-Content "$run\python314._pth.ready" 'ok'
    }
    Write-Host "`n2 of 3  Libraries"
    Write-Host 'After the downloads it says "Installing collected packages" and then nothing for up to 10 minutes. That is normal.'
    Get-File $pipUrl "$run\pip.pyz"
    Invoke-Python "$run\pip.pyz" install --only-binary :all: --no-warn-script-location --disable-pip-version-check -r requirements.lock.txt
    Remove-Item "$run\pip.pyz"

    Write-Host "`n3 of 3  AI models"
    Invoke-Python 'scripts\download_models.py'

    Invoke-Python '-c' 'import app.server'
    Remove-Item $unfinished
    Write-Host "`nReady.`n"
} catch {
    Write-Host "`nSetup stopped: $($_.Exception.Message)" -ForegroundColor Yellow
    Write-Host 'Start Relight again to carry on from here.'
    exit 1
}
