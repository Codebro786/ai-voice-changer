# One-time setup for Voice Changer (Windows 10/11, NVIDIA GPU).
# Creates .venv, installs PyTorch (CUDA 12.8), fetches the Seed-VC engine and the starter voices.
# The AI models (~1.5 GB) download automatically the first time the app starts.
$ErrorActionPreference = 'Stop'
$app = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $app

$SEEDVC_COMMIT = '51383efd921027683c89e5348211d93ff12ac2a8'   # tested version of Seed-VC

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    Write-Host 'Creating Python 3.12 environment...'
    py -3.12 -m venv .venv
}
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
Write-Host 'Installing PyTorch with CUDA 12.8 (about 3 GB)...'
& $py -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cu128
& $py -m pip install --no-deps descript-audio-codec

if (-not (Test-Path 'engine\.git')) {
    Write-Host 'Fetching the Seed-VC engine...'
    git clone https://github.com/Plachtaa/seed-vc engine
}
git -C engine checkout -q $SEEDVC_COMMIT

Write-Host 'Building the starter voices from LibriTTS-R (CC BY 4.0)...'
& $py tools\fetch_libritts_r.py

Write-Host ''
Write-Host 'Done. Next:'
Write-Host '  1. Install VB-CABLE from https://vb-audio.com/Cable/ (run VBCABLE_Setup_x64.exe as administrator).'
Write-Host '     If it becomes your default speaker/mic, put yours back with set_default_audio.ps1.'
Write-Host '  2. .\install.ps1   (Start menu + startup shortcuts)'
Write-Host '  3. Open "Voice Changer" from the Start menu.'
