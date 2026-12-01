# Adds "Voice Changer" to the Start menu and to Windows startup (starts hidden in the tray), then starts it.
# Remove with: .\install.ps1 -Remove
param([switch]$Remove, [switch]$NoStartup)

$app = Split-Path -Parent $MyInvocation.MyCommand.Path
$programs = [Environment]::GetFolderPath('Programs')
$startup = [Environment]::GetFolderPath('Startup')
$menuLink = Join-Path $programs 'Voice Changer.lnk'
$bootLink = Join-Path $startup 'Voice Changer.lnk'

if ($Remove) {
    foreach ($l in $menuLink, $bootLink) { if (Test-Path $l) { Remove-Item $l } }
    Write-Host 'Voice Changer removed from the Start menu and startup.'
    return
}

$pythonw = Join-Path $app '.venv\Scripts\pythonw.exe'
$main = Join-Path $app 'app.py'
$icon = Join-Path $app 'assets\voice_changer.ico'
$shell = New-Object -ComObject WScript.Shell

function New-Link($path, $arguments) {
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $pythonw
    $s.Arguments = "`"$main`" $arguments"
    $s.WorkingDirectory = $app
    if (Test-Path $icon) { $s.IconLocation = $icon }
    $s.Description = 'AI voice changer'
    $s.Save()
    Write-Host "Created $path"
}

New-Link $menuLink ''
if (-not $NoStartup) { New-Link $bootLink '--hidden' }
Write-Host "Pin it: Start > All apps > right-click 'Voice Changer' > Pin to Start."
