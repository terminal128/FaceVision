$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $python)) { python -m venv .venv }
if (!(Test-Path '.\.venv\Scripts\pyinstaller.exe')) {
    & $python -m pip install -r requirements.txt
    if ($LASTEXITCODE) {throw 'pip failed'}
}
& $python -m PyInstaller --name FaceVision --noconfirm --windowed --onedir --icon assets/facevision.ico --collect-data customtkinter --add-data 'assets;assets' --exclude-module onnx --log-level WARN main.py
if ($LASTEXITCODE) {throw 'PyInstaller failed'}
Copy-Item -LiteralPath 'README.txt' -Destination 'dist\FaceVision\README.txt'
& $python package_release.py
if ($LASTEXITCODE) {throw 'Packaging failed'}
$compiler = @('.\tools\Inno\ISCC.exe', "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") | Where-Object {Test-Path $_} | Select-Object -First 1
if ($compiler) {
    & $compiler /Qp FaceVision.iss
    if ($LASTEXITCODE) {throw 'Inno Setup failed'}
} else { Write-Warning 'Install Inno Setup 6.7 and open FaceVision.iss to compile setup.' }
