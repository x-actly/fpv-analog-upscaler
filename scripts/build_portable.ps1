<#
.SYNOPSIS
    Build a self-contained Portable Windows x64 ZIP for FPV Analog Upscaler.
.DESCRIPTION
    Bundles official Windows Embeddable Python 3.12 + all DirectML/FastAPI/OpenCV wheels
    + FFmpeg/FFprobe (with AMD AMF) + analog_upscaler source + start_gui.bat.
    Users simply extract the ZIP and double-click start_gui.bat (no Python/FFmpeg needed).
#>
param(
    [string]$Version = "1.0.0",
    [string]$PythonVersion = "3.12.10",
    [string]$FfmpegBinDir = ""
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $RootDir "dist"
$BundleName = "fpv-analog-upscaler-v$Version-win64-portable"
$BundleDir = Join-Path $DistDir $BundleName
$ZipPath = Join-Path $DistDir "$BundleName.zip"
$CacheDir = Join-Path $DistDir "_build_cache"

New-Item -ItemType Directory -Force -Path $DistDir, $CacheDir | Out-Null
if (Test-Path $BundleDir) { Remove-Item -Recurse -Force $BundleDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }

$PyDir = Join-Path $BundleDir "python"
$BinDir = Join-Path $BundleDir "bin"
New-Item -ItemType Directory -Force -Path $BundleDir, $PyDir, $BinDir, (Join-Path $BundleDir "models"), (Join-Path $BundleDir "output") | Out-Null

# 1. Download & extract Windows Embeddable Python 3.12
$PyZip = Join-Path $CacheDir "python-$PythonVersion-embed-amd64.zip"
if (-not (Test-Path $PyZip)) {
    $PyUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
    Write-Host "[1/5] Downloading $PyUrl ..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $PyUrl -OutFile $PyZip
} else {
    Write-Host "[1/5] Using cached embeddable Python: $PyZip" -ForegroundColor Cyan
}
Expand-Archive -Path $PyZip -DestinationPath $PyDir -Force

# Enable site-packages and add parent bundle root (..) to python312._pth
$PthFile = Get-ChildItem -Path $PyDir -Filter "python*._pth" | Select-Object -First 1
$PthLines = Get-Content $PthFile.FullName | ForEach-Object {
    if ($_ -match "^#\s*import site") { "import site" } else { $_ }
}
if ($PthLines -notcontains "..") { $PthLines = @("..") + $PthLines }
if ($PthLines -notcontains "Lib\site-packages") { $PthLines += "Lib\site-packages" }
Set-Content -Path $PthFile.FullName -Value $PthLines -Encoding ASCII

# 2. Install Python dependencies into portable python\Lib\site-packages
$SitePkgs = Join-Path $PyDir "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $SitePkgs | Out-Null

$HostPipPy = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $HostPipPy)) { $HostPipPy = "python" }

Write-Host "[2/5] Installing Windows x64 wheels into portable site-packages ..." -ForegroundColor Cyan
$Deps = @(
    "onnxruntime-directml>=1.19.0",
    "numpy>=1.26.0",
    "opencv-python-headless>=4.10.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "python-multipart>=0.0.9",
    "httpx>=0.27.0",
    "click>=8.1.7",
    "rich>=13.7.0",
    "pydantic>=2.8.0"
)
& $HostPipPy -m pip install --prefer-binary --target $SitePkgs --upgrade @Deps
if ($LASTEXITCODE -ne 0) { throw "pip target install failed with exit code $LASTEXITCODE" }

# Remove __pycache__ and bulky dist-info/test bloat inside site-packages
Get-ChildItem -Path $SitePkgs -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force

# 3. Bundle FFmpeg & FFprobe (including shared DLLs if shared build)
Write-Host "[3/5] Bundling FFmpeg & FFprobe into bin/ ..." -ForegroundColor Cyan
if (-not $FfmpegBinDir) {
    $FfmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($FfmpegCmd) {
        $FfmpegBinDir = Split-Path -Parent $FfmpegCmd.Source
    }
}
if (-not $FfmpegBinDir -or -not (Test-Path (Join-Path $FfmpegBinDir "ffmpeg.exe"))) {
    throw "FFmpeg bin directory not found. Pass -FfmpegBinDir or ensure ffmpeg.exe is on PATH."
}
Get-ChildItem -Path $FfmpegBinDir -File | Where-Object {
    $_.Name -in @("ffmpeg.exe", "ffprobe.exe") -or $_.Extension -ieq ".dll"
} | Copy-Item -Destination $BinDir -Force

# 4. Copy application source and launcher files
Write-Host "[4/5] Copying analog_upscaler source & launchers ..." -ForegroundColor Cyan
Copy-Item -Path (Join-Path $RootDir "analog_upscaler") -Destination (Join-Path $BundleDir "analog_upscaler") -Recurse -Force
Get-ChildItem -Path (Join-Path $BundleDir "analog_upscaler") -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force

foreach ($f in @("start_gui.bat", "README.md", "LICENSE", "CHANGELOG.md")) {
    Copy-Item -Path (Join-Path $RootDir $f) -Destination (Join-Path $BundleDir $f) -Force
}

# 5. Smoke-test portable bundle with system Python & FFmpeg stripped from PATH!
Write-Host "[5/5] Verifying portable bundle standalone (isolated PATH) ..." -ForegroundColor Cyan
$SavedPath = $env:PATH
try {
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $PortablePy = Join-Path $PyDir "python.exe"
    & $PortablePy -m analog_upscaler.cli --version
    if ($LASTEXITCODE -ne 0) { throw "Portable CLI --version failed!" }
    & $PortablePy -m analog_upscaler.cli check
    if ($LASTEXITCODE -ne 0) { throw "Portable CLI check failed!" }
    & $PortablePy -c "from fastapi.testclient import TestClient; from analog_upscaler.web.server import app; c = TestClient(app); assert c.get('/').status_code == 200; d = c.get('/api/status').json(); assert d['hardware']['directml_available']; assert d['hardware']['amf_verified'].get('hevc_amf'); print('PORTABLE STANDALONE VERIFIED OK!')"
    if ($LASTEXITCODE -ne 0) { throw "Portable Web GUI verification failed!" }
} finally {
    $env:PATH = $SavedPath
}

Write-Host "Compressing portable release archive: $ZipPath ..." -ForegroundColor Green
& $HostPipPy -c "import os, zipfile; root=r'$BundleDir'; out=r'$ZipPath'; base=os.path.dirname(root); zf=zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6); [zf.write(os.path.join(dp,fn), os.path.relpath(os.path.join(dp,fn), base)) for dp,_,fns in os.walk(root) for fn in fns]; zf.close()"
if ($LASTEXITCODE -ne 0) { throw "ZIP compression failed!" }

$ZipMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
Write-Host "SUCCESS: $ZipPath ($ZipMB MB)" -ForegroundColor Green
