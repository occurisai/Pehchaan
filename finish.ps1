# Pehchaan: finish on Windows after the Colab GPU run.
# 1) set up Python (.venv, CPU PyTorch)  2) wait for pehchaan_results.zip in Downloads and unzip it
# 3) take Swagger screenshots automatically  4) rebuild the report draft. Log: finish_log.txt
$ErrorActionPreference = "Continue"
$root = "D:\nn ccp"
Set-Location $root
$log = Join-Path $root "finish_log.txt"
function Say($m) { $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Write-Host $line -ForegroundColor Cyan; Add-Content $log $line }
function Run($exe, $argsList) { & $exe @argsList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append; return $LASTEXITCODE }
Set-Content $log "Pehchaan finish log"

# keep caches inside the folder
$env:PIP_CACHE_DIR = "$root\.cache\pip"; $env:TEMP = "$root\.cache\tmp"; $env:TMP = "$root\.cache\tmp"
$env:MPLCONFIGDIR = "$root\.cache\mpl"; New-Item -ItemType Directory -Force "$root\.cache\tmp" | Out-Null

# ---- 1. Python environment ---------------------------------------------------
$vpy = "$root\.venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    Say "Creating .venv ..."
    $made = $false
    foreach ($cand in @(@("py","-3.11"), @("py","-3.12"), @("py","-3"), @("python"))) {
        $exe = $cand[0]; $rest = @($cand | Select-Object -Skip 1)
        if (Get-Command $exe -ErrorAction SilentlyContinue) {
            & $exe @rest -m venv "$root\.venv" 2>&1 | Out-Null
            if (Test-Path $vpy) { Say "venv made with: $($cand -join ' ')"; $made = $true; break }
        }
    }
    if (-not $made) { Say "ERROR: no Python found. Install Python 3.11 from python.org (tick 'Add to PATH') and run this again."; exit 1 }
}
Say ("Python: " + (& $vpy --version))
$ok = & $vpy -c "import torch, fastapi, playwright, docx; print('ok')" 2>$null
if ($ok -ne "ok") {
    Say "Installing packages (CPU PyTorch + requirements). This takes 5-10 min ..."
    Run $vpy @("-m","pip","install","--upgrade","pip","-q") | Out-Null
    Run $vpy @("-m","pip","install","torch","torchvision","--index-url","https://download.pytorch.org/whl/cpu") | Out-Null
    Run $vpy @("-m","pip","install","-r","requirements.txt") | Out-Null
    Run $vpy @("-m","pip","install","-e",".","-q") | Out-Null
}
$ok = & $vpy -c "import torch, fastapi, playwright, docx; print('ok')" 2>$null
if ($ok -ne "ok") { Say "ERROR: package install failed, see finish_log.txt"; exit 1 }
Say "Packages ready."

# ---- 2. Wait for the Colab results ------------------------------------------
$dl = Join-Path $env:USERPROFILE "Downloads"
Say "Waiting for pehchaan_results*.zip in $dl (run the last 2 cells in Colab) ..."
while ($true) {
    $zip = Get-ChildItem $dl -Filter "pehchaan_results*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($zip -and -not (Get-ChildItem $dl -Filter "*.crdownload" -ErrorAction SilentlyContinue)) {
        $s1 = $zip.Length; Start-Sleep 5; $zip.Refresh()
        if ($zip.Length -eq $s1 -and $s1 -gt 0) { break }
    }
    Start-Sleep 20
}
Say "Found $($zip.Name) ($([math]::Round($zip.Length/1MB,1)) MB). Unzipping into $root ..."
Expand-Archive -Path $zip.FullName -DestinationPath $root -Force
if (-not (Test-Path "$root\models\pehchaan-face-cnn-0.1.pt")) { Say "WARNING: final CNN model not in the zip - did the Colab run finish?" }
Say "Results unzipped."

# ---- 3. Screenshots ------------------------------------------------------------
Say "Taking Swagger UI screenshots (headless Chrome/Edge) ..."
Run $vpy @("scripts\take_screenshots.py") | Out-Null
Get-ChildItem "$root\reports\screenshots\*.png" -ErrorAction SilentlyContinue | ForEach-Object { Say "  screenshot: $($_.Name)" }

# ---- 4. Report draft -----------------------------------------------------------
Say "Rebuilding the report draft with the screenshots ..."
Run $vpy @("scripts\build_report.py") | Out-Null
Say "ALL DONE. Tell Claude 'finished' in the chat."
