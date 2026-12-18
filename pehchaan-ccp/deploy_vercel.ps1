# Deploy Pehchaan to Vercel. Run:  powershell -ExecutionPolicy Bypass -File "D:\nn ccp\vercel\deploy_vercel.ps1"
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Host "Node.js is not installed. Install the LTS version from https://nodejs.org, then run this again." -ForegroundColor Red
    exit 1
}
Write-Host ("Node " + (node -v)) -ForegroundColor Cyan
Write-Host "Step 1/2: sign in to Vercel (a browser window opens; choose the account you want)..." -ForegroundColor Cyan
npx --yes vercel@latest login
Write-Host "Step 2/2: deploying (takes 1-3 minutes)..." -ForegroundColor Cyan
npx --yes vercel@latest deploy --prod --yes 2>&1 | Tee-Object -FilePath "$PSScriptRoot\deploy_log.txt"
Write-Host ""
Write-Host "Done. The line starting with 'Production:' or 'Aliased:' above is your public link." -ForegroundColor Green
Write-Host "Tell Claude 'deployed' in the chat." -ForegroundColor Green
