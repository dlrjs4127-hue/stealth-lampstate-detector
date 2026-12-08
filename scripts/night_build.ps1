# 야간 수집 → 보고서 반영까지 한 번에 (작업 스케줄러 20:55용)
$ErrorActionPreference = "Continue"
$root = "D:\Desktop\Aside\독립심화\stealth-lampstate-detector"
$log  = "D:\Cache\its_night_sweep.log"

$env:PYTHONPATH = $null
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = "4"

Add-Content -Path $log -Value "=== report build start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" -Encoding utf8
Set-Location -LiteralPath $root
& "D:\Cache\stealth_env\Scripts\python.exe" -X utf8 (Join-Path $root "src\night_report.py") --git 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
Add-Content -Path $log -Value "=== report build end $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit=$LASTEXITCODE ===" -Encoding utf8
