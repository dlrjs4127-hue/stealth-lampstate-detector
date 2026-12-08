param([int]$Cameras = 8, [int]$Seconds = 20)

# 야간 ITS 이상징후 스윕 1회 실행 (Windows 작업 스케줄러용)
$ErrorActionPreference = "Continue"
$root = "D:\Desktop\Aside\독립심화\stealth-lampstate-detector"
$log  = "D:\Cache\its_night_sweep.log"

$env:PYTHONPATH = $null
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = "4"

Add-Content -Path $log -Value "=== start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') cams=$Cameras sec=$Seconds ===" -Encoding utf8

Set-Location -LiteralPath (Join-Path $root "src")
& "D:\Cache\stealth_env\Scripts\python.exe" -X utf8 (Join-Path $root "src\night_anomaly.py") --cameras $Cameras --seconds $Seconds --fps 2 --postproc 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8

Add-Content -Path $log -Value "=== end $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit=$LASTEXITCODE ===" -Encoding utf8
