# 아침 집계: 밤새 쌓인 실행을 5.36절로 반영하고 패키지 재생성 (07:40)
$ErrorActionPreference = "Continue"
$root = "D:\Desktop\Aside\독립심화\stealth-lampstate-detector"
$log  = "D:\Cache\its_night_loop.log"

$env:PYTHONPATH = $null
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = "4"

Add-Content -Path $log -Value "=== morning build start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" -Encoding utf8
Set-Location -LiteralPath $root

& "D:\Cache\stealth_env\Scripts\python.exe" -X utf8 (Join-Path $root "src\night_temporal.py") 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
& "D:\Cache\stealth_env\Scripts\python.exe" -X utf8 (Join-Path $root "src\night_report.py") --git 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
Add-Content -Path $log -Value "=== morning build end $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit=$LASTEXITCODE ===" -Encoding utf8
