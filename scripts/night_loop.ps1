# 밤샘 야간 감시 루프 (30분 간격) — 작업 스케줄러용
param([int]$Cameras = 14, [int]$Seconds = 30)

$ErrorActionPreference = "Continue"
$root = "D:\Desktop\Aside\독립심화\stealth-lampstate-detector"
$log  = "D:\Cache\its_night_loop.log"
$now  = Get-Date

# 실행 시간대 제한 (21시~08시)
if (-not ($now.Hour -ge 21 -or $now.Hour -lt 8)) {
    Add-Content -Path $log -Value "--- skip $(Get-Date -Format 'yyyy-MM-dd HH:mm') (daytime)" -Encoding utf8
    exit 0
}

$env:PYTHONPATH = $null
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = "4"

Add-Content -Path $log -Value "=== start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') cams=$Cameras sec=$Seconds ===" -Encoding utf8
Set-Location -LiteralPath (Join-Path $root "src")
& "D:\Cache\stealth_env\Scripts\python.exe" -X utf8 (Join-Path $root "src\night_anomaly.py") --cameras $Cameras --seconds $Seconds --fps 2 --postproc 2>&1 |
    Out-File -FilePath $log -Append -Encoding utf8
$code = $LASTEXITCODE
Add-Content -Path $log -Value "=== end $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit=$code ===" -Encoding utf8

# 프레임 PNG 는 실행당 300MB 를 넘는다. 최근 2회차만 남기고 지운다(크롭·요약·이벤트는 유지)
Set-Location -LiteralPath $root
$runs = Get-ChildItem "runs_anomaly" -Directory | Where-Object { $_.Name -match '^2026\d{4}_\d{4}$' } |
        Sort-Object Name -Descending
$withFrames = $runs | Where-Object { Test-Path (Join-Path $_.FullName "frames") }
foreach ($r in $withFrames | Select-Object -Skip 3) {
    $fr = Join-Path $r.FullName "frames"
    if (Test-Path $fr) {
        Remove-Item $fr -Recurse -Force -ErrorAction SilentlyContinue
        Add-Content -Path $log -Value "pruned frames: $($r.Name)" -Encoding utf8
    }
}
