# ITS 25fps 승인 감시 태스크 등록 (사용자 로그온 실행, 09시·21시)
$ErrorActionPreference = "Stop"
$py   = "D:\Cache\stealth_env\Scripts\python.exe"
$src  = "D:\Desktop\Aside\독립심화\stealth-lampstate-detector\src\its_25fps_probe.py"
$name = "ITS_25fps_Probe"

$act = New-ScheduledTaskAction -Execute "powershell.exe" `
  -Argument "-NoProfile -ExecutionPolicy Bypass -Command `"`$env:PYTHONPATH=`$null; Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue; Set-Location 'D:\Desktop\Aside\독립심화\stealth-lampstate-detector'; & '$py' -X utf8 -u '$src' *>> 'D:\Cache\its_probe_task.log'`"" `
  -WorkingDirectory "D:\Desktop\Aside\독립심화\stealth-lampstate-detector"

$t1 = New-ScheduledTaskTrigger -Daily -At 09:00
$t2 = New-ScheduledTaskTrigger -Daily -At 21:00

$set = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopOnIdleEnd -ExecutionTimeLimit (New-TimeSpan -Minutes 40) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $name -Action $act -Trigger $t1, $t2 -Settings $set `
  -Description "ITS 인증키 승인 확인 후 25fps 야간 영상 시간축 실험 자동 실행" -Force | Out-Null

$t = Get-ScheduledTask -TaskName $name
"saved: {0} state={1} triggers={2}" -f $t.TaskName, $t.State, (($t.Triggers | ForEach-Object { $_.StartBoundary }) -join ", ")
