param(
    [ValidateSet("install", "remove", "status")]
    [string]$Action = "install",
    [string]$Time = "09:00",
    [int]$Clips = 8,
    [int]$Episodes = 0
)

$TaskName = "DramaAutoStudioDaily"
$PythonExe = "O:\drama-auto-studio\.venv\Scripts\python.exe"
$ScriptPath = "O:\drama-auto-studio\scripts\auto_runner.py"

if ($Action -eq "status") {
    $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($t) {
        $info = Get-ScheduledTaskInfo -TaskName $TaskName
        Write-Output "Task '$TaskName' is REGISTERED (State: $($t.State), NextRun: $($info.NextRunTime))"
    } else {
        Write-Output "Task '$TaskName' is NOT registered."
    }
    exit 0
}

if ($Action -eq "remove") {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Removed scheduled task '$TaskName'."
    exit 0
}

$CmdArgs = "-c `"import os; os.environ['HF_HOME']=r'O:\drama-auto-studio\hf_cache'; os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; import runpy, sys; sys.argv=[r'$ScriptPath','--episodes','$Episodes','--clips','$Clips']; runpy.run_path(r'$ScriptPath', run_name='__main__')`""
$TaskAction = New-ScheduledTaskAction -Execute $PythonExe -Argument $CmdArgs -WorkingDirectory "O:\drama-auto-studio"
$TaskTrigger = New-ScheduledTaskTrigger -Daily -At $Time
$TaskSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable

Register-ScheduledTask -TaskName $TaskName -Action $TaskAction -Trigger $TaskTrigger -Settings $TaskSettings -Force | Out-Null
Write-Output "Registered daily task '$TaskName' at $Time ($Episodes ep/series, $Clips clips/ep)."
