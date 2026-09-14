# Hold a real Windows power request for as long as a training run is alive.
#
#   powershell -File pipeline\keep_awake.ps1            # follows kit.exe
#   powershell -File pipeline\keep_awake.ps1 -Process python
#
# Isaac Sim never calls SetThreadExecutionState, so `powercfg /requests` stays
# empty while it saturates the GPU and Windows is free to enter Modern Standby -
# which is what hung the machine during MOVE2-v2 and MOVE2-v3.
#
# `powercfg /requestsoverride` does NOT fix this: it overrides requests a process
# already makes, and Isaac Sim makes none. This script makes the request instead,
# and it shows up under SYSTEM in `powercfg /requests`.

param(
    [string]$Process       = "kit",
    [int]$PollSeconds      = 30,
    [int]$StartupWaitMins  = 10
)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@

# Windows PowerShell 5.1 parses 0x80000000 as a negative Int32, which will not
# convert to the uint32 the API takes - build the flags as uint32 explicitly.
$ES_CONTINUOUS        = [uint32]2147483648   # 0x80000000
$ES_SYSTEM_REQUIRED   = [uint32]1            # 0x00000001
$ES_AWAYMODE_REQUIRED = [uint32]64           # 0x00000040

$flags = [uint32]($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED -bor $ES_AWAYMODE_REQUIRED)
if ([Win32.Power]::SetThreadExecutionState($flags) -eq 0) {
    throw "SetThreadExecutionState failed"
}
"holding SYSTEM + AWAYMODE while '$Process' runs"

try {
    # Give the run time to start before we begin watching for its absence.
    $deadline = (Get-Date).AddMinutes($StartupWaitMins)
    while (-not (Get-Process -Name $Process -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 5
    }
    while (Get-Process -Name $Process -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds $PollSeconds
    }
}
finally {
    # Drop the request so the machine can sleep normally again.
    [void][Win32.Power]::SetThreadExecutionState([uint32]$ES_CONTINUOUS)
}
"released"
