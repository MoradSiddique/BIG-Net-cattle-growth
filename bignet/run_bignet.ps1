# Full BIG-Net run, in order. Every step is resumable: re-running skips finished work.
# Run from Code\bignet:   powershell -ExecutionPolicy Bypass -File run_bignet.ps1
$ErrorActionPreference = "Stop"
# Keep the PC from idle-sleeping while this script runs (released automatically when it exits)
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
$py = "..\.venv\Scripts\python.exe"
$log = "..\outputs\bignet\logs"

function Invoke-Step($name, $argList) {
    Write-Host "=== $name  $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    # PS 5.1 turns any stderr line (e.g. a Python warning) into an error; judge by exit code only
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py -u @argList *>> "$log\run_$name.log"
    $ErrorActionPreference = $old
    if ($LASTEXITCODE -ne 0) { throw "step $name failed (see $log\run_$name.log)" }
}

if (-not (Test-Path "..\outputs\bignet\tokens\tokens_b8.npy")) { Invoke-Step "tokens" @("s20_bn_tokens.py") }
Invoke-Step "pretrain" @("s22_bn_pretrain.py")
# 1. main model, all origins, 10 x 5-fold (encoders are trained once per fold and shared by all origins)
Invoke-Step "bignet_main" @("s21_bn_cv.py", "--methods", "BIG-Net", "--origins", "May", "April", "Apr2m", "Transfer", "--repeats", "10")
# 2. new baselines (LSTM, GRU, MobileNet fusion; TabPFN v2 if installed)
Invoke-Step "baselines" @("s23_bn_baselines.py", "--repeats", "10")
# 3. ablations, May origin, first 2 repeats (paired with the main run)
Invoke-Step "ablations" @("s21_bn_cv.py", "--methods", "BIG-Net -photos", "BIG-Net -curve", "BIG-Net -ODE", "BIG-Net -sim", "BIG-Net -warp", "BIG-Net -SSL", "BIG-Net -split", "--origins", "May", "--repeats", "2")
# 4. data efficiency, May origin, first 2 repeats
Invoke-Step "data_eff" @("s21_bn_cv.py", "--methods", "BIG-Net", "--origins", "May", "--repeats", "2", "--n-train", "20", "40", "60")
# 5. tables
Invoke-Step "evaluate" @("s24_bn_evaluate.py")
Write-Host "=== done $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
