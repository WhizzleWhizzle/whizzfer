param([Parameter(Mandatory = $true)][string]$Dll, [Parameter(Mandatory = $true)][string]$Out, [string]$Extra = "",
      [int]$Port = 8099, [string]$Tests = "prose,code,decode,p16k", [int]$Runs = 1, [string]$Client = "")
# Server end-to-end check for the gate: starts server\serve.py with the engine DLL $Dll and the Dec 7 MTP head, runs
# bench\mtp\multiturn.py (greedy replies: multi-turn prefix reuse, streaming, a max_tokens cut) into $Out.multiturn.json
# bench\hillclimb\samp_e2e.py (sampled replies: same seed = same reply, with and without drafting) and bench\bench.py
# ($Tests, $Runs runs after a warm-up) for the speed at the server's defaults, then stops the server.
# -Client "SCRIPT ARGS": run only that Python script (its first argument the server URL) instead of the checks.
# Exit 0, or 5 when the server did not come up / a script failed. Run it only when the GPUs are free (queue.ps1 @ps).
$R = (Resolve-Path "$PSScriptRoot\..\..").Path
$py = "$R\.venv\Scripts\python.exe"
$model = $env:MODELATOR_MODEL  # shard 1 with the Dec 7 MTP head
if (-not $model) { throw "set MODELATOR_MODEL" }
Set-Location $R
# a previous server may still be shutting down on the port: wait until nothing listens on it (else the health check
# below can reach the old server)
for ($i = 0; $i -lt 120; $i++) {
    if (-not @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue).Count) { break }
    Start-Sleep -Seconds 1
}
$p = Start-Process -FilePath $py -PassThru -NoNewWindow -RedirectStandardOutput "$Out.server.out" `
    -RedirectStandardError "$Out.server.err" `
    -ArgumentList "-I server\serve.py --port $Port --set engine_dll=$Dll --set model=$model $Extra"
$ok = $false
for ($i = 0; $i -lt 240; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { break }
    # the venv's python.exe is a launcher: the server is its child process
    $pids = @($p.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | ForEach-Object { $_.ProcessId })
    $own = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
             Where-Object { $pids -contains $_.OwningProcess }).Count
    if (-not $own) { continue }  # not our server (yet)
    try { Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; $ok = $true; break } catch {}
}
$code = 0
if ($ok -and $Client) {
    $c = @($Client -split " " | Where-Object { $_ })
    & $py -I $c[0] "http://127.0.0.1:$Port" @($c | Select-Object -Skip 1) 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { $code = 5 }
} elseif ($ok) {
    & $py -I bench\mtp\multiturn.py "http://127.0.0.1:$Port" "$Out.multiturn.json" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { $code = 5 }
    & $py -I bench\hillclimb\samp_e2e.py "http://127.0.0.1:$Port" 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { $code = 5 }
    & $py -I bench\bench.py --url "http://127.0.0.1:$Port" --label "gate" --runs $Runs --tests $Tests 2>&1 |
        ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { $code = 5 }
} else {
    "server did not come up: $(Get-Content "$Out.server.err" -Tail 5)"
    $code = 5
}
taskkill /PID $p.Id /T /F | Out-Null
for ($i = 0; $i -lt 30; $i++) {
    if (-not @(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | Where-Object { $_ -match 'python' }).Count) { break }
    Start-Sleep -Seconds 1
}
"server e2e exit $code"
$global:LASTEXITCODE = $code
