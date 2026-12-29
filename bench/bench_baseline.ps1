param(
    [string]$Model        = "C:\Users\cc\models\Qwen4-35B-A3B-ik_llama-IQ4_KS.gguf",
    [string]$DraftModel   = "C:\Users\cc\models\Qwen4-35B-A3B-ik_llama-MTP-Q8_0.gguf",
    [string]$IkBin        = "C:\Users\cc\ik_llama.cpp\build\bin",
    [int]$Threads         = 14,
    [int]$PrefillThreads  = 14,
    [int]$PromptTokens    = 512,
    [int]$GenTokens       = 64,
    [int]$Repeats         = 1,
    [string]$OutDir       = ""
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot "results" }
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$stamp   = Get-Date -Format "yyyyMMdd_HHmmss"
$csvPath = Join-Path $OutDir "baseline_$stamp.csv"

$bench = Join-Path $IkBin "llama-bench.exe"
$cli   = Join-Path $IkBin "llama-cli.exe"
if (-not (Test-Path $bench)) { throw "llama-bench not found: $bench" }
if (-not (Test-Path $cli))   { throw "llama-cli not found: $cli" }

$rows = New-Object System.Collections.Generic.List[string]
$rows.Add("cfg,tool,test,value,tps")

function Run-Bench([string]$Name, [string[]]$ExtraArgs, [hashtable]$EnvVars) {
    $saved = @{}
    foreach ($k in $EnvVars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        [Environment]::SetEnvironmentVariable($k, $EnvVars[$k])
    }
    try {
        $args = @(
            "-m", $Model,
            "-p", "$PromptTokens", "-n", "$GenTokens", "-r", "$Repeats",
            "-t", "$Threads", "-tb", "$PrefillThreads",
            "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0"
        ) + $ExtraArgs
        $out = & $bench @args 2>&1 | ForEach-Object { "$_" }
        $out | ForEach-Object {
            if ($_ -match '\|\s+(pp\d+|tg\d+)\s+\|\s+([0-9.]+)') {
                $test = $Matches[1]; $tps = $Matches[2]
                $rows.Add("$Name,llama-bench,$test,$tps,$tps")
                Write-Host ("{0,-28} {1,-6} {2}" -f $Name, $test, $tps)
            }
        }
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
}

function Run-Mtp([string]$Name, [string[]]$ExtraArgs, [hashtable]$EnvVars) {
    if (-not (Test-Path $DraftModel)) { Write-Host "skip MTP: draft model missing"; return }
    $saved = @{}
    foreach ($k in $EnvVars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        [Environment]::SetEnvironmentVariable($k, $EnvVars[$k])
    }
    try {
        $log = Join-Path $OutDir "mtp_${Name}_$stamp.log"
        $args = @(
            "-m", $Model, "-md", $DraftModel,
            "--spec-type", "mtp:n_max=3,p_min=0.0",
            "-p", "The capital of France is", "-n", "32", "-c", "2048",
            "-t", "$Threads", "-tb", "$PrefillThreads",
            "--temp", "0", "-s", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--no-warmup"
        ) + $ExtraArgs
        & $cli @args *> $log
        $txt = Get-Content $log -Raw
        if ($txt -match 'main:\s+eval time\s+=\s+([0-9.]+)\s+ms\s+/\s+(\d+)\s+tokens\s+\([^,]+,\s+([0-9.]+)\s+tokens per second\)') {
            $ms = [double]$Matches[1]; $nt = [int]$Matches[2]; $tps = [double]$Matches[3]
            $rows.Add("$Name,llama-cli,mtp_tg_tps,$tps,$tps")
            $rows.Add("$Name,llama-cli,mtp_ms_per_tok,$([math]::Round($ms/$nt,2)),$tps")
            Write-Host ("{0,-28} {1,-6} {2} ({3} ms/tok)" -f $Name, "mtp_tg", $tps, [math]::Round($ms/$nt,2))
        }
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
}

Write-Host "Model : $Model"
Write-Host "Threads: decode=$Threads prefill=$PrefillThreads"

Run-Bench "base"                  @()                                    @{}
Run-Bench "dple"                  @("-dple")                            @{}
Run-Bench "dple_rtr"              @("-dple", "-rtr")                   @{}
Run-Bench "dple_rtr_sf1bit"       @("-dple", "-rtr")                   @{ "LLAMA_MODCHIP_SF1BIT" = "both" }
Run-Bench "sf1bit"                @()                                  @{ "LLAMA_MODCHIP_SF1BIT" = "both" }
Run-Bench "sf1bit_cpu_affinity"   @("--cpu-affinity")               @{ "LLAMA_MODCHIP_SF1BIT" = "both" }

Run-Mtp   "mtp_base"              @()                                  @{}
Run-Mtp   "mtp_sf1bit"            @("--sf1bit-lmhead", "both")         @{}
Run-Mtp   "mtp_dple_rtr_sf1bit"   @("-dple", "-rtr", "--sf1bit-lmhead", "both") @{}
Run-Mtp   "mtp_trim"             @("--mtp-vocab-trim", "98304") @{}
Run-Mtp   "mtp_sf1bit_tgt_trim"  @("--sf1bit-lmhead", "0:256", "--mtp-vocab-trim", "98304") @{}

if ($rows.Count -gt 1) {
    $rows | Set-Content -Path $csvPath -Encoding ASCII
    Write-Host "Saved: $csvPath"
}
