param(
    [string]$Model          = "C:\Users\cc\models\Synchopate-Qwen4-35B-A3B-Q8-Smart-AllInOne.gguf",
    [string]$IkBench        = "C:\Users\cc\ik_llama.cpp\build\bin\llama-bench.exe",
    [string]$ModchipBench   = "C:\Users\cc\llama-modchip\windows\bin-modchip\llama-bench.exe",
    [int]$Threads           = 16,
    [int]$PrefillThreads    = 16,
    [int]$PromptTokens      = 512,
    [int]$GenTokens         = 64,
    [int]$Repeats           = 1
)

$ErrorActionPreference = "Stop"
foreach ($b in @($IkBench, $ModchipBench)) { if (-not (Test-Path $b)) { throw "not found: $b" } }
if (-not (Test-Path $Model)) { throw "model not found: $Model" }

function Run-Engine([string]$Label, [string]$BenchExe, [string[]]$Extra) {
    $args = @(
        "-m", $Model,
        "-p", "$PromptTokens", "-n", "$GenTokens", "-r", "$Repeats",
        "-t", "$Threads",
        "-b", "2048", "-ub", "1024", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"
    ) + $Extra
    $out = & $BenchExe @args 2>&1 | ForEach-Object { "$_" }
    $pp = $null; $tg = $null
    $out | ForEach-Object {
        if ($_ -match '\|\s+pp\d+\s+\|\s+([0-9.]+)') { $pp = $Matches[1] }
        if ($_ -match '\|\s+tg\d+\s+\|\s+([0-9.]+)') { $tg = $Matches[1] }
    }
    Write-Host ("{0,-18} pp={1,-8} tg={2}" -f $Label, $pp, $tg)
    [pscustomobject]@{ engine = $Label; pp = $pp; tg = $tg }
}

$res = @()
$res += Run-Engine "ik"      $IkBench      @("-dple", "-rtr")
$res += Run-Engine "modchip" $ModchipBench @()
$res | Format-Table -AutoSize
