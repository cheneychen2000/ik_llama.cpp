param(
    [string]$Model        = "C:\Users\cc\models\Qwen4-35B-A3B-ik_llama-IQ4_KS.gguf",
    [string]$BinDir       = "C:\Users\cc\ik_llama.cpp\build\bin",
    [int]$Ctx             = 16384,
    [int]$Ubatch          = 2048,
    [int]$GenTokens       = 32,
    [int]$Batch           = 2048,
    [int]$Threads         = 16,
    [int]$PrefillThreads  = 16,
    [string]$Sf1BitMode   = "off",
    [string[]]$ConfigNames = @("q8_0", "q4_0_had"),
    [int]$SweepStride     = 1,
    [switch]$DoPpl,
    [int]$PplCtx          = 4096,
    [int]$PplChunks       = 4,
    [string]$CalibFile    = "",
    [string]$OutDir       = ""
)

$ErrorActionPreference = "Stop"
if (-not $OutDir) { $OutDir = Join-Path $PSScriptRoot "results" }
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$sweep = Join-Path $BinDir "llama-sweep-bench.exe"
$ppl   = Join-Path $BinDir "llama-perplexity.exe"
foreach ($x in @($sweep, $ppl)) { if (-not (Test-Path $x)) { throw "not found: $x" } }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$csv   = Join-Path $OutDir "kv_$stamp.csv"
$rows  = New-Object System.Collections.Generic.List[string]
$rows.Add("cfg,kind,ctx,metric,value")

$common = @(
    "-m", $Model, "-c", "$Ctx", "-b", "$Batch", "-ub", "$Ubatch", "-n", "$GenTokens",
    "--sweep-stride", "$SweepStride",
    "-t", "$Threads", "-tb", "$PrefillThreads", "-fa", "on", "-dple", "--cpu-affinity",
    "--sf1bit-lmhead", "$Sf1BitMode"
)

$configs = @(
    @{ name = "q8_0";                 args = @("-ctk", "q8_0", "-ctv", "q8_0") },
    @{ name = "q8_KV_k";              args = @("-ctk", "q8_KV", "-ctv", "q8_0") },
    @{ name = "q6_0_had";             args = @("-ctk", "q6_0", "-ctv", "q6_0", "-khad", "-vhad") },
    @{ name = "q4_0_had";             args = @("-ctk", "q4_0", "-ctv", "q4_0", "-khad", "-vhad") },
    @{ name = "q4_0_had_ictk";        args = @("-ctk", "q4_0", "-ctv", "q4_0", "-khad", "-vhad", "-ictk", "q8_KV") }
)

$selected = @($configs | Where-Object { $ConfigNames -contains $_.name })
if ($selected.Count -eq 0) { throw "no matching ConfigNames: $($ConfigNames -join ',')" }
foreach ($c in $selected) {
    $log = Join-Path $OutDir ("kv_" + $c.name + "_$stamp.log")
    $a = $common + $c.args
    & $sweep @a *> $log
    $kv = ""
    $start = $null; $last = $null
    foreach ($line in Get-Content $log) {
        if ($line -match 'KV self size\s*=\s*([0-9.]+ MiB)') { $kv = $Matches[1] }
        if ($line -match '^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|\s*[0-9.]+\s*\|\s*([0-9.]+)\s*\|') {
            $rec = [pscustomobject]@{ n_kv = [int]$Matches[3]; pp = [double]$Matches[4]; tg = [double]$Matches[5] }
            if ($null -eq $start) { $start = $rec }
            $last = $rec
        }
    }
    if ($null -ne $last) {
        Write-Host ("{0,-16} KV={1,-10} pp0={2:N1} ppEnd={3:N1} tg0={4:N2} tgEnd({5})={6:N2}" -f `
            $c.name, $kv, $start.pp, $last.pp, $start.tg, $last.n_kv, $last.tg)
        $rows.Add(("{0},sweep,{1},kv_mib,{2}" -f $c.name, $Ctx, ($kv -replace ' MiB','')))
        $rows.Add(("{0},sweep,{1},pp_nkv{2},{3}" -f $c.name, $Ctx, $last.n_kv, $last.pp))
        $rows.Add(("{0},sweep,{1},tg_nkv{2},{3}" -f $c.name, $Ctx, $last.n_kv, $last.tg))
        $rows.Add(("{0},sweep,{1},tg_0,{2}" -f $c.name, $Ctx, $start.tg))
    } else {
        Write-Host ("{0,-16} FAILED (see {1})" -f $c.name, $log)
    }
}

if ($DoPpl) {
    $calib = if ($CalibFile) { $CalibFile } else { Join-Path $OutDir "calib.txt" }
    if (-not (Test-Path $calib)) {
        $root = Split-Path $PSScriptRoot -Parent
        $parts = @("README.md", "docs\build.md", "docs\parameters.md", "docs\development\debugging-tests.md")
        $txt = ""
        foreach ($p in $parts) {
            $fp = Join-Path $root $p
            if (Test-Path $fp) { $txt += [System.IO.File]::ReadAllText($fp) + "`n" }
        }
        [System.IO.File]::WriteAllText($calib, $txt)
    }
    foreach ($c in $selected) {
        if ($c.name -eq "q4_0_had_ictk") { continue }
        $log = Join-Path $OutDir ("ppl_" + $c.name + "_$stamp.log")
        $a = @("-m", $Model, "-f", $calib, "-c", "$PplCtx", "--chunks", "$PplChunks", "-b", "$PplCtx",
               "-ub", "$Ubatch", "-t", "$Threads", "-tb", "$PrefillThreads", "-fa", "on", "-dple", "--cpu-affinity",
               "--sf1bit-lmhead", "$Sf1BitMode") + $c.args
        & $ppl @a *> $log
        $v = ""
        foreach ($line in Get-Content $log) {
            if ($line -match 'Final estimate: PPL.*=\s*([0-9.]+)') { $v = $Matches[1] }
        }
        Write-Host ("{0,-16} PPL(ctx={1},chunks={2})={3}" -f $c.name, $PplCtx, $PplChunks, $v)
        $rows.Add(("{0},ppl,{1},ppl,{2}" -f $c.name, $PplCtx, $v))
    }
}

$rows | Set-Content -Path $csv -Encoding ASCII
Write-Host "Saved: $csv"
