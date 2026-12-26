param(
    [Parameter(Mandatory = $true)]
    [string]$Serial,
    [string]$Package = "com.typeneo.ime.dev",
    [int]$WarmupSec = 300,
    [int]$DurationSec = 1800,
    [int]$IntervalSec = 60,
    [string]$OutFile = ""
)

$ErrorActionPreference = "Stop"
$androidHome = [Environment]::GetEnvironmentVariable("ANDROID_HOME", "User")
if (-not $androidHome) { $androidHome = $env:ANDROID_HOME }
$adb = Join-Path $androidHome "platform-tools\adb.exe"
if (-not (Test-Path $adb)) { throw "adb not found at $adb" }

function Read-Snapshot {
    $memRaw = & $adb -s $Serial shell dumpsys meminfo $Package 2>&1 | Out-String
    $gfxRaw = & $adb -s $Serial shell dumpsys gfxinfo $Package 2>&1 | Out-String

    $totalPssKb = 0
    $privateDirtyKb = 0
    $nativeHeapKb = 0
    if ($memRaw -match "TOTAL PSS:\s+(\d+)") { $totalPssKb = [int]$matches[1] }
    elseif ($memRaw -match "TOTAL\s+(\d+)\s+(\d+)") {
        $totalPssKb = [int]$matches[1]
        $privateDirtyKb = [int]$matches[2]
    }
    if ($memRaw -match "Native Heap\s+\d+\s+(\d+)") { $nativeHeapKb = [int]$matches[1] }

    $frames = 0; $janky = 0; $p95 = 0; $p99 = 0
    if ($gfxRaw -match "Total frames rendered:\s+(\d+)") { $frames = [int]$matches[1] }
    if ($gfxRaw -match "Janky frames:\s+(\d+)") { $janky = [int]$matches[1] }
    if ($gfxRaw -match "95th percentile:\s+(\d+)ms") { $p95 = [int]$matches[1] }
    if ($gfxRaw -match "99th percentile:\s+(\d+)ms") { $p99 = [int]$matches[1] }

    [PSCustomObject]@{
        Timestamp      = (Get-Date).ToString("o")
        TotalPssMb     = [Math]::Round($totalPssKb / 1024.0, 2)
        PrivateDirtyMb = [Math]::Round($privateDirtyKb / 1024.0, 2)
        NativeHeapMb   = [Math]::Round($nativeHeapKb / 1024.0, 2)
        TotalFrames    = $frames
        JankyFrames    = $janky
        FrameP95Ms     = $p95
        FrameP99Ms     = $p99
    }
}

Write-Host "TypeNeo W3-02/W3-03 Probe | Serial=$Serial | Pkg=$Package | Warmup=${WarmupSec}s | Observe=${DurationSec}s"
if ($WarmupSec -gt 0) {
    Write-Host "Warming up for ${WarmupSec}s..."
    Start-Sleep -Seconds $WarmupSec
}

$samples = @()
$start = Get-Date
$end = $start.AddSeconds($DurationSec)
while ((Get-Date) -lt $end) {
    $snap = Read-Snapshot
    $samples += $snap
    Write-Host ("[{0}] PSS={1}MB PrivDirty={2}MB Native={3}MB Frames={4} Janky={5} P95={6}ms P99={7}ms" -f `
        $snap.Timestamp, $snap.TotalPssMb, $snap.PrivateDirtyMb, $snap.NativeHeapMb, `
        $snap.TotalFrames, $snap.JankyFrames, $snap.FrameP95Ms, $snap.FrameP99Ms)
    $remaining = ($end - (Get-Date)).TotalSeconds
    if ($remaining -le 0) { break }
    Start-Sleep -Seconds ([Math]::Min($IntervalSec, [Math]::Ceiling($remaining)))
}

if ($OutFile) {
    $samples | ConvertTo-Json -Depth 4 | Set-Content -Path $OutFile -Encoding UTF8
    Write-Host "Saved JSON samples to $OutFile"
}

if ($samples.Count -ge 2) {
    $deltaPss = [Math]::Round(($samples[-1].TotalPssMb - $samples[0].TotalPssMb), 2)
    $peakPss = ($samples | Measure-Object -Property TotalPssMb -Maximum).Maximum
    $maxP99 = ($samples | Measure-Object -Property FrameP99Ms -Maximum).Maximum
    Write-Host "SUMMARY: startPSS=$($samples[0].TotalPssMb)MB endPSS=$($samples[-1].TotalPssMb)MB deltaPSS=${deltaPss}MB peakPSS=${peakPss}MB maxFrameP99=${maxP99}ms"
    if ($deltaPss -gt 15.0) {
        Write-Warning "BLOCKING (W3-02): Steady-window PSS net growth ${deltaPss}MB exceeds 15MB threshold!"
        exit 1
    }
}
