[CmdletBinding()]
param(
    [string]$Arch = "",
    [switch]$AllRdna,
    [string]$Models = "all",
    [string]$BuildDir = "build-hip",
    [ValidateSet("Auto", "Ninja", "VS2022")]
    [string]$Generator = "Auto",
    [switch]$SkipDoctor
)

$ErrorActionPreference = "Stop"

$AllRdnaArchs = "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201"
$SupportedRdna = @("gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201")
$MinCMakeVersion = [version]"3.30.0"

function Write-Info {
    param([string]$Message)
    Write-Host "[caldera] $Message"
}

function Fail {
    param([string]$Message)
    Write-Error "error: $Message"
    exit 1
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

# 1. Check HIP SDK (HIP_PATH).
$HipPath = $env:HIP_PATH
if ([string]::IsNullOrWhiteSpace($HipPath)) {
    $DefaultRoot = "C:\Program Files\AMD\ROCm"
    if (Test-Path $DefaultRoot) {
        # by version, not by text: 10.0 is newer than 7.1
        $Latest = Get-ChildItem -Path $DefaultRoot -Directory |
            Sort-Object { if ($_.Name -match '^\d+(\.\d+){1,3}') { [version]$Matches[0] } else { [version]"0.0" } } -Descending |
            Select-Object -First 1
        if ($Latest) {
            $HipPath = $Latest.FullName
            $env:HIP_PATH = $HipPath
        }
    }
}

if ([string]::IsNullOrWhiteSpace($HipPath) -or -not (Test-Path $HipPath)) {
    Fail "HIP_PATH is not set or does not exist. Install the AMD HIP SDK 7.x+ for Windows."
}

$HipBin = Join-Path $HipPath "bin"
if ((Test-Path $HipBin) -and ($env:PATH -notlike "*$HipBin*")) {
    $env:PATH = "$HipBin;$env:PATH"
}

$HipccCmd = Get-Command hipcc.exe -ErrorAction SilentlyContinue
if (-not $HipccCmd) {
    $HipccCmd = Get-Command hipcc -ErrorAction SilentlyContinue
}
if (-not $HipccCmd) {
    Fail "hipcc not found under $HipBin. Verify your AMD HIP SDK installation."
}
Write-Info "HIP_PATH: $HipPath"
Write-Info "hipcc: $($HipccCmd.Source)"

# 2. Check CMake >= 3.30.
$CMakeCmd = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $CMakeCmd) {
    Fail "cmake not found. Install CMake $MinCMakeVersion or newer."
}
$CMakeLine = (& cmake --version | Select-Object -First 1)
if ($CMakeLine -match '(\d+\.\d+\.\d+)') {
    $CMakeVer = [version]$Matches[1]
} else {
    Fail "could not parse cmake version from: $CMakeLine"
}
if ($CMakeVer -lt $MinCMakeVersion) {
    Fail "cmake $CMakeVer is too old; need >= $MinCMakeVersion."
}
Write-Info "cmake: $CMakeVer"

# 3. Check Ninja or Visual Studio 2022+.
$NinjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$VsPath = ""
if (Test-Path $VsWhere) {
    $VsPath = (& $VsWhere -latest -version "[17.0,)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null | Select-Object -First 1)
}

$SelectedGen = $Generator
if ($SelectedGen -eq "Auto") {
    if ($NinjaCmd) {
        $SelectedGen = "Ninja"
    } elseif (-not [string]::IsNullOrWhiteSpace($VsPath)) {
        $SelectedGen = "VS2022"
    } else {
        Fail "neither ninja nor Visual Studio 2022+ (with C++ workload) was found."
    }
} elseif ($SelectedGen -eq "Ninja" -and -not $NinjaCmd) {
    Fail "-Generator Ninja requested, but ninja was not found on PATH."
} elseif ($SelectedGen -eq "VS2022" -and [string]::IsNullOrWhiteSpace($VsPath)) {
    Fail "-Generator VS2022 requested, but Visual Studio 2022+ with C++ workload was not found."
}
Write-Info "generator: $SelectedGen"

# 4. Resolve GPU architecture targets.
function Get-DetectedRdnaArchs {
    $detected = New-Object System.Collections.Generic.List[string]
    $hipInfo = Get-Command hipInfo.exe -ErrorAction SilentlyContinue
    if (-not $hipInfo) {
        $hipInfo = Get-Command hipinfo.exe -ErrorAction SilentlyContinue
    }
    if ($hipInfo) {
        $out = (& $hipInfo.Source 2>$null | Out-String)
        foreach ($m in [regex]::Matches($out, 'gfx[0-9a-f]+')) {
            $g = $m.Value
            if ($SupportedRdna -contains $g -and -not $detected.Contains($g)) {
                $detected.Add($g)
            }
        }
    }
    return ($detected -join ";")
}

if ($AllRdna) {
    $TargetArchs = $AllRdnaArchs
    Write-Info "target architectures (-AllRdna): $TargetArchs"
} elseif (-not [string]::IsNullOrWhiteSpace($Arch)) {
    $TargetArchs = $Arch
    Write-Info "target architectures (-Arch): $TargetArchs"
} else {
    $TargetArchs = Get-DetectedRdnaArchs
    if ([string]::IsNullOrWhiteSpace($TargetArchs)) {
        Fail "could not auto-detect a supported RDNA 2 / 3 / 3.5 / 4 GPU. Pass -Arch gfx1201 (or your target) or -AllRdna."
    }
    Write-Info "auto-detected GPU target(s): $TargetArchs"
}

# 5. Configure and build.
$CMakeArgs = @(
    "-S", $RepoRoot,
    "-B", $BuildDir,
    "-DBASALT_BACKEND=HIP",
    "-DBASALT_MODELS=$Models",
    "-DBASALT_HIP_ARCHES=$TargetArchs",
    "-DCMAKE_HIP_ARCHITECTURES=$TargetArchs",
    "-DGPU_TARGETS=$TargetArchs"
)

if ($SelectedGen -eq "Ninja") {
    $CMakeArgs += @(
        "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release"
    )
} else {
    $CMakeArgs += @(
        "-G", "Visual Studio 17 2022",
        "-A", "x64"
    )
}

Write-Info "configuring in '$BuildDir'"
& cmake @CMakeArgs
if ($LASTEXITCODE -ne 0) { Fail "cmake configure failed with exit code $LASTEXITCODE" }

Write-Info "building Release in '$BuildDir'"
if ($SelectedGen -eq "Ninja") {
    & cmake --build $BuildDir
} else {
    & cmake --build $BuildDir --config Release
}
if ($LASTEXITCODE -ne 0) { Fail "cmake build failed with exit code $LASTEXITCODE" }

# 6. Create caldera.cmd and caldera-bench.cmd wrappers alongside basalt binaries.
$BinDir = Join-Path $RepoRoot "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$BasaltExe = Join-Path $BinDir "basalt.exe"
if (-not (Test-Path $BasaltExe)) {
    Fail "expected executable $BasaltExe not found after build."
}

$CalderaWrapper = "@echo off`r`n`"%~dp0basalt.exe`" %*`r`n"
Set-Content -Path (Join-Path $BinDir "caldera.cmd") -Value $CalderaWrapper -Encoding Ascii
Write-Info "created bin\caldera.cmd"

$BasaltBenchExe = Join-Path $BinDir "basalt-bench.exe"
if (Test-Path $BasaltBenchExe) {
    $CalderaBenchWrapper = "@echo off`r`n`"%~dp0basalt-bench.exe`" %*`r`n"
    Set-Content -Path (Join-Path $BinDir "caldera-bench.cmd") -Value $CalderaBenchWrapper -Encoding Ascii
    Write-Info "created bin\caldera-bench.cmd"
}

# 7. Check the devices with the binary the build actually produced.
if (-not $SkipDoctor) {
    $DeviceExe = Join-Path $BinDir "basalt-device.exe"
    if (-not (Test-Path -LiteralPath $DeviceExe)) { Fail "missing device tool: $DeviceExe" }
    Write-Info "running bin\basalt-device.exe --list-devices"
    & $DeviceExe --list-devices
    if ($LASTEXITCODE -ne 0) { Fail "device check failed with exit code $LASTEXITCODE" }
} else {
    Write-Info "skipping device check (-SkipDoctor)"
}

Write-Info "build complete. For the Python server, run these commands from the repository root:"
if (-not (Test-Path (Join-Path $RepoRoot ".venv"))) { Write-Info "py -3.12 -m venv .venv" }
Write-Info ".\.venv\Scripts\python.exe -m pip install -r requirements.txt"
Write-Info "Set the model paths in examples\config-16gb.json, then run:"
Write-Info ".\bin\caldera.cmd serve --config examples\config-16gb.json"
