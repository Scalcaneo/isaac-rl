param(
    [int]$Envs = 12,
    [int]$BossEnvs = -1,
    [int]$Steps = 4000000,
    [int]$BasePort = 5555,
    [ValidateRange(1, 12)][int]$FrameRepeat = 4,
    [int]$StallTicks = 0,
    [int]$MaxRunTicks = 0,
    [byte]$StartKeyVk = 0x0D, # Enter (0x0D) or Space (0x20).
    [string]$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\The Binding of Isaac Rebirth",
    [string]$CheckpointDir,
    [string]$EvalSeeds,
    [int]$EvalEvery = 50,
    [int]$EvalMaxTicks = 54000,
    [switch]$EvalOnly,
    [switch]$Fresh,
    [switch]$FromV2,
    [switch]$NoFromV2,
    [switch]$ResetCritic,
    [switch]$ManualStart
)

$ErrorActionPreference = "Stop"
if ($Envs -lt 1 -or $BossEnvs -lt -1 -or $BossEnvs -gt $Envs) {
    throw "Choose at least one training instance and a valid -BossEnvs count."
}
if ($BossEnvs -eq -1) { $BossEnvs = [Math]::Min(3, $Envs - 1) }
if ($EvalOnly -and -not $EvalSeeds) { throw "-EvalOnly requires -EvalSeeds." }
if ($EvalSeeds) { $EvalSeeds = (Resolve-Path -LiteralPath $EvalSeeds).Path }
if ($FromV2 -and ($Fresh -or $NoFromV2)) { throw "Choose one checkpoint startup mode." }

$ModDir = $PSScriptRoot
$ExePath = Join-Path $GameDir "isaac-ng.exe"
if (-not (Test-Path -LiteralPath $ExePath)) { throw "Isaac executable not found at $ExePath" }

if (-not $CheckpointDir) {
    $CheckpointDir = Join-Path $ModDir "checkpoints"
    if ($Fresh) {
        $CheckpointDir = Join-Path $CheckpointDir ("fresh-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
    }
} elseif (-not [System.IO.Path]::IsPathRooted($CheckpointDir)) {
    $CheckpointDir = Join-Path (Get-Location).Path $CheckpointDir
}

# Evaluation occupies one separate, unmodified full-run client.
$TrainingEnvs = if ($EvalOnly) { 0 } else { $Envs }
$LaunchEnvs = $TrainingEnvs + [int][bool]$EvalSeeds
if ($BasePort -lt 1 -or $BasePort -gt (65536 - $LaunchEnvs)) { throw "Isaac ports must be between 1 and 65535." }
if ($ManualStart -and $LaunchEnvs -ne 1) { throw "-ManualStart requires a single Isaac instance." }

function Get-UnavailablePort([int]$FirstPort, [int]$Count) {
    $Listeners = @()
    try {
        for ($Port = $FirstPort; $Port -lt ($FirstPort + $Count); $Port++) {
            $Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
            $Listeners += $Listener
            $Listener.ExclusiveAddressUse = $true
            try {
                $Listener.Start(1)
            } catch [System.Net.Sockets.SocketException] {
                if ($_.Exception.GetBaseException().SocketErrorCode -in @("AddressAlreadyInUse", "AccessDenied")) {
                    return $Port
                }
                throw
            }
        }
    } finally {
        foreach ($Listener in $Listeners) { $Listener.Stop() }
    }
}

$BlockedPort = Get-UnavailablePort $BasePort $LaunchEnvs
if ($null -ne $BlockedPort) {
    if ($PSBoundParameters.ContainsKey("BasePort")) {
        throw "Port $BlockedPort is unavailable. Choose another -BasePort or omit it to select an available range."
    }
    # Keep the trainer's exclusive sockets. A previous run may still hold
    # a port while Windows closes its TCP connections.
    $RequestedBasePort = $BasePort
    for ($offset = 1; $offset -le 16; $offset++) {
        $Candidate = $RequestedBasePort + $offset * $LaunchEnvs
        if ($Candidate -gt (65536 - $LaunchEnvs)) { break }
        if ($null -eq (Get-UnavailablePort $Candidate $LaunchEnvs)) {
            Write-Warning "Port $BlockedPort is unavailable. Using ports $Candidate-$($Candidate + $LaunchEnvs - 1)."
            $BasePort = $Candidate
            break
        }
    }
    if ($BasePort -eq $RequestedBasePort) { throw "No available port range found near port $BlockedPort. Choose another -BasePort." }
}
$Python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$TrainerPath = Join-Path $ModDir "train_ppo.py"

$AppIdFile = Join-Path $GameDir "steam_appid.txt"
if (-not (Test-Path $AppIdFile)) {
    "250900" | Out-File -FilePath $AppIdFile -Encoding ascii -NoNewline
}

if (-not $ManualStart -and -not ("NativeInput" -as [type])) {
    Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Threading;

public class NativeInput {
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);

    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
    [DllImport("user32.dll", SetLastError = true)]
    private static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);

    [StructLayout(LayoutKind.Sequential)]
    private struct INPUT {
        public uint type;
        public InputUnion U;
    }

    // 40-byte union required on 64-bit Windows for SendInput
    [StructLayout(LayoutKind.Explicit)]
    private struct InputUnion {
        [FieldOffset(0)] public MOUSEINPUT mi;
        [FieldOffset(0)] public KEYBDINPUT ki;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MOUSEINPUT {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct KEYBDINPUT {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }

    private const uint INPUT_KEYBOARD        = 1;
    private const uint KEYEVENTF_EXTENDEDKEY = 0x0001;
    private const uint KEYEVENTF_KEYUP       = 0x0002;
    private const uint KEYEVENTF_SCANCODE    = 0x0008;
    private const int  SW_RESTORE            = 9;

    public static IntPtr FindWindowByPid(uint targetPid) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((hWnd, lParam) => {
            if (!IsWindowVisible(hWnd)) return true;
            uint pid;
            GetWindowThreadProcessId(hWnd, out pid);
            if (pid == targetPid) {
                found = hWnd;
                return false;
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    public static bool IsForeground(IntPtr hWnd) {
        return GetForegroundWindow() == hWnd;
    }

    public static void FocusWindow(IntPtr hWnd) {
        if (hWnd == IntPtr.Zero) return;
        IntPtr fg = GetForegroundWindow();
        uint dummy;
        uint fgThread = GetWindowThreadProcessId(fg, out dummy);
        uint curThread = GetCurrentThreadId();

        if (fgThread != curThread) {
            AttachThreadInput(curThread, fgThread, true);
        }
        ShowWindow(hWnd, SW_RESTORE);
        SetForegroundWindow(hWnd);
        if (fgThread != curThread) {
            AttachThreadInput(curThread, fgThread, false);
        }
    }

    public static bool TapScanCode(ushort scanCode, bool extended, int holdMs) {
        uint flags = KEYEVENTF_SCANCODE | (extended ? KEYEVENTF_EXTENDEDKEY : 0u);
        int size = Marshal.SizeOf(typeof(INPUT));

        INPUT[] down = new INPUT[1];
        down[0].type = INPUT_KEYBOARD;
        down[0].U.ki.wVk = 0;
        down[0].U.ki.wScan = scanCode;
        down[0].U.ki.dwFlags = flags;

        INPUT[] up = new INPUT[1];
        up[0].type = INPUT_KEYBOARD;
        up[0].U.ki.wVk = 0;
        up[0].U.ki.wScan = scanCode;
        up[0].U.ki.dwFlags = flags | KEYEVENTF_KEYUP;

        if (SendInput(1, down, size) != 1) return false;
        Thread.Sleep(holdMs);
        return SendInput(1, up, size) == 1;
    }
}
"@
}

[uint16]$StartScan = if ($StartKeyVk -eq 0x20) { 0x39 } else { 0x1C }
$FloorEnvs = $TrainingEnvs - $BossEnvs
$GameProcs = @{}
$Respawns = @{}

function Send-ScanKey([System.Diagnostics.Process]$Proc, [uint16]$Scan, [bool]$Extended, [int]$WaitAfterMs) {
    for ($retry = 0; $retry -lt 10 -and -not $Proc.HasExited; $retry++) {
        $Window = [NativeInput]::FindWindowByPid([uint32]$Proc.Id)
        if ($Window -eq [IntPtr]::Zero) { Start-Sleep -Milliseconds 150; continue }
        [NativeInput]::FocusWindow($Window)
        Start-Sleep -Milliseconds 150
        if ([NativeInput]::IsForeground($Window) -and [NativeInput]::TapScanCode($Scan, $Extended, 100)) {
            Start-Sleep -Milliseconds $WaitAfterMs
            return $true
        }
    }
    return $false
}

function Send-MenuSequence([System.Diagnostics.Process]$Proc) {
    for ($attempt = 0; $attempt -lt 24; $attempt++) {
        if ($Proc.HasExited) { return $false }
        if ([NativeInput]::FindWindowByPid([uint32]$Proc.Id) -ne [IntPtr]::Zero) { break }
        Start-Sleep -Milliseconds 500
    }
    Start-Sleep -Milliseconds 4200
    if (-not (Send-ScanKey $Proc $StartScan $false 650)) { return $false }
    if (-not (Send-ScanKey $Proc $StartScan $false 1600)) { return $false }
    if (-not (Send-ScanKey $Proc 0x4D $true 500)) { return $false }
    if (-not (Send-ScanKey $Proc 0x4D $true 500)) { return $false }
    if (-not (Send-ScanKey $Proc $StartScan $false 750)) { return $false }
    return (Send-ScanKey $Proc $StartScan $false 500)
}

function Start-IsaacInstance([int]$Index) {
    $Port = $BasePort + $Index
    $IsBoss = ($Index -lt $TrainingEnvs -and $Index -ge $FloorEnvs)
    $Role = if ($Index -ge $TrainingEnvs) { "EVAL" } elseif ($IsBoss) { "BOSS-ARENA" } else { "FULL-FLOOR" }
    Write-Host "[Launcher] Opening Isaac $($Index + 1)/$LaunchEnvs on port $Port ($Role)."
    $PreviousPort = $env:ISAAC_RL_PORT
    $PreviousBoss = $env:ISAAC_RL_BOSS
    $PreviousFrameRepeat = $env:ISAAC_RL_FRAME_REPEAT
    try {
        $env:ISAAC_RL_PORT = "$Port"
        $env:ISAAC_RL_BOSS = if ($IsBoss) { "1" } else { "0" }
        $env:ISAAC_RL_FRAME_REPEAT = "$FrameRepeat"
        $GameProcs[$Index] = Start-Process -FilePath $ExePath -ArgumentList "--luadebug" -WorkingDirectory $GameDir -PassThru
    } finally {
        $env:ISAAC_RL_PORT = $PreviousPort
        $env:ISAAC_RL_BOSS = $PreviousBoss
        $env:ISAAC_RL_FRAME_REPEAT = $PreviousFrameRepeat
    }

    if ($ManualStart) {
        Write-Host "[Launcher] Start a new run in the Isaac window. Python is waiting on port $Port."
    } elseif (-not (Send-MenuSequence $GameProcs[$Index]) -and -not $GameProcs[$Index].HasExited) {
        Write-Warning "Automatic menu input failed for Isaac on port $Port. Start a run in that window."
    }
}

function Quote-NativeArgument([string]$Value) {
    # Start-Process joins its ArgumentList before invoking the Windows executable.
    $Escaped = $Value -creplace '(\*)"', '$1$1\"' -creplace '(\+)$', '$1$1'
    return '"' + $Escaped + '"'
}

$ReadyFile = Join-Path ([System.IO.Path]::GetTempPath()) ("isaac-rl-" + [guid]::NewGuid() + ".ready")
$Latest = Join-Path $CheckpointDir "ppo_isaac_v5_latest.pt"
$Started = [DateTime]::UtcNow
$Trainer = $null
$ExitCode = 1

try {
    for ($Attempt = 0; $Attempt -le 8; $Attempt++) {
        Remove-Item -LiteralPath $ReadyFile -ErrorAction SilentlyContinue
        $PyArgs = @("-u", $TrainerPath, "--envs", $Envs, "--boss-envs", $BossEnvs,
            "--steps", $Steps, "--port", $BasePort, "--frame-repeat", $FrameRepeat, "--stall-ticks", $StallTicks,
            "--max-run-ticks", $MaxRunTicks, "--checkpoint-dir", $CheckpointDir, "--launcher-ready-file", $ReadyFile)
        if ($EvalSeeds) {
            $PyArgs += @("--eval-seeds", $EvalSeeds, "--eval-every", $EvalEvery, "--eval-max-ticks", $EvalMaxTicks)
        }
        if ($EvalOnly) { $PyArgs += "--eval-only" }
        if ($Attempt -gt 0) {
            $PyArgs += @("--resume", $Latest, "--continue-session")
        } else {
            if ($Fresh) { $PyArgs += "--fresh" }
            if ($FromV2) { $PyArgs += "--from-v2" }
            if ($NoFromV2) { $PyArgs += "--no-from-v2" }
            if ($ResetCritic) { $PyArgs += "--reset-critic" }
        }

        # Keep the trainer's traceback in this console and launch Isaac only
        # after Python has loaded the model and bound the requested ports.
        Write-Host "[Launcher] Initializing PPO with $Python."
        $Arguments = ($PyArgs | ForEach-Object { Quote-NativeArgument $_ }) -join " "
        $Trainer = Start-Process -FilePath $Python -ArgumentList $Arguments -NoNewWindow -PassThru
        $Deadline = [DateTime]::UtcNow.AddMinutes(3)
        while (-not $Trainer.HasExited -and -not (Test-Path -LiteralPath $ReadyFile)) {
            if ([DateTime]::UtcNow -ge $Deadline) { throw "Python did not finish startup within three minutes." }
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-Path -LiteralPath $ReadyFile)) {
            $ExitCode = $Trainer.ExitCode
            if ($ExitCode -ne 0) { Write-Warning "Python exited during startup (code $ExitCode). See the error above." }
            break
        }

        for ($i = 0; $i -lt $LaunchEnvs -and -not $Trainer.HasExited; $i++) {
            if (-not $GameProcs.ContainsKey($i)) { Start-IsaacInstance $i }
        }

        while (-not $Trainer.HasExited) {
            for ($i = 0; $i -lt $LaunchEnvs -and -not $Trainer.HasExited; $i++) {
                $Proc = $GameProcs[$i]
                if ($Proc.HasExited) {
                    # Python can still be shutting down after releasing its clients.
                    if ($Trainer.WaitForExit(2000)) { break }
                    Write-Warning "Isaac on port $($BasePort + $i) exited with code $($Proc.ExitCode)."
                    $Respawns[$i] = 1 + [int]$Respawns[$i]
                    if ($Respawns[$i] -gt 3) {
                        throw "Isaac on port $($BasePort + $i) exited repeatedly. Check the game log."
                    }
                    Start-IsaacInstance $i
                }
            }
            Start-Sleep -Milliseconds 500
        }

        $ExitCode = $Trainer.ExitCode
        if ($ExitCode -eq 0) {
            Write-Host "[Launcher] Training finished. Closing the Isaac instances started by this launcher."
            break
        }
        Write-Warning "Python exited with code $ExitCode. See the error above."
        if ($Attempt -eq 8 -or $EvalOnly -or -not (Test-Path -LiteralPath $Latest) -or
            (Get-Item -LiteralPath $Latest).LastWriteTimeUtc -lt $Started) { break }

        Write-Host "[Launcher] Resuming $Latest in five seconds."
        Start-Sleep -Seconds 5
    }
}
finally {
    foreach ($Proc in (@($Trainer) + @($GameProcs.Values))) {
        if (-not $Proc) { continue }
        try {
            if (-not $Proc.HasExited) { $Proc.Kill() }
        } catch {
            if (-not $Proc.HasExited) { Write-Warning "Could not stop process $($Proc.Id): $_" }
        } finally {
            $Proc.Dispose()
        }
    }
    Remove-Item -LiteralPath $ReadyFile -ErrorAction SilentlyContinue
}
exit $ExitCode
