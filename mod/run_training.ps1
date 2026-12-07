param(
    [int]$Envs = 12,
    [int]$BossEnvs = 0,
    [int]$Steps = 4000000,
    [int]$BasePort = 5555,
    [byte]$StartKeyVk = 0x0D, # 0x0D = Enter (scan 0x1C), 0x20 = Spacebar (scan 0x39)
    [switch]$Fresh,
    [switch]$NoFromV2,
    [switch]$ResetCritic
)

$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\The Binding of Isaac Rebirth"
$ExePath = Join-Path $GameDir "isaac-ng.exe"
$ModDir  = $PSScriptRoot
$CkptDir = Join-Path $ModDir "checkpoints"

$AppIdFile = Join-Path $GameDir "steam_appid.txt"
if (-not (Test-Path $AppIdFile)) {
    "250900" | Out-File -FilePath $AppIdFile -Encoding ascii -NoNewline
}

$LauncherScript = {
    param($GameDir, $ExePath, $ModDir, $Envs, $BossEnvs, $BasePort, $StartKeyVk)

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
    [DllImport("user32.dll")] public static extern uint MapVirtualKey(uint uCode, uint uMapType);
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

    public static void TapScanCode(ushort scanCode, bool extended, int holdMs = 100) {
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

        SendInput(1, down, size);
        Thread.Sleep(holdMs);
        SendInput(1, up, size);
    }
}
"@

    [ushort]$StartScan = if ($StartKeyVk -eq 0x20) { 0x39 } else { 0x1C }
    [int]$SafeBoss = [Math]::Max(0, [Math]::Min($BossEnvs, $Envs))
    [int]$FloorEnvs = $Envs - $SafeBoss
    [int]$BossStartPort = $BasePort + $FloorEnvs

    function Send-ScanKey([System.Diagnostics.Process]$Proc, [ushort]$Scan, [bool]$Extended, [int]$WaitAfterMs = 500) {
        if ($Proc.HasExited) { return $false }

        $hWnd = [IntPtr]::Zero
        for ($retry = 0; $retry -lt 10; $retry++) {
            $hWnd = [NativeInput]::FindWindowByPid([uint32]$Proc.Id)
            if ($hWnd -ne [IntPtr]::Zero) { break }
            Start-Sleep -Milliseconds 150
        }
        if ($hWnd -eq [IntPtr]::Zero) { return $false }

        [NativeInput]::FocusWindow($hWnd)
        Start-Sleep -Milliseconds 120
        [NativeInput]::TapScanCode($Scan, $Extended, 100)
        Start-Sleep -Milliseconds $WaitAfterMs
        return $true
    }

    function Send-MenuSequence([System.Diagnostics.Process]$Proc) {
        for ($attempt = 0; $attempt -lt 24; $attempt++) {
            if ($Proc.HasExited) { return }
            if ([NativeInput]::FindWindowByPid([uint32]$Proc.Id) -ne [IntPtr]::Zero) { break }
            Start-Sleep -Milliseconds 500
        }

        Start-Sleep -Milliseconds 4200

        if (-not (Send-ScanKey $Proc $StartScan $false 650)) { return }
        if (-not (Send-ScanKey $Proc $StartScan $false 1600)) { return }

        if (-not (Send-ScanKey $Proc 0x4D $true 500)) { return }
        if (-not (Send-ScanKey $Proc 0x4D $true 500)) { return }

        if (-not (Send-ScanKey $Proc $StartScan $false 750)) { return }
        Send-ScanKey $Proc $StartScan $false 500 | Out-Null
    }

    function Start-IsaacInstance([int]$Index, [int]$Port) {
        $IsBoss = ($Index -ge $FloorEnvs)
        $env:ISAAC_RL_PORT = "$Port"
        $env:ISAAC_RL_BOSS = if ($IsBoss) { "1" } else { "0" }
        $env:ISAAC_RL_BOSS_START_PORT = "$BossStartPort"
        Set-Content -Path (Join-Path $ModDir "port.txt") -Value "$Port" -NoNewline

        $RoleTag = if ($IsBoss) { "BOSS-ARENA" } else { "FULL-FLOOR" }
        Write-Host "[Launcher] Spawning Isaac instance $($Index + 1)/$Envs on port $Port ($RoleTag)..."
        $Proc = Start-Process -FilePath $ExePath -ArgumentList "--luadebug" -WorkingDirectory $GameDir -PassThru
        Send-MenuSequence -Proc $Proc
        return $Proc
    }

    Start-Sleep -Seconds 3

    $GameProcs = @{}
    for ($i = 0; $i -lt $Envs; $i++) {
        $Port = $BasePort + $i
        $GameProcs[$i] = Start-IsaacInstance -Index $i -Port $Port
        Start-Sleep -Milliseconds 1500
    }

    Write-Host "[Launcher] All $Envs instances launched ($FloorEnvs full-floor, $SafeBoss boss-arena). Watchdog active." -ForegroundColor Green

    while ($true) {
        Start-Sleep -Seconds 5
        for ($i = 0; $i -lt $Envs; $i++) {
            $p = $GameProcs[$i]
            if ($null -eq $p -or $p.HasExited) {
                $Port = $BasePort + $i
                Write-Host "[Watchdog] Instance $($i + 1) (port $Port) exited; respawning..." -ForegroundColor Yellow
                $GameProcs[$i] = Start-IsaacInstance -Index $i -Port $Port
            }
        }
    }
}

$Job = Start-Job -ScriptBlock $LauncherScript -ArgumentList $GameDir, $ExePath, $ModDir, $Envs, $BossEnvs, $BasePort, $StartKeyVk

try {
    $Attempt = 0
    $MaxRestarts = 8

    while ($Attempt -le $MaxRestarts) {
        $PyArgs = @(".\train_ppo.py", "--envs", $Envs, "--boss-envs", $BossEnvs, "--steps", $Steps, "--port", $BasePort)

        if ($Attempt -eq 0) {
            if ($Fresh) {
                $PyArgs += "--fresh"
            } elseif (-not $NoFromV2) {
                $PyArgs += "--from-v2"
            }
            if ($ResetCritic) { $PyArgs += "--reset-critic" }
        } else {
            $LatestCkpt = Join-Path $CkptDir "ppo_isaac_v3_latest.pt"
            if (-not (Test-Path $LatestCkpt)) {
                $LatestCkpt = Join-Path $CkptDir "ppo_isaac_v3_best.pt"
            }
            if (Test-Path $LatestCkpt) {
                Write-Host "[Launcher] Auto-resuming from $LatestCkpt (restart #$Attempt)..." -ForegroundColor Yellow
                $PyArgs += @("--resume", $LatestCkpt)
            }
        }

        Write-Host "[Launcher] Starting PPO trainer with $Envs instances ($BossEnvs boss-arena)..." -ForegroundColor Cyan
        & python @PyArgs
        $ExitCode = $LASTEXITCODE

        if ($ExitCode -eq 0) {
            Write-Host "[Launcher] PPO trainer completed cleanly." -ForegroundColor Green
            break
        }

        $Attempt++
        if ($Attempt -gt $MaxRestarts) {
            Write-Host "[Launcher] Max auto-restarts ($MaxRestarts) reached; stopping." -ForegroundColor Red
            break
        }

        Write-Host "[Launcher] Trainer exited unexpectedly (code $ExitCode). Restarting in 5 seconds..." -ForegroundColor Yellow
        Start-Sleep -Seconds 5
    }
}
finally {
    Write-Host "`n[Launcher] Stopping background watchdog and closing all Isaac instances..." -ForegroundColor Yellow
    Stop-Job -Job $Job -ErrorAction SilentlyContinue
    Remove-Job -Job $Job -Force -ErrorAction SilentlyContinue
    Get-Process -Name "isaac-ng" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
}