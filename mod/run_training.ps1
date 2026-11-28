param(
    [int]$Envs = 8,
    [int]$Steps = 4000000,
    [int]$BasePort = 5555,
    [byte]$StartKeyVk = 0x0D, # 0x0D = Enter, 0x20 = Spacebar
    [switch]$Fresh
)

Add-Type @"
using System;
using System.Runtime.InteropServices;
using System.Threading;

public class NativeInput {
    [DllImport("user32.dll")]
    public static extern bool SetForegroundWindow(IntPtr hWnd);

    [DllImport("user32.dll")]
    private static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);

    private const uint KEYEVENTF_KEYUP = 0x0002;

    public static void TapKey(byte vk, int holdMs = 60) {
        keybd_event(vk, 0, 0, UIntPtr.Zero);
        Thread.Sleep(holdMs);
        keybd_event(vk, 0, KEYEVENTF_KEYUP, UIntPtr.Zero);
    }
}
"@

$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\The Binding of Isaac Rebirth"
$ExePath = Join-Path $GameDir "isaac-ng.exe"
$ModDir  = $PSScriptRoot

$AppIdFile = Join-Path $GameDir "steam_appid.txt"
if (-not (Test-Path $AppIdFile)) {
    "250900" | Out-File -FilePath $AppIdFile -Encoding ascii -NoNewline
}

function Send-MenuSequence([System.Diagnostics.Process]$Proc) {
    # Wait up to 8 seconds for the game window handle to initialize
    for ($attempt = 0; $attempt -lt 16; $attempt++) {
        $Proc.Refresh()
        if ($Proc.HasExited) { return }
        if ($Proc.MainWindowHandle -ne [IntPtr]::Zero) { break }
        Start-Sleep -Milliseconds 500
    }

    # Give the intro animation time to reach the Press Start screen
    Start-Sleep -Milliseconds 2000

    # Start twice -> Right twice -> Enter twice
    [byte[]]$Keys = @($StartKeyVk, $StartKeyVk, 0x27, 0x27, 0x0D, 0x0D)
    foreach ($vk in $Keys) {
        $Proc.Refresh()
        if ($Proc.HasExited -or $Proc.MainWindowHandle -eq [IntPtr]::Zero) { return }
        [NativeInput]::SetForegroundWindow($Proc.MainWindowHandle) | Out-Null
        Start-Sleep -Milliseconds 120
        [NativeInput]::TapKey($vk, 60)
        Start-Sleep -Milliseconds 350
    }
}

function Start-IsaacInstance([int]$Index, [int]$Port) {
    $env:ISAAC_RL_PORT = "$Port"
    Set-Content -Path (Join-Path $ModDir "port.txt") -Value "$Port" -NoNewline
    Write-Host "[Launcher] Spawning Isaac instance $($Index + 1)/$Envs on port $Port..."
    $Proc = Start-Process -FilePath $ExePath -ArgumentList "--luadebug" -WorkingDirectory $GameDir -PassThru
    Send-MenuSequence -Proc $Proc
    return $Proc
}

$PyArgs = @(".\train_ppo.py", "--envs", $Envs, "--steps", $Steps, "--port", $BasePort)
if ($Fresh) { $PyArgs += "--fresh" }

Write-Host "[Launcher] Starting PPO trainer with $Envs instances..." -ForegroundColor Cyan
$Trainer = Start-Process -FilePath "python" -ArgumentList $PyArgs -WorkingDirectory $ModDir -NoNewWindow -PassThru
Start-Sleep -Seconds 3

$GameProcs = @{}
try {
    for ($i = 0; $i -lt $Envs; $i++) {
        $Port = $BasePort + $i
        $GameProcs[$i] = Start-IsaacInstance -Index $i -Port $Port
    }

    Write-Host "[Launcher] All $Envs instances running with crash-watchdog active. Press Ctrl+C to stop." -ForegroundColor Green

    while (-not $Trainer.HasExited) {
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
finally {
    Write-Host "`n[Launcher] Shutting down all Isaac instances..." -ForegroundColor Yellow
    foreach ($p in $GameProcs.Values) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    if ($Trainer -and -not $Trainer.HasExited) {
        Stop-Process -Id $Trainer.Id -Force -ErrorAction SilentlyContinue
    }
}