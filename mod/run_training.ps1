param(
    [int]$Envs = 8,
    [int]$Steps = 3000000,
    [int]$BasePort = 5555,
    [switch]$Fresh
)

$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\The Binding of Isaac Rebirth"
$ExePath = Join-Path $GameDir "isaac-ng.exe"
$ModDir  = $PSScriptRoot

# Ensure steam_appid.txt exists so Windows lets you spawn multiple isaac-ng.exe processes directly
$AppIdFile = Join-Path $GameDir "steam_appid.txt"
if (-not (Test-Path $AppIdFile)) {
    "250900" | Out-File -FilePath $AppIdFile -Encoding ascii -NoNewline
}

$PyArgs = @(".\train_ppo.py", "--envs", $Envs, "--steps", $Steps, "--port", $BasePort)
if ($Fresh) { $PyArgs += "--fresh" }

Write-Host "[Launcher] Starting PPO trainer with $Envs instances..." -ForegroundColor Cyan
$Trainer = Start-Process -FilePath "python" -ArgumentList $PyArgs -WorkingDirectory $ModDir -NoNewWindow -PassThru

Start-Sleep -Seconds 2

$GameProcs = @()
try {
    for ($i = 0; $i -lt $Envs; $i++) {
        $Port = $BasePort + $i
        # If your Lua mod reads port.txt or an env var on startup, write/set it right before launch:
        $env:ISAAC_RL_PORT = "$Port"
        Set-Content -Path (Join-Path $ModDir "port.txt") -Value "$Port" -NoNewline

        Write-Host "[Launcher] Spawning Isaac instance $($i + 1)/$Envs on port $Port..."
        $Proc = Start-Process -FilePath $ExePath -ArgumentList "--luadebug" -WorkingDirectory $GameDir -PassThru
        $GameProcs += $Proc

        # Stagger launches so each client claims its port cleanly before the next starts
        Start-Sleep -Milliseconds 1500
    }

    Write-Host "[Launcher] All $Envs instances running. Press Ctrl+C to stop and clean up." -ForegroundColor Green
    $Trainer.WaitForExit()
}
finally {
    Write-Host "`n[Launcher] Shutting down all Isaac instances..." -ForegroundColor Yellow
    foreach ($p in $GameProcs) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
    if ($Trainer -and -not $Trainer.HasExited) {
        Stop-Process -Id $Trainer.Id -Force -ErrorAction SilentlyContinue
    }
}