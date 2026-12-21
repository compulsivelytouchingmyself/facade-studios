param(
    [Parameter(Position = 0)]
    [string]$SshCommand = "",
    [string]$SshHost = "",
    [string]$SshPort = ""
)

$ErrorActionPreference = "Stop"

function Resolve-FacadeSshTarget {
    param([string]$Command, [string]$HostName, [string]$Port)

    if (-not $Command -and -not $HostName) {
        Write-Host "Paste the SSH command from your cloud provider." -ForegroundColor Cyan
        Write-Host "Example: ssh -p 12345 root@203.0.113.10 -L 8080:localhost:8080" -ForegroundColor DarkGray
        $Command = Read-Host "SSH command"
    }

    if ($Command) {
        $hostMatch = [regex]::Match($Command, '(?<!\S)([A-Za-z0-9._-]+@[A-Za-z0-9._:-]+)(?!\S)')
        $portMatch = [regex]::Match($Command, '(?:^|\s)-p\s+(\d+)')
        if (-not $hostMatch.Success) {
            throw "I could not find user@host in that SSH command."
        }
        $HostName = $hostMatch.Groups[1].Value
        if ($portMatch.Success) { $Port = $portMatch.Groups[1].Value }
    }

    if (-not $HostName) { $HostName = Read-Host "SSH user@host" }
    if (-not $Port) { $Port = Read-Host "SSH port" }
    if (-not $HostName -or -not $Port) { throw "Both an SSH target and port are required." }
    if ($Port -notmatch '^\d+$') { throw "SSH port must be a number." }

    [pscustomobject]@{ HostName = $HostName; Port = $Port }
}

$target = Resolve-FacadeSshTarget -Command $SshCommand -HostName $SshHost -Port $SshPort
$StudioRoot = Split-Path -Parent $PSScriptRoot
$Archive = Join-Path ([IO.Path]::GetTempPath()) ("facade-studios-" + [guid]::NewGuid().ToString('N') + ".tar.gz")
$RemoteArchive = "/tmp/facade-studios-bundle.tar.gz"
$SshOptions = @('-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6')

try {
    Write-Host "[facade] Packaging the Studio..." -ForegroundColor Cyan
    & tar --exclude='node_modules' --exclude='.git' --exclude='frontend/dist' --exclude='__pycache__' --exclude='backups' --exclude='data' --exclude='renders' --exclude='outputs' --exclude='models' --exclude='*.safetensors' --exclude='*.gguf' -czf $Archive -C $StudioRoot .
    if ($LASTEXITCODE -ne 0) { throw "Packaging failed." }

    Write-Host "[facade] Uploading to $($target.HostName):$($target.Port)..." -ForegroundColor Cyan
    & scp @SshOptions -P $target.Port $Archive "$($target.HostName):$RemoteArchive"
    if ($LASTEXITCODE -ne 0) { throw "Upload failed." }

    Write-Host "[facade] Installing Facade Studios and its model stack..." -ForegroundColor Cyan
    $remoteSetup = "mkdir -p /workspace/h3-studio && tar -xzf $RemoteArchive -C /workspace/h3-studio && rm -f $RemoteArchive && sed -i 's/\r$//' /workspace/h3-studio/deploy/remote_setup_gb10.sh && chmod +x /workspace/h3-studio/deploy/remote_setup_gb10.sh && /workspace/h3-studio/deploy/remote_setup_gb10.sh"
    & ssh @SshOptions -p $target.Port $target.HostName $remoteSetup
    if ($LASTEXITCODE -ne 0) { throw "Remote setup failed." }
}
finally {
    if (Test-Path -LiteralPath $Archive) { Remove-Item -LiteralPath $Archive -Force }
}

Write-Host "[facade] Ready. Opening http://127.0.0.1:7860" -ForegroundColor Green
Write-Host "[facade] Keep this window open; Ctrl+C closes the private tunnel." -ForegroundColor DarkGray
Start-Process "http://127.0.0.1:7860"
& ssh @SshOptions -N -L '7860:127.0.0.1:7860' -p $target.Port $target.HostName

