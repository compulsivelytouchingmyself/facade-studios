param(
    [Parameter(Position = 0)]
    [string]$SshCommand = ""
)

$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "deploy\deploy_gb10.ps1") -SshCommand $SshCommand

