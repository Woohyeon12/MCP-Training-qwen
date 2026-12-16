param([switch]$NoBrowser, [int]$Port = 8765)
$ErrorActionPreference = 'Stop'
$address = "http://127.0.0.1:$Port"
function Test-KtlChat {
    try { return (Invoke-RestMethod -Uri "$address/api/app" -TimeoutSec 2).app -eq 'ktl-mcp-chat' }
    catch { return $false }
}
if (-not (Test-KtlChat)) {
    $runtime = (Get-Command node.exe -ErrorAction Stop).Source
    $env:KTL_CHAT_PORT = "$Port"
    $logDir = Join-Path ([IO.Path]::GetTempPath()) 'ktl-mcp-chat'
    [IO.Directory]::CreateDirectory($logDir) | Out-Null
    $stdoutFile = Join-Path $logDir "server-$Port.log"
    $stderrFile = Join-Path $logDir "server-$Port.err"
    $proc = Start-Process -FilePath $runtime -ArgumentList @('server.mjs') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdoutFile -RedirectStandardError $stderrFile
    $ready = $false
    foreach ($attempt in 1..40) {
        if (Test-KtlChat) { $ready=$true; break }
        if ($proc.HasExited) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready) { throw "MCP TEST did not start. Check $stderrFile" }
}
if (-not $NoBrowser) { Start-Process $address }
Write-Output $address
