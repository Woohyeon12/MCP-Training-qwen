param([switch]$NoBrowser, [ValidateRange(1,65535)][int]$Port)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Port')) {
    $config = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot '../config/model.json') | ConvertFrom-Json
    $Port = if ($env:KTL_CHAT_PORT) { [int]$env:KTL_CHAT_PORT } else { $config.chat.port }
}
$address = "http://127.0.0.1:$Port"
$runtime = (Get-Command node.exe -ErrorAction Stop).Source
$release = & $runtime (Join-Path $PSScriptRoot 'ops/release.mjs') id
if ($LASTEXITCODE -ne 0 -or $release -notmatch '^[a-f0-9]{64}$') { throw 'Cannot identify the local release.' }
function Test-KtlChat {
    try { $app = Invoke-RestMethod -Uri "$address/api/app" -TimeoutSec 2 }
    catch { return $false }
    if ($app.app -ne 'ktl-mcp-chat' -or $app.releaseId -ne $release) {
        throw "Port $Port serves a different release or app. Verify this release on a separate port first."
    }
    return $true
}
if (-not (Test-KtlChat)) {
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
