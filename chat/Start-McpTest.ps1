param([switch]$NoBrowser, [ValidateRange(1,65535)][int]$Port, [switch]$Setup)
$ErrorActionPreference = 'Stop'
if ($Setup) {
    Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
    try { $dataRelease = & (Join-Path $PSScriptRoot 'ops/setup.ps1') -NoBrowser:$NoBrowser }
    finally { Pop-Location }
    Write-Host '[4/4] KTL 연결과 MCP TEST 확인'
}
if (-not $PSBoundParameters.ContainsKey('Port')) {
    $config = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot '../config/model.json') | ConvertFrom-Json
    $Port = if ($env:KTL_CHAT_PORT) { [int]$env:KTL_CHAT_PORT } else { $config.chat.port }
}
$address = "http://127.0.0.1:$Port"
$runtime = (Get-Command node.exe -ErrorAction Stop).Source
$appId = & $runtime (Join-Path $PSScriptRoot 'ops/release.mjs') app-id
if ($LASTEXITCODE -ne 0 -or $appId -notmatch '^[a-f0-9]{64}$') { throw 'Cannot identify the local app.' }
function Test-KtlChat {
    try { $app = Invoke-RestMethod -Uri "$address/api/app" -MaximumRedirection 0 -TimeoutSec 2 }
    catch {
        if ($_.Exception.Response) { throw "포트 $Port 사용 중입니다. KTL_CHAT_PORT를 변경하세요." }
        return $false
    }
    if ($app.app -ne 'ktl-mcp-chat' -or $app.appId -ne $appId) {
        throw "다른 앱 또는 설정에서 포트 $Port 사용 중입니다. 기존 앱을 종료하거나 KTL_CHAT_PORT를 변경하세요."
    }
    return $true
}
$proc = $null
if (-not (Test-KtlChat)) {
    if ($Setup) {
        & $runtime (Join-Path $PSScriptRoot 'ops/release.mjs') $env:KTL_RELEASE_MODE | Out-Host
        if ($LASTEXITCODE -ne 0) {
            throw 'KTL 서버 코드 준비 실패. SSH 키와 호스트 신뢰 등록, 서버 경로 및 배포 권한을 확인하세요.'
        }
    }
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
    if (-not $ready) {
        if (-not $proc.HasExited) { $proc.Kill() }
        throw "MCP TEST did not start. Check $stderrFile"
    }
}
if ($Setup) {
    try {
        $info = Invoke-RestMethod -Uri "$address/api/status" -MaximumRedirection 0 -TimeoutSec 60
        if (-not $info.ok -or $info.coverage.release -ne $dataRelease) {
            throw 'PC와 서버의 자료 버전이 일치하지 않습니다. 실행 중인 앱과 데이터 경로를 확인하세요.'
        }
        if ($info.model_state -in 'busy','loading','waiting_gpu') {
            Write-Warning "35B 모델 준비 대기 중 ($($info.model_state))"
        } elseif ($info.model_state -ne 'ready' -or -not $info.model_worker.resident) {
            throw 'KTL의 35B 상주 워커, 소켓 경로 및 KTL_CHAT_MODEL_ID를 확인하세요.'
        }
    } catch {
        if ($proc -and -not $proc.HasExited) { $proc.Kill() }
        throw "MCP 연결 검사 실패. $($_.Exception.Message)"
    }
}
if (-not $NoBrowser) { Start-Process $address }
Write-Output $address
