param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$file = Join-Path $root '.env'

function Install-KtlRuntime([string]$Package) {
    if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        throw "WinGet이 없습니다. $Package 설치 후 다시 실행하세요."
    }
    Write-Host "WinGet으로 $Package 설치 중"
    & winget.exe install --source winget --exact --id $Package | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Package 설치를 완료하지 못했습니다." }
}

function Find-KtlPython {
    if ($env:PYTHON_EXE) {
        $path = (Get-Item -LiteralPath $env:PYTHON_EXE).FullName
        & $path -I -c 'import sys, sqlite3, venv; sys.exit(sys.version_info[:2] != (3, 12))'
        if ($LASTEXITCODE -ne 0) { throw 'PYTHON_EXE에 Python 3.12 실행 파일을 지정하세요.' }
        return $path
    }
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $path = & py.exe -3.12 -I -c 'import sys; print(sys.executable)'
        if ($LASTEXITCODE -eq 0) { return $path }
    }
    $paths = @(
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
        "$env:ProgramFiles\Python312\python.exe"
        (Get-Command python.exe -All -ErrorAction SilentlyContinue).Source
    )
    foreach ($path in $paths) {
        if ($path -and $path -notlike '*\WindowsApps\python.exe' -and (Test-Path -LiteralPath $path)) {
            & $path -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'
            if ($LASTEXITCODE -eq 0) { return $path }
        }
    }
}

function Test-KtlNode {
    if (-not (Get-Command node.exe -ErrorAction SilentlyContinue)) { return $false }
    $version = & node.exe -p 'process.versions.node'
    return $LASTEXITCODE -eq 0 -and [version]$version -ge [version]'22.12.0'
}

if (-not (Test-Path -LiteralPath $file)) {
    Copy-Item -LiteralPath (Join-Path $root '.env.example') -Destination $file
    if ($NoBrowser) { throw "$file 설정을 저장한 뒤 다시 실행하세요." }
    Start-Process notepad.exe -ArgumentList ('"' + $file + '"')
    [void](Read-Host '메모장에서 데이터 경로와 SSH 설정을 저장한 뒤 여기에 Enter를 누르세요')
}

Write-Host '[1/4] PC 설정과 자료 확인'
$allowed = 'MCP_DATA_DIR','MCP_FINANCE_CHECKS','KTL_CHAT_PORT','KTL_SSH_HOST',
           'KTL_CHAT_REMOTE_DIR','KTL_CHAT_REMOTE_PYTHON','KTL_RELEASE_MODE','PYTHON_EXE'
$seen = @{}
foreach ($line in Get-Content -LiteralPath $file -Encoding UTF8) {
    if ($line -match '^\s*(#|$)') { continue }
    $key, $value = $line.Trim() -split '=', 2
    if ($null -eq $value -or $key -notin $allowed -or $seen.ContainsKey($key)) {
        throw '.env에 알 수 없는 항목, 잘못된 형식 또는 중복 항목이 있습니다. .env.example과 비교하세요.'
    }
    $seen[$key] = $true
    [Environment]::SetEnvironmentVariable($key, [Environment]::ExpandEnvironmentVariables($value.Trim().Trim('"')), 'Process')
}
if ($env:KTL_RELEASE_MODE -cnotin 'deploy','verify') { throw 'KTL_RELEASE_MODE는 deploy 또는 verify입니다.' }
if ($env:KTL_CHAT_PORT -notmatch '^\d{1,5}$' -or [int]$env:KTL_CHAT_PORT -lt 1 -or [int]$env:KTL_CHAT_PORT -gt 65535) {
    throw 'KTL_CHAT_PORT는 1~65535 사이의 정수여야 합니다.'
}
if (-not $env:KTL_SSH_HOST) { throw 'KTL_SSH_HOST에 SSH 별칭을 설정하세요.' }
if (-not $env:MCP_DATA_DIR -or -not (Test-Path -LiteralPath $env:MCP_DATA_DIR -PathType Container)) {
    throw 'MCP_DATA_DIR에 test.sqlite가 있는 폴더를 지정하세요.'
}
$tools = (Get-Content -LiteralPath (Join-Path $root 'config/tools.json') -Raw -Encoding UTF8 | ConvertFrom-Json).tools
$env:MCP_DATA_DIR = (Resolve-Path -LiteralPath $env:MCP_DATA_DIR).Path
$db = Join-Path $env:MCP_DATA_DIR $tools.database
if (-not (Test-Path -LiteralPath $db -PathType Leaf)) { throw "필수 자료가 없습니다. $db" }
if ($env:MCP_FINANCE_CHECKS) {
    $env:MCP_FINANCE_CHECKS = (Resolve-Path -LiteralPath $env:MCP_FINANCE_CHECKS).Path
} elseif (Test-Path -LiteralPath (Join-Path $env:MCP_DATA_DIR $tools.companies)) {
    $checks = Join-Path $env:MCP_DATA_DIR $tools.finance_checks
    if (-not (Test-Path -LiteralPath $checks -PathType Leaf)) {
        throw "기업 자료 검증 파일이 없습니다. $checks 또는 MCP_FINANCE_CHECKS 경로를 확인하세요."
    }
}
if (-not (Get-Command ssh.exe -ErrorAction SilentlyContinue)) {
    throw 'Windows 선택적 기능에서 OpenSSH 클라이언트를 설치하세요.'
}

Write-Host '[2/4] Node.js와 Python 가상환경 준비'
if (-not (Test-KtlNode)) {
    Install-KtlRuntime 'OpenJS.NodeJS.LTS'
    $env:Path = "$env:ProgramFiles\nodejs;$env:Path"
    if (-not (Test-KtlNode)) { throw 'Node.js 22.12 이상을 설치하고 다시 실행하세요.' }
}
$venv = Join-Path $root '.venv'
$env:KTL_LOCAL_PYTHON = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $env:KTL_LOCAL_PYTHON)) {
    $python = Find-KtlPython
    if (-not $python) {
        Install-KtlRuntime 'Python.Python.3.12'
        $python = Find-KtlPython
    }
    if (-not $python) { throw '.env의 PYTHON_EXE에 Python 3.12 실행 파일을 지정하세요.' }
    & $python -I -m venv $venv | Out-Host
    if ($LASTEXITCODE -ne 0) { throw '저장소의 .venv 생성에 실패했습니다.' }
}
& $env:KTL_LOCAL_PYTHON -I -c 'import sys, sqlite3; sys.exit(sys.version_info[:2] != (3, 12))'
if ($LASTEXITCODE -ne 0) { throw '.venv에 SQLite를 지원하는 Python 3.12가 필요합니다.' }
& $env:KTL_LOCAL_PYTHON -I -m pip install --disable-pip-version-check --quiet XlsxWriter==3.2.9 | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Excel 모듈 설치에 실패했습니다. pip 연결을 확인하세요.' }

Write-Host '[3/4] 읽기 전용 데이터 연결 검사'
$reader = Join-Path $root 'chat/sources/local_data.py'
$result = '{"id":1,"name":"coverage","args":{}}' | & $env:KTL_LOCAL_PYTHON -I -B -X utf8 $reader
if ($LASTEXITCODE -ne 0) { throw "자료 형식과 읽기 권한을 확인하세요. $db" }
$data = ($result | ConvertFrom-Json).data
if (-not $data.read_only -or -not $data.rows[0].release) { throw 'SQLite 수록 범위를 확인하지 못했습니다.' }
if ($data.rows[0].business_error) { throw '기업 DB와 재무 검증 파일의 버전 및 경로를 확인하세요.' }
if (-not $data.rows[0].business) { Write-Warning '기업 DB가 없어 기업 재무 조회가 제한됩니다.' }
return $data.rows[0].release
