Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Push-Location $PSScriptRoot
try {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Error "[ERROR] 找不到 docker 指令，請確認已安裝 Docker Desktop。"
        exit 1
    }

    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        docker info *> $null
        $dockerExit = $LASTEXITCODE
    } catch {
        $dockerExit = 1
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($dockerExit -ne 0) {
        Write-Error "[ERROR] Docker Engine 未啟動，無法檢查或停止容器。"
        exit 1
    }

    Write-Host "[INFO] 正在停止 Docker Compose 服務..." -ForegroundColor Cyan
    docker compose down
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[ERROR] docker compose down 失敗（exit $LASTEXITCODE）。"
        exit $LASTEXITCODE
    }

    $remaining = @(docker compose ps -a -q | Where-Object { $_ })
    if ($remaining.Count -gt 0) {
        Write-Host "[WARN] 仍有殘留容器：" -ForegroundColor Yellow
        docker compose ps -a
        exit 1
    }

    Write-Host "[OK] 所有服務已停止，無殘留容器。" -ForegroundColor Green
} finally {
    Pop-Location
}
