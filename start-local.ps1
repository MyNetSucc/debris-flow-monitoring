param(
    [int]$DockerWaitSeconds = 120,
    [int]$HealthWaitSeconds = 60
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$webPort = if ($env:PORT) { $env:PORT } else { "8000" }
$promPort = if ($env:PROMETHEUS_PORT) { $env:PROMETHEUS_PORT } else { "9090" }
$healthUrl = "http://localhost:$webPort/healthz"

function Test-DockerReady {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        docker info *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prev
    }
}

Push-Location $PSScriptRoot
try {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Error "[ERROR] 找不到 docker 指令，請先安裝並啟動 Docker Desktop。"
        exit 1
    }

    if (-not (Test-DockerReady)) {
        Write-Host "[WAIT] Docker Engine 尚未啟動，請開啟 Docker Desktop..." -ForegroundColor Yellow
        $deadline = (Get-Date).AddSeconds($DockerWaitSeconds)
        while (-not (Test-DockerReady)) {
            if ((Get-Date) -ge $deadline) {
                Write-Error "[ERROR] 等待 Docker Desktop 超時（${DockerWaitSeconds} 秒），請啟動後重試。"
                exit 1
            }
            Start-Sleep -Seconds 3
        }
    }
    Write-Host "[OK] Docker Engine 已就緒。" -ForegroundColor Green

    # Ensure runtime state directory and initial state/camera_status.json exist.
    $stateDir = Join-Path $PSScriptRoot "state"
    if (-not (Test-Path $stateDir)) {
        New-Item -ItemType Directory -Path $stateDir | Out-Null
    }
    $statusPath = Join-Path $stateDir "camera_status.json"
    if (-not (Test-Path $statusPath)) {
        $demoPath = Join-Path $PSScriptRoot "camera_status_demo.json"
        if (Test-Path $demoPath) {
            Copy-Item $demoPath $statusPath
            Write-Host "[INFO] 找不到 state/camera_status.json，已先由 camera_status_demo.json 建立示範檔。" -ForegroundColor Yellow
        }
    }

    Write-Host "[INFO] 啟動 Docker Compose 服務..." -ForegroundColor Cyan
    docker compose up -d
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[ERROR] docker compose up -d 失敗（exit $LASTEXITCODE）。"
        exit $LASTEXITCODE
    }

    Write-Host "[WAIT] 等待 $healthUrl 回傳 ok..." -ForegroundColor Cyan
    $healthy = $false
    $healthDeadline = (Get-Date).AddSeconds($HealthWaitSeconds)
    while ((Get-Date) -lt $healthDeadline) {
        try {
            $resp = Invoke-WebRequest -UseBasicParsing $healthUrl -TimeoutSec 3
            if ($resp.StatusCode -eq 200 -and $resp.Content.Trim() -eq "ok") {
                $healthy = $true
                break
            }
        } catch {
            # Service still starting
        }
        Start-Sleep -Seconds 2
    }

    if (-not $healthy) {
        Write-Error "[ERROR] 等待 $healthUrl 超時（${HealthWaitSeconds} 秒）。請執行 docker compose logs -f web 排查。"
        exit 1
    }

    Write-Host ""
    Write-Host "=== 容器狀態 ===" -ForegroundColor Cyan
    docker compose ps

    Write-Host ""
    Write-Host "[OK] 服務已啟動並通過健康檢查！" -ForegroundColor Green
    Write-Host "  監控台首頁  : http://localhost:$webPort"
    Write-Host "  健康檢查    : $healthUrl (ok)"
    Write-Host "  Prometheus  : http://localhost:$promPort"
    Write-Host ""
    Write-Host "如需啟動 YOLO 判釋端（本腳本不會自動啟動），請另開終端機執行：" -ForegroundColor Yellow
    Write-Host "  conda activate yolo-ultra"
    Write-Host "  python yolo11m_seg_detectfromcctv_V3.PY --status-json state/camera_status.json"
    Write-Host ""
    Write-Host "停止服務請執行：.\stop-local.ps1"
} finally {
    Pop-Location
}
