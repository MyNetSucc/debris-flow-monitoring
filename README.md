# 🌊 土石流即時監測系統 | Debris Flow Monitoring System

[![CI/CD](https://github.com/MyNetSucc/debris-flow-monitoring/actions/workflows/ci-cd.yml/badge.svg?branch=main)](https://github.com/MyNetSucc/debris-flow-monitoring/actions/workflows/ci-cd.yml)
[![Docker Hub](https://img.shields.io/docker/v/ymc0/debris-flow-monitoring?sort=semver&label=Docker%20Hub)](https://hub.docker.com/r/ymc0/debris-flow-monitoring)
[![Docker Pulls](https://img.shields.io/docker/pulls/ymc0/debris-flow-monitoring)](https://hub.docker.com/r/ymc0/debris-flow-monitoring)
[![GitHub Pages Demo](https://img.shields.io/badge/GitHub%20Pages-Live%20Demo-0284c7)](https://mynetsucc.github.io/debris-flow-monitoring/)

以 **YOLO11-seg** 對全臺土石流觀測站的 CCTV 影像進行即時分割判釋，並透過 **FastAPI**、**零外部 CDN 單檔值班監控台**與 **Prometheus** 提供即時監測、處置紀錄、健康度檢查與告警能力。

---

## 目錄

- [專案簡介](#專案簡介)
- [燈號判釋規則](#燈號判釋規則)
- [系統架構](#系統架構)
- [快速開始](#快速開始)
- [值班監控台與公開展示版](#值班監控台與公開展示版)
- [API 端點](#api-端點)
- [監控與告警Prometheus](#監控與告警prometheus)
- [CI/CD 與 Docker Hub](#cicd-與-docker-hub)
- [目錄結構](#目錄結構)
- [設定與機密安全提醒](#設定與機密安全提醒)
- [已知事項](#已知事項)

---

## 專案簡介

本系統分成兩個可獨立運作的層次：

1. **本機判釋端（GPU 建議）**：`yolo11m_seg_detectfromcctv_V3.PY` 以多執行緒抓取 CCTV 畫面（支援 iframe 與 `data:image` base64），執行 YOLO11-seg 影像分割並將結果寫入本機 JSON / 影像 / CSV / JSONL。
2. **容器化網頁服務與監控**：`server.py`（FastAPI）僅負責讀取判釋結果、提供 API、值班監控台（`web_gis/console.html`）與 Prometheus 指標；透過 `Dockerfile` 與 `compose.yaml` 即可一鍵啟動 `web` 與 `prometheus` 服務。

模型判釋對應的四類目標：

| 英文代碼 | 中文名稱 | 說明 |
|---|---|---|
| `clear_water` | 清水 | 正常水流 |
| `muddy_water` | 混濁水 | 濁流、含砂量升高 |
| `debris_flow` | 土石流 | 土石流主體 |
| `large_rock` | 大型岩塊 | 大型岩塊及其移動徵兆 |

---

## 燈號判釋規則

| 燈號 | 判定條件 |
|:---:|---|
| 🟢 綠燈 | 有清水，或沒有混濁水也沒有土石流 |
| 🟡 黃燈 | 混濁水佔優勢（比例或信心值高過清水） |
| 🔴 紅燈 | **已經處於黃燈**時，再偵測到土石流或大型岩塊移動 |

- **紅燈維持 24 小時（`HOLD_RED_SEC`）**：觸發紅燈後會鎖定一天，期間不會被其他判定覆蓋。
- **「兩段式」轉紅是刻意設計，不是 bug**：從綠燈直接看到土石流時，該輪只會先進黃燈，需要連續兩輪才會升級為紅燈。這是為了避免單一張雜訊畫面就鎖定長達 24 小時的紅燈警報，並與 `MOVE_CONSEC=3`、`MIN_YELLOW_SEC`、`YELLOW_CLEAR_SEC` 共同構成遲滯（hysteresis）防護。
- 離線版 `debris_offline_inference.py` 採「一偵測到即轉紅」，兩者差異屬已知且刻意設計，**請勿為了「一致」而修改其中一邊**。

---

## 系統架構

```mermaid
flowchart LR
    CCTV["土石流觀測站 CCTV"] -->|Selenium 抓圖| DET["判釋器\nyolo11m_seg_detectfromcctv_V3.PY"]

    subgraph Runtime["執行期檔案（不進 git）"]
        STATUS["camera_status.json"]
        ALERT["alert_state.json"]
        IMGS["saved_images/"]
        LOGS["logs/\nmetrics/*.csv, events.jsonl, acks.jsonl"]
    end

    DET --> STATUS
    DET --> ALERT
    DET --> IMGS
    DET --> LOGS

    STATUS --> API["網頁伺服器\nserver.py (FastAPI :8000)"]
    IMGS --> API
    LOGS --> API

    API -->|"GET /"| UI["值班監控台\nweb_gis/console.html"]
    API -->|"GET /metrics (15s)"| PROM["Prometheus (:9090)\nmonitoring/alerts.yml"]
    API -.->|"POST /api/acks"| LOGS

```

---

## 快速開始

### 方式一：Docker Compose（推薦，含 Web + Prometheus）

> **注意**：`web` 容器以非 root 使用者（uid 10001）執行。Linux 主機上掛載的 `./saved_images`、`./logs` 目錄需讓 uid 10001 可寫（例如 `chown -R 10001:10001 saved_images logs`）；Windows Docker Desktop 通常不受影響。
>
> **注意**：狀態檔改以**目錄**掛載（`./state:/app/state`，容器內路徑由 `CAMERA_STATUS_FILE=/app/state/camera_status.json` 指定）。判釋端以 `os.replace` 原子置換 `camera_status.json` 會換 inode，舊的單檔 bind mount 在 Linux 上會永遠讀到舊檔。既有部署遷移：把主機上的 `camera_status.json`（與 `alert_state.json`）移入 `state/` 目錄即可；判釋端啟動時以 `--status-json state/camera_status.json` 指向新位置。
>
> **注意**：`GET /api/cctv` 與 `GET /cctv.json` 預設**不回傳影像連結網址**（僅站名、縣市、行政區、地點、經緯度），CORS 預設不開放跨來源。監控台即時影像走 `camera_status.json` 的相對路徑，不受影響；若確需完整欄位，設 `EXPOSE_CCTV_URLS=1`，跨來源呼叫設 `CORS_ORIGINS`（逗號分隔白名單）。

```bash
# 1. 準備 state 目錄（測試用可先複製 demo 檔；既有部署改移入真實檔案）
mkdir -p state && cp camera_status_demo.json state/camera_status.json
# Windows PowerShell：New-Item -ItemType Directory -Force state; Copy-Item camera_status_demo.json state/camera_status.json

# 2. 建置並啟動 web 與 prometheus
docker compose up -d --build

# 3. 檢查容器健康狀態
docker compose ps
```

啟動後可存取：

| 服務 | 網址 | 用途 |
|---|---|---|
| 值班監控台 | http://localhost:8000/ | 主要網頁介面（可改接 `?demo=1`） |
| 存活探針 | http://localhost:8000/healthz | 回傳 `ok` |
| Prometheus 指標 | http://localhost:8000/metrics | Prometheus text exposition 格式 |
| API 文件 | http://localhost:8000/docs | FastAPI Swagger UI |
| Prometheus | http://localhost:9090/ | Targets、查詢、Alerts 狀態 |

停止與清理（若剛剛使用暫存 demo 檔，記得一併移除）：

```bash
docker compose down
rm -f state/camera_status.json
```

### 方式二：本機開發

#### 1. 網頁儀表板與測試

```bash
pip install -r requirements.txt
python server.py
# 開啟 http://localhost:8000/
```

執行單元與煙霧測試（需另裝 `pytest`、`httpx`）：

```bash
pip install pytest httpx
python -m pytest -v tests/test_server.py
```

#### 2. 本機 YOLO 判釋端（建議使用 GPU）

```bash
pip install -r requirements-detector.txt
```

> ⚠️ **請手動安裝 CUDA 版 PyTorch，勿讓 pip 順手覆蓋**：PyPI 的 `torch` 常為 CPU-only 版本，會覆蓋原有 CUDA 環境並造成 `torch.cuda.is_available()` 為 `False`。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

執行判釋程式（需自備 `weights/yolo11m-seg.pt` 與 `cctv.json`）：

```bash
python yolo11m_seg_detectfromcctv_V3.PY                          # 預設啟動
python yolo11m_seg_detectfromcctv_V3.PY --focus 集來下游攝影機   # 只看特定測站
python yolo11m_seg_detectfromcctv_V3.PY --threads 8              # 調整並行數
python yolo11m_seg_detectfromcctv_V3.PY --interval 2.0           # 調整偵測間隔
python yolo11m_seg_detectfromcctv_V3.PY --conf 0.6               # 調整信心門檻
```

紅燈／黃燈測站會自動提高偵測頻率（紅 > 黃 > 綠）。

**ChromeDriver 說明**：專案未內建 `chromedriver`，`create_driver()` 會交給 Selenium Manager（`selenium >= 4.6`）自動抓取對應版本並快取；若自行放置於 `chromedriver-win64/chromedriver.exe` 則會優先採用。

---

## 值班監控台與公開展示版

值班監控台位於 [web_gis/console.html](web_gis/console.html)，採**單檔、零外部 CDN 依賴**設計（內建離線 SVG 台灣測站地圖與系統字體堆疊，無需連線 Google Fonts、jsDelivr 或外部圖磚）：

- **頂部總覽**：顯示攝影機總數、紅／黃／停更／綠燈數量（點擊即篩選）、最後推論時間與資料新鮮度提示（`資料即時` ≤ 5 分／`資料稍舊` 5–30 分／`超過 30 分未更新` > 30 分）。
- **攝影機卡片與紅燈置頂**：依 `現正紅燈 → 鎖定中紅燈 → 離線/失敗 → 黃燈 → 慢回報 → 綠燈` 排序，顯示中文分類結果摘要（如 `土石流 40.2% · 濁水 19.6%`）與更新時間。
- **事件清單與處置紀錄（ack）**：顯示近期燈號轉換與各站 `未確認`／`✓ 已確認`／`⊘ 已解除` 狀態；確認／解除需署名與選擇原因，寫入 `logs/acks.jsonl`（只增不刪）。
  - *注意：「解除鎖定」只影響網頁呈現與留下紀錄，不會解除偵測端的 24 小時 hold。*
- **紅燈生命週期區分**：透過 `redSince` / `redHoldUntil` 區分「現正發生」與「鎖定中」，避免早上發生的事件整天閃爍造成警報疲勞。
- **故障偵測**：結合 `download_fail` 事件與各站回報間隔倍數判定；若超過 90% 測站同時無回報，改判定為偵測程式未運行並只顯示一則系統提示。
- **深色／亮色對比與響應式**：深色預設（文字與狀態色對比皆 ≥ WCAG AA），支援 `<= 1100px` 手機單欄底部頁籤（警報／地圖／詳情）與精簡總覽列。

### 公開展示版（Demo Mode）

- 線上展示：https://mynetsucc.github.io/debris-flow-monitoring/ （透過 [index.html](index.html) 導向 `web_gis/console.html?demo=1`）
- 讀取 [web_gis/demo/demo-data.json](web_gis/demo/demo-data.json) 與 `saved_images/demo/` 合成影像，**完全不呼叫 `/api/*`**。
- 所有測站名稱、行政區、座標皆為虛構，並附帶不可關閉的「展示資料 · 非即時監測」橫幅、頁首 `示範資料` 徽章與 `【展示版】` 標題前綴。

---

## API 端點

| 端點 | 用途 |
|---|---|
| `GET /` | 提供值班監控台（`web_gis/console.html`） |
| `GET /healthz` | 輕量存活探針，回傳 `ok` |
| `GET /metrics` | Prometheus 指標（`text/plain; version=0.0.4; charset=utf-8`） |
| `GET /api/health` | 伺服器詳細健康狀態（JSON） |
| `GET /api/stats` | 上傳與同步統計 |
| `GET /camera_status.json` / `GET /api/status` | 各站即時狀態（缺檔時退回 `camera_status_demo.json`） |
| `GET /cctv.json` / `GET /api/cctv` | 攝影機清單，預設不含影像連結網址（`EXPOSE_CCTV_URLS=1` 才回完整欄位；缺檔時退回 `cctv_demo.json`） |
| `GET /api/metrics/{站名}` | 該站近 24 小時逐幀紀錄（超量自動降採樣並保留燈號轉換點） |
| `GET /api/events` | 燈號轉換歷史 + 各站最近一次影像抓取失敗（尾端讀取 `events.jsonl`） |
| `GET /api/acks` | 各站目前處置狀態 |
| `POST /api/acks` | 記錄確認／取消／解除，需帶 `by`、`reason` 與 `X-API-Key`（`ACK_API_KEY`，未設定時沿用 `SYNC_API_KEY`） |
| `POST /api/sync/status` / `POST /api/sync/image` / `POST /api/cleanup` | 同步端點（原供 Render 雲端同步，現保留備用；本機部署可不使用。需 `X-API-Key` 驗證，`SYNC_API_KEY` 亦供 `POST /api/acks` 認證 fallback） |

---

## 監控與告警（Prometheus）

Prometheus 設定位於 [monitoring/prometheus.yml](monitoring/prometheus.yml)，透過 Docker Compose 服務名稱 `web:8000` 每 `15s` 抓取 `/metrics`，並載入 [monitoring/alerts.yml](monitoring/alerts.yml)。映像釘版 `prom/prometheus:v3.13.7`（LTS），埠僅綁 `127.0.0.1`（本機存取），且未啟用 `--web.enable-lifecycle`；需遠端查看時請另以反向代理加認證處理。

### `/metrics` 指標表

| 指標名稱 | 類型 | 標籤 | 說明 |
|---|---|---|---|
| `debris_flow_server_up` | `gauge` | — | 網頁伺服器存活狀態（`1` = up） |
| `debris_flow_cameras_total` | `gauge` | — | `camera_status.json` 中的測站總數 |
| `debris_flow_cameras_stale` | `gauge` | — | 時間戳缺失或超過 `CAMERA_STALE_SECONDS`（預設 `300` 秒）未更新的測站數 |
| `debris_flow_cameras_by_alert` | `gauge` | `alert="green\|yellow\|red"`（若異常另有 `"unknown"`） | 各燈號目前的測站數 |
| `debris_flow_last_inference_timestamp_seconds` | `gauge` | — | 全站最新推論的 Unix timestamp（秒；無資料時為 `0`） |
| `debris_flow_status_read_errors_total` | `counter` | — | 讀取或解析 `camera_status.json` 失敗的累計次數（缺檔不計） |

### 告警規則表（`monitoring/alerts.yml`）

| 告警名稱 | 條件（PromQL） | 持續時間 | 等級 | 說明 |
|---|---|---|---|---|
| `DebrisFlowServerDown` | `up{job="debris-flow-web"} == 0` | `1m` | `critical` | 無法 scrape `web:8000/metrics` |
| `DebrisFlowRedAlert` | `debris_flow_cameras_by_alert{alert="red"} > 0` | `1m` | `critical` | 有測站處於紅燈警報狀態 |
| `DebrisFlowInferenceStale` | `(time() - debris_flow_last_inference_timestamp_seconds) > 1800 and debris_flow_last_inference_timestamp_seconds > 0` | `1m` | `warning` | 最新推論時間戳超過 30 分鐘未更新 |
| `DebrisFlowNoInferenceData` | `debris_flow_last_inference_timestamp_seconds == 0` | `10m` | `warning` | 全新啟動超過 10 分鐘仍未收到任何有效推論資料 |
| `DebrisFlowHighStaleRatio` | `debris_flow_cameras_total > 0 and (debris_flow_cameras_stale / debris_flow_cameras_total) >= 0.15` | `5m` | `warning` | 停更測站比例達 15% 以上（可捕捉單條 worker 崩潰等部分停更） |

常用檢查與熱重載指令：

```bash
# 檢查設定檔與告警規則語法
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose exec prometheus promtool check rules /etc/prometheus/alerts.yml

# 修改 monitoring/*.yml 後重啟 Prometheus 套用（lifecycle 端點已停用）
docker compose restart prometheus
```

---

## CI/CD 與 Docker Hub

工作流程定義於 [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml)：

1. **Pull Request 與 Push `main`**：
   - `test` job：Python 3.11 安裝 `requirements.txt` → `import server` 檢查 → `python -m pytest -v tests/test_server.py`。
   - `build-and-push` job：透過 `docker compose up -d --build` 啟動 `web` 與 `prometheus`，驗證 `/healthz`、`/metrics` 與 `/`（HTML）。
2. **僅 Push `main` 時**：
   - 使用 GitHub Secrets 中的 `DOCKERHUB_USERNAME` 與 `DOCKERHUB_TOKEN` 登入 Docker Hub（**token 絕不寫入任何檔案**）。
   - 推送映像至 [`ymc0/debris-flow-monitoring`](https://hub.docker.com/r/ymc0/debris-flow-monitoring)，標籤為 `latest` 與 `sha-<commit>`。

---

## 目錄結構

```text
.
├── .github/workflows/ci-cd.yml        # GitHub Actions CI/CD 流程
├── Dockerfile                         # 僅打包 server.py 網頁服務（不含 YOLO 與權重）
├── .dockerignore                      # 排除權重、機密、判釋腳本與執行期檔案
├── compose.yaml                       # web (:8000) + prometheus (:9090)
├── monitoring/
│   ├── prometheus.yml                 # Scrape 設定（web:8000/metrics，15s）
│   └── alerts.yml                     # 三條 Prometheus 告警規則
├── server.py                          # FastAPI 伺服器、/healthz、/metrics 與 API
├── yolo11m_seg_detectfromcctv_V3.PY   # 主程式：即時 CCTV YOLO11-seg 判釋
├── index.html                         # GitHub Pages 入口（導向 demo 監控台）
├── web_gis/
│   ├── console.html                   # 單檔、零外部 CDN 值班監控台
│   └── demo/demo-data.json            # 公開展示版虛構資料
├── saved_images/demo/                 # 公開展示版合成影像
├── camera_status_demo.json            # 示範用測站狀態檔
├── cctv_demo.json                     # 示範用攝影機清單
├── tests/test_server.py               # server.py 單元與煙霧測試
├── requirements.txt                   # 網頁服務相依套件
└── requirements-detector.txt          # 本機判釋端相依套件（YOLO、Selenium 等）
```

---

## 設定與機密安全提醒

以下檔案**均已列入 `.gitignore` / `.dockerignore`，切勿提交至 git**：

| 檔案／目錄 | 內容 | 說明 |
|---|---|---|
| `weights/`、`*.pt` | YOLO11-seg 模型權重 | 檔案過大，請留存於本機 |
| `cctv.json`、`cctv_full.json` | 攝影機真實清單與來源網址 | 屬本機敏感資料 |
| `camera_status.json`、`alert_state.json` | 執行期狀態與 24 小時紅燈鎖定 | 由主程式動態產生，透過 volume 掛載 |
| `logs/`、`saved_images/*` | 逐幀紀錄、事件、處置與影像 | 僅保留 `saved_images/demo/` |
| `.env`、`secrets.env` | 環境變數與金鑰 | 請改以環境變數或 GitHub Secrets 注入 |

常用環境變數：

| 變數名稱 | 預設值 | 用途 |
|---|---|---|
| `PORT` | `8000` | `web` 服務對外埠號（Compose 與 `server.py`） |
| `PROMETHEUS_PORT` | `9090` | `prometheus` 服務對外埠號（Compose） |
| `TZ` | `Asia/Taipei` | 容器時區（對應偵測端本地時間字串） |
| `CAMERA_STALE_SECONDS` | `300` | Prometheus `debris_flow_cameras_stale` 判定單站停更的秒數門檻 |
| `SYNC_API_KEY` | 空字串 | `POST /api/sync/*` 與 `/api/cleanup` 的 `X-API-Key` 驗證 |
| `ACK_API_KEY` | 空字串 | `POST /api/acks` 的 `X-API-Key` 驗證；未設定時沿用 `SYNC_API_KEY`，兩者皆未設定回 500 |
| `DETECTOR_TLS_VERIFY` | `1` | 判釋端下載影像的 TLS 憑證驗證；僅在來源憑證有問題時才設 `0`（有中間人攻擊風險） |
| `DETECTOR_MAX_IMAGE_BYTES` | `20971520`（20 MiB） | 判釋端單張影像下載大小上限，超過即放棄該幀 |
| `DETECTOR_DRIVER_FAIL_THRESHOLD` | `5` | 判釋端單條 worker 連續非致命抓頁失敗達此門檻即重建 Selenium Driver |

`cctv.json` 格式範例：

```json
[
  {
    "攝影機名稱": "範例攝影機",
    "縣市": "南投縣",
    "行政區": "信義鄉",
    "架設或拍攝地點": "某某溪上游",
    "影像連結網址": "https://example.com/cam.jpg",
    "經度": 120.9,
    "緯度": 23.7
  }
]
```


---

## 已知事項

- 模型 `weights/yolo11m-seg.pt` 實際輸出 5 類：`debris-flow`、`level`、`muddy`、`riverbond`、`rock`。其中 4 類透過 `CLASS_MAP` 對應到系統四類，但 **`level` 目前未對應、會被略過**；若需納入燈號邏輯須另外評估決定。
- **GitHub Pages 來源分支提醒**：請確認 repo 的 **Settings → Pages → Source** 已指向 `main`（`/`），以確保公開展示版與最新版本同步。

---

## English Summary

Real-time debris-flow monitoring over Taiwan's CCTV network using **YOLO11-seg**, served through a containerized **FastAPI** web backend (`server.py`), a zero-CDN single-file operations console (`web_gis/console.html`), and **Prometheus** alerting (`monitoring/`).

- **Intentional two-step red alert**: A station enters red only when debris flow or rock movement is detected **while already yellow**, and holds red for 24h (`HOLD_RED_SEC`). Do not "fix" this hysteresis logic or equate it with the offline inference script.
- **Quick start**: Copy `camera_status_demo.json` to `state/camera_status.json`, run `docker compose up -d --build`, then open `http://localhost:8000/` (console), `/healthz`, `/metrics`, and `http://localhost:9090/` (Prometheus).
- **CI/CD**: GitHub Actions runs tests and Compose smoke checks on PRs and pushes to `main`, and pushes `ymc0/debris-flow-monitoring:{latest,sha-<commit>}` to Docker Hub on `main` pushes using repository secrets.
- **Public demo**: https://mynetsucc.github.io/debris-flow-monitoring/ (`?demo=1`, fictional stations and synthetic frames only).
