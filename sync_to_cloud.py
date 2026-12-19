"""
Sync client for uploading detection results to cloud server
Run alongside yolo11m_seg_detectfromcctv_V3.PY to sync results to Render

Features:
- Automatic retry on failure
- Connection error handling
- Upload progress tracking
- Efficient image sync (latest per camera)
"""
import os
import sys
import json
import time
import threading
import requests
from collections import OrderedDict
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote, unquote
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    print("[WARN] watchdog not installed - file watching disabled")

# Load .env or secrets.env manually for local development
for env_file in [".env", "secrets.env"]:
    env_path = Path(__file__).parent / env_file
    if env_path.exists():
        try:
            with open(env_path, "r") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        key, val = line.strip().split("=", 1)
                        if key not in os.environ:
                            os.environ[key] = val
        except Exception as e:
            print(f"[WARN] Failed to load {env_file}: {e}")

RENDER_URL = os.environ.get("RENDER_URL", "https://debris-flow-monitoring.onrender.com")
API_KEY = os.environ.get("SYNC_API_KEY")

if not API_KEY:
    print("[WARN] SYNC_API_KEY not found in environment or .env")

# Local paths
SCRIPT_DIR = Path(__file__).parent.resolve()
CAMERA_STATUS_FILE = SCRIPT_DIR / "camera_status.json"
SAVED_IMAGES_DIR = SCRIPT_DIR / "saved_images"

# Sync settings
SYNC_INTERVAL = 5  # seconds between periodic syncs
SYNC_IMAGES = True  # Whether to sync images
MAX_RETRIES = 3  # Max retry attempts (handled solely by urllib3 Retry)
MAX_SYNCED_IMAGES = 2000  # Upper bound for in-memory synced image cache
CONNECTION_TIMEOUT = 30  # Request timeout
UPLOAD_TIMEOUT = 60  # Image upload timeout

sync_lock = threading.Lock()


def sanitize_camera_name(camera: str) -> str:
    """Keep a canonical, path-safe camera directory name (shared contract with server.py)."""
    return "".join(c for c in str(camera or "") if c.isalnum() or c in "-_()（）")


def sanitize_filename(filename: str) -> str:
    """Keep a canonical, path-safe JPEG filename (shared contract with server.py)."""
    base = Path(str(filename or "")).name
    safe = "".join(c for c in base if c.isalnum() or c in "-_.")
    safe = safe.lstrip(".")
    if not safe:
        return ""
    if not safe.lower().endswith(".jpg"):
        safe += ".jpg"
    return safe

# ============ SESSION SETUP WITH RETRY ============

def create_session() -> requests.Session:
    """Create a requests session with retry logic"""
    session = requests.Session()
    
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["HEAD", "GET", "POST"]
    )
    
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    return session

# Global session
session = create_session()

# ============ STATS TRACKING ============

class SyncStats:
    """Thread-safe sync statistics with bounded synced_images cache."""
    def __init__(self, max_cached_images: int = MAX_SYNCED_IMAGES):
        self._lock = threading.Lock()
        self._max_cached = max(1, max_cached_images)
        self.status_syncs = 0
        self.image_syncs = 0
        self.errors = 0
        self.last_sync: Optional[str] = None
        self.synced_images: "OrderedDict[str, None]" = OrderedDict()

    def has_synced(self, key: str) -> bool:
        with self._lock:
            if key in self.synced_images:
                self.synced_images.move_to_end(key)
                return True
            return False

    def mark_synced(self, key: str):
        with self._lock:
            self.synced_images[key] = None
            self.synced_images.move_to_end(key)
            while len(self.synced_images) > self._max_cached:
                self.synced_images.popitem(last=False)

    def log_sync(self, sync_type: str):
        with self._lock:
            self.last_sync = datetime.now().strftime("%H:%M:%S")
            if sync_type == "status":
                self.status_syncs += 1
            elif sync_type == "image":
                self.image_syncs += 1

    def log_error(self):
        with self._lock:
            self.errors += 1

    def summary(self) -> str:
        with self._lock:
            return (
                f"Status: {self.status_syncs} | Images: {self.image_syncs} | "
                f"Errors: {self.errors} | Cached: {len(self.synced_images)} | "
                f"Last: {self.last_sync or 'Never'}"
            )

stats = SyncStats()

# ============ SYNC FUNCTIONS ============

def check_server_health() -> bool:
    """Check if the server is reachable"""
    try:
        response = session.get(
            f"{RENDER_URL}/api/health",
            timeout=CONNECTION_TIMEOUT
        )
        if response.status_code == 200:
            data = response.json()
            print(f"[HEALTH] Server OK - Cameras: {data.get('cameras', 0)} | Key: {'✓' if data.get('api_key_set') else '✗'}")
            return True
        else:
            print(f"[HEALTH] Server returned {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("[HEALTH] Cannot connect to server - check internet connection")
        return False
    except Exception as e:
        print(f"[HEALTH] Error: {e}")
        return False

def _parse_saved_image_url(url: str) -> Optional[Tuple[str, str]]:
    """Extract raw (camera_dir, filename) from a /saved_images/<cam>/<file> URL."""
    if not url or "/saved_images/" not in url:
        return None
    rel = url.split("/saved_images/", 1)[1].split("?", 1)[0].split("#", 1)[0]
    parts = [unquote(p) for p in rel.split("/") if p]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _rewrite_single_url(url: str) -> str:
    """Normalize a /saved_images/ URL to match server.py's sanitized upload path."""
    if not url or "/saved_images/" not in url:
        return url
    parsed = _parse_saved_image_url(url)
    if not parsed:
        return "/saved_images/" + url.split("/saved_images/", 1)[1]
    raw_cam, raw_file = parsed
    safe_cam = sanitize_camera_name(raw_cam)
    safe_file = sanitize_filename(raw_file)
    if not safe_cam or not safe_file:
        return url
    return f"/saved_images/{quote(safe_cam, safe='-_.()（）')}/{quote(safe_file, safe='-_.')}"


def rewrite_urls(data: Dict) -> Dict:
    """Rewrite image URLs to relative sanitized paths matching server.py upload paths."""
    out = {}
    for cam, info in data.items():
        if not isinstance(info, dict):
            out[cam] = info
            continue
        item = dict(info)
        for key in ("imageUrl", "rawUrl"):
            if key in item and item[key]:
                item[key] = _rewrite_single_url(item[key])
        for key in ("history", "historyRaw"):
            if key in item and isinstance(item[key], list):
                item[key] = [_rewrite_single_url(u) if isinstance(u, str) else u for u in item[key]]
        out[cam] = item
    return out


def read_local_status() -> Optional[Dict]:
    """Read camera_status.json safely with brief Windows PermissionError retry."""
    if not CAMERA_STATUS_FILE.exists():
        print("[SYNC] No camera_status.json found")
        return None

    for attempt in range(3):
        try:
            with open(CAMERA_STATUS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
        except PermissionError:
            if attempt == 2:
                print("[SYNC] status file locked by detector, skipping this round")
                return None
            time.sleep(0.05)
        except json.JSONDecodeError as e:
            stats.log_error()
            print(f"[SYNC] JSON error: {e}")
            return None
        except Exception as e:
            stats.log_error()
            print(f"[SYNC] Status read error: {e}")
            return None
    return None


def sync_status(raw_data: Optional[Dict] = None) -> bool:
    """Upload camera_status.json to cloud with sanitized relative image URLs."""
    data = raw_data if raw_data is not None else read_local_status()
    if data is None:
        return False

    try:
        rewritten = rewrite_urls(data)
        response = session.post(
            f"{RENDER_URL}/api/sync/status",
            headers={"X-API-Key": API_KEY},
            data={"status_data": json.dumps(rewritten, ensure_ascii=False)},
            timeout=CONNECTION_TIMEOUT,
        )

        if response.status_code == 200:
            result = response.json()
            stats.log_sync("status")
            print(f"[SYNC] Status: {result.get('cameras', 0)} cameras | {stats.summary()}")
            return True
        stats.log_error()
        print(f"[SYNC] Status failed: {response.status_code} - {response.text[:100]}")
        return False
    except requests.exceptions.ConnectionError:
        stats.log_error()
        print("[SYNC] Connection error - server unreachable")
        return False
    except Exception as e:
        stats.log_error()
        print(f"[SYNC] Status error: {e}")
        return False


def sync_image(cam_name: str, filename: str, filepath: Path) -> bool:
    """Upload a single image to cloud (retries handled solely by urllib3 Retry)."""
    safe_cam = sanitize_camera_name(cam_name)
    safe_file = sanitize_filename(filename)
    if not safe_cam or not safe_file:
        return False

    image_key = f"{safe_cam}/{safe_file}"
    if stats.has_synced(image_key):
        return True

    try:
        img_bytes = filepath.read_bytes()
        response = session.post(
            f"{RENDER_URL}/api/sync/image",
            headers={"X-API-Key": API_KEY},
            data={"camera": safe_cam, "filename": safe_file},
            files={"image": (safe_file, img_bytes, "image/jpeg")},
            timeout=UPLOAD_TIMEOUT,
        )

        if response.status_code == 200:
            stats.log_sync("image")
            stats.mark_synced(image_key)
            return True
        stats.log_error()
        print(f"[SYNC] Image failed: {safe_cam}/{safe_file} - {response.status_code}")
        return False
    except requests.exceptions.ConnectionError:
        stats.log_error()
        print(f"[SYNC] Image connection error: {safe_cam}/{safe_file}")
        return False
    except Exception as e:
        stats.log_error()
        print(f"[SYNC] Image error: {e}")
        return False

# ============ THREAD POOL ============
from concurrent.futures import ThreadPoolExecutor, as_completed

# Create a thread pool for parallel uploads
executor = ThreadPoolExecutor(max_workers=8)

def collect_image_pairs(status_data: Dict) -> List[Tuple[str, str, Path]]:
    """Collect (camera, filename, local_path) for imageUrl/rawUrl pairs referenced in camera_status.json."""
    tasks: List[Tuple[str, str, Path]] = []
    seen = set()
    images_root = SAVED_IMAGES_DIR.resolve()
    for info in status_data.values():
        if not isinstance(info, dict):
            continue
        for key in ("imageUrl", "rawUrl"):
            url = info.get(key)
            parsed = _parse_saved_image_url(url) if isinstance(url, str) else None
            if not parsed:
                continue
            raw_cam, raw_file = parsed
            if raw_cam == "demo":
                continue
            local_path = (images_root / raw_cam / raw_file).resolve()
            try:
                local_path.relative_to(images_root)
            except ValueError:
                continue
            if not local_path.is_file():
                continue
            dedup_key = (raw_cam, raw_file)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            tasks.append((raw_cam, raw_file, local_path))
    return tasks


def sync_recent_images(status_data: Optional[Dict] = None) -> int:
    """Sync imageUrl/rawUrl pairs referenced by camera_status.json in parallel."""
    if not SAVED_IMAGES_DIR.exists():
        return 0

    data = status_data if status_data is not None else read_local_status()
    if data is None:
        return 0

    pairs = collect_image_pairs(data)
    if not pairs:
        return 0

    synced = 0
    upload_tasks = [
        executor.submit(sync_image, cam_name, filename, filepath)
        for cam_name, filename, filepath in pairs
    ]
    for future in as_completed(upload_tasks):
        try:
            if future.result():
                synced += 1
        except Exception as e:
            print(f"[SYNC] Parallel task error: {e}")

    if synced > 0:
        print(f"[SYNC] Images: {synced}/{len(pairs)} files (Paired/Parallel) | {stats.summary()}")

    return synced


def sync_cycle() -> bool:
    """Run one serialized image-pair + status sync cycle under sync_lock."""
    if not sync_lock.acquire(blocking=False):
        return False
    try:
        data = read_local_status()
        if data is None:
            return False
        if SYNC_IMAGES:
            sync_recent_images(data)
        return sync_status(data)
    finally:
        sync_lock.release()

# ============ FILE WATCHER ============

if WATCHDOG_AVAILABLE:
    class StatusFileHandler(FileSystemEventHandler):
        """Watch for changes to camera_status.json"""
        def __init__(self):
            self.last_sync = 0
        
        def on_modified(self, event):
            if event.src_path.endswith("camera_status.json"):
                now = time.time()
                if now - self.last_sync > 2:  # Debounce
                    self.last_sync = now
                    sync_cycle()

# ============ MAIN ============

def print_banner():
    """Print startup banner"""
    print("\n" + "=" * 60)
    print("   🌊 Debris Flow Cloud Sync Client v2.0")
    print("=" * 60)
    print(f"   Server:  {RENDER_URL}")
    print(f"   Status:  {CAMERA_STATUS_FILE}")
    print(f"   Images:  {SAVED_IMAGES_DIR}")
    print(f"   Sync:    Every {SYNC_INTERVAL}s | Images: {'ON' if SYNC_IMAGES else 'OFF'}")
    print(f"   Retry:   {MAX_RETRIES} attempts (urllib3 Retry backoff)")
    print("=" * 60 + "\n")

def main():
    print_banner()
    
    # Validate API key
    if not API_KEY or API_KEY == "YOUR_API_KEY_HERE":
        print("⚠️  ERROR: API key not configured!")
        print("   Set SYNC_API_KEY environment variable or edit this file.")
        sys.exit(1)
    
    # Check server health
    print("[INIT] Checking server connection...")
    if not check_server_health():
        print("[WARN] Server unreachable - will retry during sync")
    
    # Initial sync
    print("\n[INIT] Performing initial sync...")
    sync_cycle()
    
    # Setup file watcher if available
    observer = None
    if WATCHDOG_AVAILABLE:
        event_handler = StatusFileHandler()
        observer = Observer()
        observer.schedule(event_handler, str(SCRIPT_DIR), recursive=False)
        observer.start()
        print("[WATCH] File watcher started")
    else:
        print("[WATCH] File watcher disabled (install watchdog for real-time sync)")
    
    print(f"\n[RUN] Syncing every {SYNC_INTERVAL}s (Ctrl+C to stop)...\n")
    
    try:
        while True:
            time.sleep(SYNC_INTERVAL)
            # Periodic sync as backup
            sync_cycle()
            
    except KeyboardInterrupt:
        print("\n\n[STOP] Shutting down...")
        print(f"[STATS] Final: {stats.summary()}")
        if observer:
            observer.stop()
            observer.join()

if __name__ == "__main__":
    main()
