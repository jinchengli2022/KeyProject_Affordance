"""Bounded web history and read-only access to explicitly saved results."""
from collections import deque
from itertools import islice
import json
import re
import sqlite3
import threading

PER_MODE = 100
LOG_LIMIT = 500
PAGE_SIZE = 50
SESSION = r"[0-9]{8}T[0-9]{6}Z_[0-9a-f]{6}"
ARCHIVE = re.compile(rf"(saved|recorded)-({SESSION})-([0-9]+)")
VIEWS = {"rgb": "input.jpg", "overlay": "overlay.jpg", "mask": "mask.png",
         "foreground": "foreground_overlay.jpg", "depth": "depth.png", "details": "result.json"}


def summary(key, details):
    result = details["result"]
    return {
        "key": key, "time": result.get("completed_at") or result.get("recorded_at") or result["received_at"],
        "object": result["object"], "action": result.get("action"), "sequence": result["sequence"],
        "requested_object": result.get("requested_object"),
        "bottle_message": result.get("bottle_message"),
        "gap_message": result.get("gap_message"),
        "camera": details.get("camera", {}).get("camera", {}).get("id"),
        "seconds": result["seconds"], "mask_pixels": result["mask_pixels"], "error": result.get("error"),
        "mode": result.get("result_mode", "functional"), "trigger": result.get("trigger"),
        "profile": details.get("profile"), "model": details["pipeline_config"]["foreground_selector"]["method"],
    }


def history_details(key, details, names):
    # Session-local /api/result/1/... links may now refer to a completely different frame.
    base = f"/api/history/{key}/"
    info = {k: v for k, v in details["result"].items() if not k.endswith("_url")}
    info.update({f"{k}_url": base + name for k, name in VIEWS.items() if name in names})
    if "instances" in details:
        info["instances"] = [{**entry, "url": base + entry["file"]} for entry in details["instances"]
                             if entry["file"] in names]
    return {**details, "result": info}


class History:
    def __init__(self, output, record_dir):
        self.roots = {"saved": (output, "result_"), "recorded": (record_dir, "frame_")}
        self.lock = threading.Lock()
        self.lines = deque(maxlen=LOG_LIMIT)
        self.error = None
        self.db = None
        try:
            output.mkdir(exist_ok=True, parents=True)
            self.db = sqlite3.connect(output / "history.sqlite3", check_same_thread=False)
            self.db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS logs (line TEXT);
                CREATE TABLE IF NOT EXISTS queries (key TEXT PRIMARY KEY, trigger TEXT, summary TEXT);
                CREATE TABLE IF NOT EXISTS assets (
                    key TEXT REFERENCES queries ON DELETE CASCADE, name TEXT, data BLOB,
                    PRIMARY KEY(key, name)
                );
            """)
            self.lines.extend(row[0] for row in self.db.execute("SELECT line FROM logs ORDER BY rowid"))
        except (OSError, sqlite3.Error) as exc:
            self.failed(exc)

    def failed(self, exc):
        # Keep live inference and the in-memory log available on a full/read-only disk.
        self.error = f"历史记录写入失败 · {exc}"
        print(self.error, flush=True)
        self.close()

    def close(self):
        if self.db:
            self.db.close()
            self.db = None

    def log(self, line):
        with self.lock:
            self.lines.append(line)
            if self.db:
                try:
                    with self.db:
                        self.db.execute("INSERT INTO logs VALUES (?)", (line,))
                        self.db.execute("DELETE FROM logs WHERE rowid <= last_insert_rowid() - ?", (LOG_LIMIT,))
                except sqlite3.Error as exc:
                    self.failed(exc)

    def add(self, key, item, details):
        trigger = details["result"]["trigger"]
        files = {"input.jpg": item["frame"].jpeg, "overlay.jpg": item["overlay"], "mask.png": item["mask"],
                 **item.get("instance_files", {})}
        if "foreground" in item:
            files["foreground_overlay.jpg"] = item["foreground"]
        if item["frame"].depth_png is not None:
            files["depth.png"] = item["frame"].depth_png
        files["result.json"] = json.dumps(details, ensure_ascii=False).encode()
        brief = json.dumps(summary(key, details), ensure_ascii=False)
        with self.lock:
            if not self.db:
                return False
            try:
                with self.db:
                    self.db.execute("INSERT INTO queries VALUES (?, ?, ?)", (key, trigger, brief))
                    self.db.executemany("INSERT INTO assets VALUES (?, ?, ?)",
                                        ((key, name, data) for name, data in files.items()))
                    self.db.execute("""DELETE FROM queries WHERE rowid IN (
                            SELECT rowid FROM queries WHERE trigger=? ORDER BY rowid DESC LIMIT -1 OFFSET ?
                        )""", (trigger, PER_MODE))
                return True
            except sqlite3.Error as exc:
                self.failed(exc)
                return False

    def entries(self, source, page):
        if source in ("recent", "legacy"):
            # Earlier releases stored both web and API as "once". Keep those rows intact.
            triggers = ("web", "api") if source == "recent" else ("once", "auto")
            with self.lock:
                rows = self.db.execute(
                    "SELECT summary FROM queries WHERE trigger IN (?, ?) ORDER BY rowid DESC", triggers
                ).fetchall() if self.db else []
            return {"items": [json.loads(row[0]) for row in rows], "more": False,
                    "limit": PER_MODE if source == "recent" else None, "error": self.error}
        if source not in self.roots or page < 0:
            raise ValueError("历史来源或页码无效")
        start = page * PAGE_SIZE
        paths = list(islice(self.archives(source), start, start + PAGE_SIZE + 1))
        items = []
        for key, folder in paths[:PAGE_SIZE]:
            try:
                items.append(summary(key, json.loads((folder / "result.json").read_bytes())))
            except (OSError, ValueError, TypeError, KeyError):
                continue  # An incomplete or incompatible old entry should not hide its neighbours.
        return {"items": items, "more": len(paths) > PAGE_SIZE, "skipped": min(len(paths), PAGE_SIZE) - len(items)}

    def archives(self, source):
        root, prefix = self.roots[source]
        for session in sorted(root.glob("*"), reverse=True):
            if not re.fullmatch(SESSION, session.name) or session.is_symlink():
                continue
            for folder in sorted(session.glob(prefix + "*"), reverse=True):
                number = folder.name[len(prefix):]
                if number.isdecimal() and not folder.is_symlink() and (folder / "result.json").is_file() \
                        and not (folder / "result.json").is_symlink():
                    yield f"{source}-{session.name}-{number}", folder

    def read(self, key, name):
        if name not in VIEWS.values() and not re.fullmatch(r"instance_[0-9]+\.png", name):
            return None
        match = ARCHIVE.fullmatch(key)
        if match:
            source, session, number = match.groups()
            root, prefix = self.roots[source]
            folder = root / session / (prefix + number)
            if folder.is_symlink() or folder.parent.is_symlink() or (folder / name).is_symlink():
                return None
            try:
                data = (folder / name).read_bytes()
                if name == "result.json":
                    names = {p.name for p in folder.iterdir() if not p.is_symlink()}
            except OSError:
                return None
        else:
            with self.lock:
                if not self.db:
                    return None
                row = self.db.execute("SELECT data FROM assets WHERE key=? AND name=?", (key, name)).fetchone()
                if not row:
                    return None
                data = row[0]
                if name == "result.json":
                    names = {r[0] for r in self.db.execute("SELECT name FROM assets WHERE key=?", (key,))}
        if name == "result.json":
            return history_details(key, json.loads(data), names)
        return data
