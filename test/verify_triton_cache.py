"""Check robot startup recovery in a temporary project without importing Triton."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from affordance_jev.realtime.triton_cache import check_triton_cache


def verify(root):
    cache = root / "home/.cache/triton"
    lines = []
    with patch.dict(os.environ, AFFORDANCE_RUNTIME=str(root), TRITON_CACHE_DIR=str(cache)):
        check_triton_cache(lines.append)
        assert not cache.exists()

        def artifact(key, name, content):
            path = cache / (key * 52) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return path

        healthy = artifact("A", "a.autotune.json", b'{"configs_timings":[[{},[1]]]}')
        artifact("A", "lock", b"")
        artifact("A", "tmp.pid_123/a.cubin", b"")
        broken = [
            artifact("B", "b.autotune.json", b""),
            artifact("C", "c.cubin", b""),
            artifact("D", "d.json", b'{"hash":'),
            artifact("E", "__grp__e.json", b'{}'),
            artifact("F", "f.autotune.json", b'{"configs_timings":[]}'),
        ]
        sibling = artifact("C", "c.json", b'{"hash":"healthy"}')
        foreign = root / "unrelated"
        foreign.mkdir()
        (foreign / "other.cubin").touch()
        (cache / ("G" * 52)).symlink_to(foreign)
        with patch.dict(os.environ, TRITON_CACHE_DIR=str(foreign)):
            check_triton_cache(lines.append)
            assert all(p.exists() for p in broken)
        check_triton_cache(lines.append)
        backup, = cache.parent.glob("triton_backup_*")
        assert len(list(backup.iterdir())) == 5
        assert all(not p.exists() and (backup / p.relative_to(cache)).exists() for p in broken)
        assert (backup / sibling.relative_to(cache)).read_bytes() == b'{"hash":"healthy"}'
        assert any("5 个缓存目录，共 5 个异常文件" in line for line in lines)
        check_triton_cache(lines.append)
        assert list(cache.parent.glob("triton_backup_*")) == [backup]
        assert healthy.exists() and (foreign / "other.cubin").exists()
        assert "检查通过" in lines[-2] and str(backup) in lines[-1]


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        verify(Path(temp).resolve())
    print("Triton 缓存备份、正常缓存保留、目录隔离与重复启动检查通过")
