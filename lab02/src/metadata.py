import hashlib
import platform
import subprocess
from pathlib import Path
import psutil

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def git_commit():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],
              stderr=subprocess.DEVNULL,text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):
        return None

def hardware():
    gpu = None
    try:
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total",
            "--format=csv,noheader"],stderr=subprocess.DEVNULL,text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):
        pass
    return {"cpu":platform.processor() or platform.machine(),
            "logical_cpus":psutil.cpu_count(),"ram_gb":round(psutil.virtual_memory().total/2**30,2),
            "gpu":gpu,"os":platform.platform(),"python":platform.python_version(),
            "git_commit":git_commit()}
