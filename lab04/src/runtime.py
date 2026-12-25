import importlib.metadata as md
import platform
import random
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import read_json, sha

SEED = 42
MAX_INPUT = 1024
MAX_NEW = 8
CONFIGS = {"E1": None, "E2": None, "E3": 4, "E4": 8}

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    return torch.device(name)

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def model_ref():
    return read_json(Path("model_ref.json"))

def load_base(ref, device):
    path = snapshot_download(repo_id=ref["repo"], revision=ref["revision"],
                             local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32)
    model.to(device)
    return tok, model

def encode_chat(tok, chat, generation):
    result = tok.apply_chat_template(chat, tokenize=True,
                                     add_generation_prompt=generation)
    if not isinstance(result, list) or not all(
            isinstance(x, int) for x in result):
        raise TypeError("Expected list of token ids")
    return result

def parameter_counts(model):
    return {"all_parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in
                                        model.parameters() if p.requires_grad)}

class Resources:
    """Sample process RSS and measure CUDA allocator peaks."""
    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)

    def worker(self):
        while not self.stop.wait(0.05):
            self.sample()

    def __enter__(self):
        self.sample()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()
        sync(self.device)

    def metrics(self):
        mib = 1024 ** 2
        cuda = self.device.type == "cuda"
        return {"peak_rss_mib": self.peak / mib,
                "peak_cuda_allocated_mib": (
                    torch.cuda.max_memory_allocated(self.device) / mib
                    if cuda else None),
                "peak_cuda_reserved_mib": (
                    torch.cuda.max_memory_reserved(self.device) / mib
                    if cuda else None)}

def environment(device):
    return {"python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
            "processor": platform.processor(),
            "cpu_logical": psutil.cpu_count(),
            "cpu_threads": torch.get_num_threads(),
            "ram_mib": psutil.virtual_memory().total / 1024**2,
            "gpu": (torch.cuda.get_device_name(device)
                    if device.type == "cuda" else None),
            "gpu_total_mib": (torch.cuda.get_device_properties(device)
                              .total_memory / 1024**2
                              if device.type == "cuda" else None),
            "torch_cuda": torch.version.cuda,
            "dtype": "float32", "seed": SEED,
            "versions": {p: md.version(p) for p in [
                "torch", "transformers", "peft", "accelerate",
                "huggingface_hub", "numpy", "scikit-learn",
                "matplotlib", "psutil"]},
            "code_sha256": {str(p): sha(p) for p in [
                Path("train_lora.py"), Path("evaluate.py"),
                Path("summarize.py"), Path("src/data.py"),
                Path("src/runtime.py")]}}
