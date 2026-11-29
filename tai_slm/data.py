import time
import queue
import threading
import numpy as np
import torch


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_memmap_bytes(path: str, val_fraction: float = 0.01):
    """Büyük ham UTF-8 byte dosyalarını RAM'e yüklemeden np.memmap ile açar."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    total = len(mm)
    val_size = max(100_000, int(total * val_fraction))
    split = total - val_size
    return mm[:split], mm[split:]


def get_batch(split_mm: np.memmap, batch_size: int, seq_len: int, device: torch.device = None):
    """8x daha az PCIe trafiği: pinned uint8 host buffer -> async H2D -> GPU'da .long()."""
    if device is None:
        device = _default_device()
    ix = np.random.randint(0, len(split_mm) - seq_len - 1, size=(batch_size,))
    is_cuda = (device.type == "cuda")
    host = torch.empty((batch_size, seq_len + 1), dtype=torch.uint8, pin_memory=is_cuda)
    arr = host.numpy()
    for r, idx in enumerate(ix):
        arr[r] = split_mm[idx:idx + seq_len + 1]
    t = host.to(device, non_blocking=is_cuda).long()
    return t[:, :-1], t[:, 1:]


class AsyncMemmapPrefetcher:
    """Arka plan thread + 3 pinned uint8 buffer + CUDA Event ile 0-stall memmap -> GPU prefetch."""
    def __init__(self, split_mm: np.memmap, batch_size: int, seq_len: int, dev: torch.device = None):
        if dev is None:
            dev = _default_device()
        self.split_mm = split_mm
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = dev
        self.is_cuda = (dev.type == "cuda")
        self.max_start = len(split_mm) - seq_len - 1

        self.free_q = queue.Queue()
        self.ready_q = queue.Queue()
        self.stop_event = threading.Event()

        for _ in range(3):
            buf = torch.empty((batch_size, seq_len + 1), dtype=torch.uint8, pin_memory=self.is_cuda)
            ev = torch.cuda.Event() if self.is_cuda else None
            self.free_q.put((buf, ev))

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        rng = np.random.default_rng(42)
        while not self.stop_event.is_set():
            try:
                buf, ev = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if ev is not None:
                while not ev.query():
                    if self.stop_event.is_set():
                        return
                    time.sleep(0.0002)
            if self.stop_event.is_set():
                return
            ix = rng.integers(0, self.max_start, size=(self.batch_size,))
            arr = buf.numpy()
            for r, idx in enumerate(ix):
                arr[r] = self.split_mm[idx:idx + self.seq_len + 1]
            self.ready_q.put((buf, ev))

    def next(self):
        buf, ev = self.ready_q.get()
        t = buf.to(self.device, non_blocking=self.is_cuda)
        if ev is not None:
            ev.record(torch.cuda.current_stream(self.device))
        self.free_q.put((buf, ev))
        t_long = t.long()
        return t_long[:, :-1], t_long[:, 1:]

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
