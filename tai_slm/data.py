"""
TAI-SLM Çerçeve-Bağımsız Veri Kaynakları (ByteSource) ve Asenkron Besleyiciler (BatchFeeder).

Mimari:
  1) Veri Kaynağı (ByteSource — saf Python/NumPy, torch/jax bağımlılığı YOK):
     - `MemmapByteSource`: Büyük ham byte dosyalarından O(1) RAM rastgele pencere örnekleme.
     - `StreamByteSource`: Herhangi bir Python iterable/generator'dan (HF datasets streaming,
       JSONL, ağ akışı, bellek içi metin vb.) kesintisiz (B, L+1) uint8 paketleme.
     - `TextFileByteSource`: Bir veya birden fazla metin/dosyadan akışkan byte okuma.
  2) Modele Besleme (Feeder — lazy backend import):
     - `TorchBatchFeeder`: Pinned uint8 halka tamponu + CUDA Event ile 0-stall H2D -> (xb, yb).
     - `JaxBatchFeeder`: Arka plan thread + jax.device_put -> (xb, yb) veya (GA, B, L).
"""

import time
import queue
import threading
from abc import ABC, abstractmethod
from typing import Callable, Iterable, Iterator, Optional, Sequence, Tuple, Union
import numpy as np


# =========================================================
# 1. Çerçeve-Bağımsız Veri Kaynakları (ByteSource)
# =========================================================
class ByteSource(ABC):
    """Modele ham byte dizileri sağlayan soyut veri kaynağı sözleşmesi."""

    @abstractmethod
    def next_batch(self, batch_size: int, seq_len: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        """
        (batch_size, seq_len + 1) boyutunda uint8 numpy dizisi döndürür.
        `out` verilirse doğrudan o buffer'a (sıfır kopya) yazar.
        """

    def close(self) -> None:
        """Varsa açık dosya/akış kaynaklarını kapatır."""


class MemmapByteSource(ByteSource):
    """np.memmap veya uint8 numpy dizisinden rastgele (B, L+1) pencereler örnekler."""

    def __init__(self, data: Union[str, np.ndarray], seed: int = 42):
        if isinstance(data, str):
            self._arr = np.memmap(data, dtype=np.uint8, mode="r")
        else:
            self._arr = data
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._arr)

    def next_batch(self, batch_size: int, seq_len: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        max_start = len(self._arr) - seq_len - 1
        if max_start <= 0:
            raise ValueError(f"Veri kaynağı ({len(self._arr)} B) seq_len+1 ({seq_len + 1} B) için çok küçük.")
        ix = self.rng.integers(0, max_start, size=(batch_size,), dtype=np.int64)
        buf = out if out is not None else np.empty((batch_size, seq_len + 1), dtype=np.uint8)
        for r, idx in enumerate(ix):
            buf[r] = self._arr[idx : idx + seq_len + 1]
        return buf


class StreamByteSource(ByteSource):
    """
    Herhangi bir `bytes` veya `str` akışını (ör. HuggingFace streaming, JSONL, veritabanı,
    özel generator) `eos_byte` ile paketleyip kesintisiz `(B, L+1)` uint8 batch'lere dönüştürür.

    `stream_or_factory`:
      - Çağrılabilir (`() -> Iterable[bytes | str]`) ise akış bittiğinde otomatik başa sarar.
      - Tek kullanımlık iterable/iterator ise tükendiğinde StopIteration yükseltir.
    """

    def __init__(
        self,
        stream_or_factory: Union[Callable[[], Iterable[Union[bytes, bytearray, str]]], Iterable[Union[bytes, bytearray, str]]],
        eos_byte: Optional[int] = 0,
        encoding: str = "utf-8",
    ):
        self._factory = stream_or_factory if callable(stream_or_factory) else None
        self._iter: Optional[Iterator] = None if self._factory is not None else iter(stream_or_factory)
        self._eos = bytes([eos_byte]) if eos_byte is not None else b""
        self._encoding = encoding
        self._buf = bytearray()
        self._lock = threading.Lock()

    def _next_doc_bytes(self) -> bytes:
        while True:
            if self._iter is None:
                self._iter = iter(self._factory())
            try:
                item = next(self._iter)
            except StopIteration:
                if self._factory is None:
                    raise
                self._iter = iter(self._factory())
                item = next(self._iter)
            if isinstance(item, str):
                b = item.encode(self._encoding, errors="replace")
            elif isinstance(item, (bytes, bytearray, memoryview)):
                b = bytes(item)
            else:
                b = str(item).encode(self._encoding, errors="replace")
            if b:
                return b

    def _fill_at_least(self, need: int) -> None:
        while len(self._buf) < need:
            self._buf.extend(self._next_doc_bytes())
            if self._eos:
                self._buf.extend(self._eos)

    def next_batch(self, batch_size: int, seq_len: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        row_len = seq_len + 1
        need = batch_size * row_len
        buf = out if out is not None else np.empty((batch_size, row_len), dtype=np.uint8)
        with self._lock:
            self._fill_at_least(need)
            chunk = np.frombuffer(self._buf, dtype=np.uint8, count=need).reshape(batch_size, row_len)
            np.copyto(buf, chunk)
            del chunk
            del self._buf[:need]
        return buf


class TextFileByteSource(StreamByteSource):
    """Bir veya birden fazla düz metin / ham byte dosyasını RAM'e yüklemeden akışkan okur."""

    def __init__(
        self,
        paths: Union[str, Sequence[str]],
        eos_byte: Optional[int] = 0,
        chunk_bytes: int = 1 << 20,
    ):
        file_list = [paths] if isinstance(paths, str) else list(paths)
        if not file_list:
            raise ValueError("TextFileByteSource en az bir dosya yolu gerektirir.")

        def _reader():
            for p in file_list:
                with open(p, "rb") as f:
                    while True:
                        blk = f.read(chunk_bytes)
                        if not blk:
                            break
                        yield blk

        super().__init__(_reader, eos_byte=eos_byte)


def open_memmap_splits(
    path: str,
    val_fraction: float = 0.01,
    seed: int = 42,
) -> Tuple[MemmapByteSource, MemmapByteSource]:
    """Büyük ham byte dosyasını (train_source, val_source) çifti olarak açar."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    total = len(mm)
    val_size = max(100_000, int(total * val_fraction)) if total > 200_000 else max(1, int(total * val_fraction))
    split = total - val_size
    return MemmapByteSource(mm[:split], seed=seed), MemmapByteSource(mm[split:], seed=seed + 1)


# =========================================================
# 2. Backend Besleyiciler (Lazy Torch / JAX Import)
# =========================================================
class TorchBatchFeeder:
    """
    Herhangi bir `ByteSource`'tan arka plan thread + pinned uint8 halka tamponu + CUDA Event
    ile 0-stall PyTorch `(xb, yb)` tensörleri besler.
    """

    def __init__(
        self,
        source: ByteSource,
        batch_size: int,
        seq_len: int,
        device=None,
        num_buffers: int = 3,
    ):
        import torch

        self._torch = torch
        self.source = source
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_cuda = (self.device.type == "cuda")

        self.free_q: queue.Queue = queue.Queue()
        self.ready_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self._error: Optional[BaseException] = None

        for _ in range(max(2, num_buffers)):
            buf = torch.empty((batch_size, seq_len + 1), dtype=torch.uint8, pin_memory=self.is_cuda)
            ev = torch.cuda.Event() if self.is_cuda else None
            self.free_q.put((buf, ev))

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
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
            try:
                self.source.next_batch(self.batch_size, self.seq_len, out=buf.numpy())
            except BaseException as exc:
                self._error = exc
                self.ready_q.put((None, None))
                return
            self.ready_q.put((buf, ev))

    def next(self):
        buf, ev = self.ready_q.get()
        if buf is None:
            raise self._error or RuntimeError("TorchBatchFeeder durdu.")
        t = buf.to(self.device, non_blocking=self.is_cuda)
        if ev is not None:
            ev.record(self._torch.cuda.current_stream(self.device))
        self.free_q.put((buf, ev))
        t_long = t.long()
        return t_long[:, :-1], t_long[:, 1:]

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class JaxBatchFeeder:
    """
    Herhangi bir `ByteSource`'tan arka plan thread + `jax.device_put` ile
    `(xb, yb)` (`grad_accum=1` -> `(B, L)`, `grad_accum>1` -> `(GA, B, L)`) besler.
    """

    def __init__(
        self,
        source: ByteSource,
        batch_size: int,
        seq_len: int,
        grad_accum: int = 1,
        prefetch_count: int = 3,
    ):
        import jax

        self._jax = jax
        self.source = source
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.grad_accum = max(1, int(grad_accum))
        self.q: queue.Queue = queue.Queue(maxsize=max(1, prefetch_count))
        self._stop = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop:
            try:
                raw = self.source.next_batch(self.batch_size * self.grad_accum, self.seq_len).astype(np.int32)
            except BaseException as exc:
                self._error = exc
                self.q.put((None, None))
                return
            x_np, y_np = raw[:, :-1], raw[:, 1:]
            if self.grad_accum > 1:
                x_np = x_np.reshape(self.grad_accum, self.batch_size, self.seq_len)
                y_np = y_np.reshape(self.grad_accum, self.batch_size, self.seq_len)
            item = (self._jax.device_put(x_np), self._jax.device_put(y_np))
            while not self._stop:
                try:
                    self.q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next(self):
        x, y = self.q.get()
        if x is None:
            raise self._error or RuntimeError("JaxBatchFeeder durdu.")
        return x, y

    def close(self):
        self._stop = True
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=1.0)


def sample_torch_batch(source: ByteSource, batch_size: int, seq_len: int, device=None):
    """Tek seferlik değerlendirme/test batch'i (PyTorch)."""
    import torch

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = (dev.type == "cuda")
    host = torch.empty((batch_size, seq_len + 1), dtype=torch.uint8, pin_memory=is_cuda)
    source.next_batch(batch_size, seq_len, out=host.numpy())
    t = host.to(dev, non_blocking=is_cuda).long()
    return t[:, :-1], t[:, 1:]


def sample_jax_batch(source: ByteSource, batch_size: int, seq_len: int):
    """Tek seferlik değerlendirme/test batch'i (JAX)."""
    import jax.numpy as jnp

    raw = source.next_batch(batch_size, seq_len).astype(np.int32)
    return jnp.asarray(raw[:, :-1]), jnp.asarray(raw[:, 1:])


# =========================================================
# 3. Geriye Dönük Uyumluluk Yardımcıları (Mevcut Scriptler)
# =========================================================
def load_memmap_bytes(path: str, val_fraction: float = 0.01):
    """Büyük ham UTF-8 byte dosyalarını RAM'e yüklemeden np.memmap dilimleri olarak açar."""
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    total = len(mm)
    val_size = max(100_000, int(total * val_fraction)) if total > 200_000 else max(1, int(total * val_fraction))
    split = total - val_size
    return mm[:split], mm[split:]


def get_batch(split_mm: np.ndarray, batch_size: int, seq_len: int, device=None):
    """Geriye dönük uyumlu tekil PyTorch batch örnekleyici."""
    import torch

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ix = np.random.randint(0, len(split_mm) - seq_len - 1, size=(batch_size,))
    is_cuda = (dev.type == "cuda")
    host = torch.empty((batch_size, seq_len + 1), dtype=torch.uint8, pin_memory=is_cuda)
    arr = host.numpy()
    for r, idx in enumerate(ix):
        arr[r] = split_mm[idx : idx + seq_len + 1]
    t = host.to(dev, non_blocking=is_cuda).long()
    return t[:, :-1], t[:, 1:]


class AsyncMemmapPrefetcher(TorchBatchFeeder):
    """Geriye dönük uyumlu memmap -> PyTorch asenkron prefetcher."""

    def __init__(self, split_mm: np.ndarray, batch_size: int, seq_len: int, dev=None):
        super().__init__(MemmapByteSource(split_mm, seed=42), batch_size, seq_len, device=dev)
