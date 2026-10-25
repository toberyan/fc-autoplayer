"""L0 内核：nes-py 子进程、共享内存帧、Unix socket 命令通道。"""

from .client import KernelClient, KernelError, run_boot
from .protocol import FRAME_H, FRAME_W

__all__ = ["KernelClient", "KernelError", "run_boot", "FRAME_H", "FRAME_W"]
