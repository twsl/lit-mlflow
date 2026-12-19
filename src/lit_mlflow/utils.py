from lightning.fabric.accelerators.cpu import CPUAccelerator
from lightning.fabric.accelerators.cuda import CUDAAccelerator
from lightning.fabric.accelerators.mps import MPSAccelerator
from lightning.fabric.accelerators.xla import XLAAccelerator

ACCELERATOR_NICK_NAMES = {
    CPUAccelerator.name(): "Cpu",
    CUDAAccelerator.name(): "Gpu",
    MPSAccelerator.name(): "MpsDevice",
    XLAAccelerator.name(): "Tpu",
}
