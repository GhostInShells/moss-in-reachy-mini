import onnxruntime as ort


def create_session_options(
    enable_mem_arena: bool = False,
    enable_mem_pattern: bool = False,
) -> ort.SessionOptions:
    """创建 ONNX SessionOptions。无全局状态，FacePerceiver 初始化时调用。"""
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = enable_mem_arena
    opts.enable_mem_pattern = enable_mem_pattern
    return opts
