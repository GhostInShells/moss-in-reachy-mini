"""Vision infer app — aiohttp HTTP server 提供视觉推理服务。

GET  /health  → 健康检查（loading / ready）
POST /detect  → 接收 JPEG bytes，query: ?face=0|1&gesture=0|1 控制检测项，返回人脸 face_id + embedding + 手势列表

依赖 matrix.cell_workspace 读取 app 专属配置与模型/画廊存储。
"""

from __future__ import annotations

import asyncio
import os

from aiohttp import web
from ghoshell_common.contracts import LoggerItf
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.contracts.configs import YamlConfigStore

from engine import VisionEngine
from settings import VisionInferSettings

_HEALTH_LOADING = {"status": "loading"}
_HEALTH_READY = {"status": "ready"}


async def main(matrix: Matrix) -> None:
    cell_ws = matrix.cell_workspace
    log = matrix.container.force_fetch(LoggerItf)

    # 读取 app 专属配置
    config_store = YamlConfigStore(cell_ws.configs())
    settings = config_store.get_or_create(VisionInferSettings())
    port: int = settings.port
    host: str = settings.host

    # 模型目录：app 专属 runtime 下的 models/vision
    model_dir = cell_ws.runtime().sub_storage("models").sub_storage("vision").abspath()
    # 人脸画廊存储：app 专属 runtime
    storage_dir = cell_ws.runtime().sub_storage("face_gallery").abspath()

    # 将 YAML config 桥接到 backend 链路（factory / model_store 仍读 env var）
    os.environ["MOSS_FACE_BACKEND"] = settings.face_backend
    os.environ["MOSS_GESTURE_BACKEND"] = settings.gesture_backend
    os.environ["MOSS_VISION_MODEL_FORMAT"] = settings.model_format

    log.info("Vision infer starting on %s:%d (model_dir=%s face=%s gesture=%s fmt=%s)",
             host, port, model_dir, settings.face_backend, settings.gesture_backend, settings.model_format)

    engine = VisionEngine(
        model_dir=model_dir, storage_dir=storage_dir, logger=log,
        face_backend_kind=settings.face_backend,
        gesture_backend_kind=settings.gesture_backend,
        cache=matrix.session.cache,
    )

    # aiohttp app
    app = web.Application()
    ready = asyncio.Event()

    async def health(_request: web.Request) -> web.Response:
        if ready.is_set():
            return web.json_response(_HEALTH_READY)
        return web.json_response(_HEALTH_LOADING)

    async def detect(request: web.Request) -> web.Response:
        if not ready.is_set():
            return web.json_response({"error": "not ready"}, status=503)
        try:
            detect_face = request.query.get("face", "1") != "0"
            detect_gesture = request.query.get("gesture", "1") != "0"
            jpeg_bytes = await request.read()
            result = await engine.detect(jpeg_bytes, detect_face=detect_face, detect_gesture=detect_gesture)
            return web.json_response(result)
        except Exception:
            log.exception("POST /detect failed")
            return web.json_response({"error": "internal error"}, status=500)

    app.router.add_get("/health", health)
    app.router.add_post("/detect", detect)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)

    try:
        await site.start()
        log.info("HTTP server listening on %s:%d", host, port)

        # 异步加载模型，加载完成后 health 切为 ready
        try:
            await engine.prepare()
            ready.set()
            log.info("VisionEngine ready")
        except Exception:
            log.exception("VisionEngine prepare failed")
    except Exception:
        log.exception("Failed to start HTTP server")
        return

    # 保持运行直到 Matrix 关闭
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        pass
    finally:
        engine.close()
        await site.stop()
        await runner.cleanup()
        log.info("Vision infer stopped")


if __name__ == "__main__":
    Matrix.discover().run(main)
