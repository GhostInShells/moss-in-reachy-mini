"""VideoGenerator — 视频生成领域接口 + 豆包 Seedance 2.0 实现 + IoC Provider.

设计：
  VideoGenerator (ABC)              — 领域接口
  VideoGenerationResult             — 值对象
  VideoGenerationStatus              — 枚举
  BaseVideoGenerator (ABC)           — 抽象基类，提供状态管理 + 下载转码
  DoubaoVideoGenerator               — 豆包 Seedance 2.0 实现
  DoubaoVideoGeneratorProvider       — IoC Provider

与图片生成(image_generator.py)的架构差异：
  图片 API 同步返回 URL；视频 API 异步：提交 → task_id → 轮询 → 下载。
  因此 VideoGenerator 内部使用 asyncio.create_task 后台轮询，generate() 非阻塞。
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

import aiohttp
from pydantic import BaseModel

from ghoshell_container import Provider, IoCContainer
from ghoshell_moss.message import unique_id

def _log_v(msg: str) -> None:
    """genkits/video 内部日志，写 stderr + flush。"""
    print(f"[genvideo {os.getpid()}] {msg}", file=sys.stderr, flush=True)


# ── 值对象 ──────────────────────────────────────────────────────────


class VideoGenerationStatus(Enum):
    PENDING = "pending"       # 已提交给 API，等待中
    RUNNING = "running"       # API 端 queued/running，生成中
    COMPLETED = "completed"   # 下载+转码完成，locator 可用
    FAILED = "failed"         # API 错误 或 超时


class VideoGenerationResult(BaseModel):
    """单次视频生成的结果值对象。"""

    tag: str
    prompt: str
    status: VideoGenerationStatus
    locator: str | None = None          # local-webm://workspace-assets/{id}
    error: str | None = None
    resolution: str = "720p"
    ratio: str = "16:9"
    duration: int = 5
    generate_audio: bool = True
    created_at: float = 0.0             # epoch 秒
    finished_at: float = 0.0


# ── 领域接口 ────────────────────────────────────────────────────────


class VideoGenerator(ABC):
    """视频生成领域接口。"""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        tag: str = "",
        *,
        reference_images: list[str] | None = None,
        reference_videos: list[str] | None = None,
        reference_audios: list[str] | None = None,
        resolution: str = "720p",
        ratio: str = "16:9",
        duration: int = 5,
        generate_audio: bool = True,
    ) -> str | None:
        """提交视频生成任务，返回内部 task_id。完成后通过 Signal 通知。

        :return: 内部 task_id 字符串，Ghost 可据此跟踪。
        """
        ...

    @abstractmethod
    def get_state(self) -> dict[str, VideoGenerationResult]:
        """返回当前内存中的任务状态映射 (task_id → result)。"""
        ...


# ── 共用父类 ──────────────────────────────────────────────────────


class BaseVideoGenerator(VideoGenerator, ABC):
    """状态管理 + API 轮询，供具体 VideoGenerator 实现复用。转码由 LocalWebmStorage 负责。"""

    # 子类必须设置
    TASK_ENDPOINT: str = ""
    DEFAULT_MODEL: str = ""
    POLL_INTERVAL: int = 5       # 轮询间隔（秒）
    MAX_WAIT: int = 600          # 最大等待（秒），超时标记失败

    def __init__(self, api_key: str, storage):
        self._api_key = api_key
        self._storage = storage           # LocalWebmStorage 实例
        self._state: dict[str, VideoGenerationResult] = {}
        self._poll_tasks: dict[str, asyncio.Task] = {}

    # -- 子类必须实现 -------------------------------------------------

    @abstractmethod
    async def _submit_task(
        self,
        session: aiohttp.ClientSession,
        body: dict,
        headers: dict,
    ) -> str:
        """提交生成任务，返回 API 端的 task_id。失败抛异常。"""
        ...

    @abstractmethod
    async def _check_status(
        self,
        session: aiohttp.ClientSession,
        api_task_id: str,
        headers: dict,
    ) -> dict:
        """单次查询任务状态，返回 API 响应的完整 dict。"""
        ...

    @abstractmethod
    def _extract_video_url(self, result: dict) -> str:
        """从完成的 API 响应中提取视频下载 URL。"""
        ...

    @abstractmethod
    def _build_content(self, prompt: str, **kwargs) -> list[dict]:
        """构建 API content[] 数组。"""
        ...

    # -- 公开接口 -----------------------------------------------------

    async def generate(
        self,
        prompt: str,
        tag: str = "",
        *,
        reference_images: list[str] | None = None,
        reference_videos: list[str] | None = None,
        reference_audios: list[str] | None = None,
        resolution: str = "720p",
        ratio: str = "16:9",
        duration: int = 5,
        generate_audio: bool = True,
    ) -> str | None:
        task_id = unique_id()
        self._begin(
            task_id, tag, prompt,
            resolution=resolution, ratio=ratio,
            duration=duration, generate_audio=generate_audio,
        )

        body = {
            "model": self.DEFAULT_MODEL,
            "content": self._build_content(
                prompt,
                reference_images=reference_images or [],
                reference_videos=reference_videos or [],
                reference_audios=reference_audios or [],
            ),
            "resolution": resolution,
            "ratio": ratio,
            "duration": duration,
            "generate_audio": generate_audio,
            "watermark": False,
        }
        headers = self._headers()

        try:
            connector = aiohttp.TCPConnector(
                limit=1, force_close=True, enable_cleanup_closed=True,
            )
            timeout = aiohttp.ClientTimeout(total=30, connect=15)
            async with aiohttp.ClientSession(
                connector=connector, timeout=timeout,
            ) as session:
                api_task_id = await self._submit_task(session, body, headers)
            _log_v(
                f"gen: submit OK task={task_id[:12]} api_task={api_task_id}"
            )
        except Exception as e:
            _log_v(
                f"gen: submit FAILED task={task_id[:12]} "
                f"exc={type(e).__name__}: {e}"
            )
            self._finish(task_id, VideoGenerationStatus.FAILED,
                         error=f"submit failed: {type(e).__name__}: {e}")
            return task_id

        # 启动后台轮询，不阻塞
        self._poll_tasks[task_id] = asyncio.create_task(
            self._poll_loop(task_id, api_task_id)
        )
        _log_v(f"gen: poll task created for {task_id[:12]}")
        return task_id

    def get_state(self) -> dict[str, VideoGenerationResult]:
        return dict(self._state)

    # -- 内部 ---------------------------------------------------------

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

    def _begin(self, task_id: str, tag: str, prompt: str, **kwargs) -> None:
        self._state[task_id] = VideoGenerationResult(
            tag=tag, prompt=prompt,
            status=VideoGenerationStatus.PENDING,
            created_at=time.time(),
            **kwargs,
        )
        _log_v(f"gen: begin task={task_id[:12]} tag={tag!r} prompt={prompt[:60]!r}")

    def _finish(self, task_id: str, status: VideoGenerationStatus,
                **updates) -> VideoGenerationResult:
        result = self._state[task_id].model_copy(
            update={"finished_at": time.time(), "status": status, **updates}
        )
        self._state[task_id] = result
        locator = updates.get("locator", "")
        error = updates.get("error", "")
        _log_v(
            f"gen: finish task={task_id[:12]} status={status.value} "
            f"locator={locator!r} error={error!r}"
        )
        return result

    def _mark_running(self, task_id: str) -> None:
        """首次从 PENDING → RUNNING 时调用，避免重复写入。"""
        if self._state[task_id].status == VideoGenerationStatus.PENDING:
            self._state[task_id] = self._state[task_id].model_copy(
                update={"status": VideoGenerationStatus.RUNNING}
            )

    async def _poll_loop(self, task_id: str, api_task_id: str) -> None:
        """后台轮询 API 任务状态直到终态。"""
        waited = 0
        while waited < self.MAX_WAIT:
            await asyncio.sleep(self.POLL_INTERVAL)
            waited += self.POLL_INTERVAL

            try:
                connector = aiohttp.TCPConnector(
                    limit=1, force_close=True, enable_cleanup_closed=True,
                )
                timeout = aiohttp.ClientTimeout(total=15, connect=10)
                async with aiohttp.ClientSession(
                    connector=connector, timeout=timeout,
                ) as session:
                    result = await self._check_status(
                        session, api_task_id, self._headers(),
                    )
            except Exception as e:
                self._finish(task_id, VideoGenerationStatus.FAILED,
                             error=f"poll failed: {type(e).__name__}: {e}")
                self._poll_tasks.pop(task_id, None)
                return

            status = result.get("status", "")

            if status in ("queued", "running"):
                self._mark_running(task_id)
                _log_v(
                    f"poll: {task_id[:12]} status={status} "
                    f"waited={waited}s"
                )
            elif status == "succeeded":
                mp4_path = None
                try:
                    video_url = self._extract_video_url(result)
                    _log_v(
                        f"poll: {task_id[:12]} succeeded, "
                        f"video_url={'...' if video_url else 'EMPTY'}"
                    )
                    if not video_url:
                        raise RuntimeError("no video URL in response")
                    mp4_path = await self._download_mp4(video_url)
                    locator = await self._store_video(
                        mp4_path, task_id,
                        prompt=self._state[task_id].prompt,
                    )
                    self._finish(task_id, VideoGenerationStatus.COMPLETED,
                                 locator=locator)
                except Exception as e:
                    if mp4_path and mp4_path.exists():
                        mp4_path.unlink(missing_ok=True)
                    self._finish(task_id, VideoGenerationStatus.FAILED,
                                 error=f"download/convert: {type(e).__name__}: {e}")
                self._poll_tasks.pop(task_id, None)
                return
            elif status in ("failed", "cancelled", "expired"):
                err_info = ""
                err_obj = result.get("error")
                if isinstance(err_obj, dict):
                    err_info = f"{err_obj.get('code', '')} - {err_obj.get('message', '')}"
                else:
                    err_info = str(err_obj) if err_obj else status
                _log_v(
                    f"poll: {task_id[:12]} API status={status} "
                    f"waited={waited}s error={err_info!r}"
                )
                self._finish(task_id, VideoGenerationStatus.FAILED, error=err_info)
                self._poll_tasks.pop(task_id, None)
                return

        # 超时
        _log_v(f"poll: {task_id[:12]} TIMEOUT after {self.MAX_WAIT}s")
        self._finish(task_id, VideoGenerationStatus.FAILED,
                     error=f"timeout: {self.MAX_WAIT}s")
        self._poll_tasks.pop(task_id, None)

    async def _download_mp4(self, url: str) -> Path:
        """下载 mp4 视频，返回临时文件路径。转码由 LocalWebmStorage.put() 统一负责。"""
        connector = aiohttp.TCPConnector(
            limit=1, force_close=True, enable_cleanup_closed=True,
        )
        timeout = aiohttp.ClientTimeout(total=120, connect=30, sock_read=120)
        async with aiohttp.ClientSession(
            connector=connector, timeout=timeout,
        ) as session:
            async with session.get(url) as resp:
                resp.raise_for_status()
                content = await resp.read()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(content)
            return Path(tmp.name)

    async def _store_video(
        self, mp4_path: Path, task_id: str, *, prompt: str = "",
    ) -> str:
        """将 mp4 存入 LocalWebmStorage（由 Storage 统一转码为 WebM），返回 locator。

        LocalWebmStorage.put() 负责 ffmpeg 转码（VP9 + Opus），
        调用者负责传入正确的 file_name 确保 locator 路径与实际文件名一致。
        """
        from framework.resources.local_video import LocalWebmInfo, LocalWebmItem

        webm_name = f"genvideo_{task_id}.webm"
        info = LocalWebmInfo(
            host="workspace-assets",
            path=f"genvideo_{task_id}.webm",
            description=prompt[:200],
            file_name=webm_name,
        )
        item = LocalWebmItem(info, str(mp4_path))
        _log_v(f"store: transcoding {task_id[:12]} mp4→webm...")
        locator = await self._storage.put(item)
        _log_v(f"store: done {task_id[:12]} locator={locator}")
        # 清理 mp4 临时文件（转码后的 webm 已由 Storage 保管）
        mp4_path.unlink(missing_ok=True)
        return locator


# ── 豆包 Seedance 2.0 实现 ───────────────────────────────────────────


class DoubaoVideoGenerator(BaseVideoGenerator):
    """豆包 Seedance 2.0 视频生成。"""

    TASK_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
    DEFAULT_MODEL = "doubao-seedance-2-0-260128"
    POLL_INTERVAL = 5
    MAX_WAIT = 600

    def __init__(self, api_key: str, storage):
        BaseVideoGenerator.__init__(self, api_key, storage)

    def _build_content(
        self,
        prompt: str,
        *,
        reference_images: list[str] | None = None,
        reference_videos: list[str] | None = None,
        reference_audios: list[str] | None = None,
    ) -> list[dict]:
        content: list[dict] = [
            {"type": "text", "text": prompt},
        ]

        for url in (reference_images or []):
            url = url.strip()
            if url:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": url},
                    "role": "reference_image",
                })

        for url in (reference_videos or []):
            url = url.strip()
            if url:
                content.append({
                    "type": "video_url",
                    "video_url": {"url": url},
                    "role": "reference_video",
                })

        for url in (reference_audios or []):
            url = url.strip()
            if url:
                content.append({
                    "type": "audio_url",
                    "audio_url": {"url": url},
                    "role": "reference_audio",
                })

        return content

    async def _submit_task(
        self,
        session: aiohttp.ClientSession,
        body: dict,
        headers: dict,
    ) -> str:
        async with session.post(
            self.TASK_ENDPOINT, json=body, headers=headers,
        ) as resp:
            data = await resp.json()

        if "error" in data:
            err = data["error"]
            raise RuntimeError(
                f"API error: {err.get('code', '')} - {err.get('message', '')}"
            )

        task_id = data.get("id") or data.get("task_id")
        if not task_id:
            raise RuntimeError(
                f"no task_id in response: {str(data)[:300]}"
            )
        return task_id

    async def _check_status(
        self,
        session: aiohttp.ClientSession,
        api_task_id: str,
        headers: dict,
    ) -> dict:
        query_url = f"{self.TASK_ENDPOINT}/{api_task_id}"
        async with session.get(query_url, headers=headers) as resp:
            data = await resp.json()

        if "error" in data:
            err = data["error"]
            raise RuntimeError(
                f"API error: {err.get('code', '')} - {err.get('message', '')}"
            )
        return data

    def _extract_video_url(self, result: dict) -> str:
        """兼容两种格式：
        格式1（官方）: content 是 object，有 video_url 字符串字段
        格式2（旧文档）: content 是数组，遍历找 type=video_url 的项
        """
        content = result.get("content", {})

        # 格式 1：content 是 dict，直接取 video_url
        if isinstance(content, dict):
            url = content.get("video_url", "")
            if isinstance(url, str) and url:
                return url
            if isinstance(url, dict):
                return url.get("url", "")

        # 格式 2：content 是 list，遍历找 video_url
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "video_url":
                    url_obj = item.get("video_url", "")
                    if isinstance(url_obj, str):
                        return url_obj
                    if isinstance(url_obj, dict):
                        return url_obj.get("url", "")

        # 备选：顶层 video_url
        url = result.get("video_url", "")
        if isinstance(url, str) and url:
            return url
        if isinstance(url, dict):
            return url.get("url", "")

        return ""


# ── IoC Provider ───────────────────────────────────────────────────


class DoubaoVideoGeneratorProvider(Provider[VideoGenerator]):
    """IoC Provider：豆包 Seedance 2.0 视频生成。"""

    def singleton(self) -> bool:
        return True

    def factory(self, con: IoCContainer) -> VideoGenerator:
        from ghoshell_moss.contracts.workspace import Workspace
        from framework.resources.local_video import LocalWebmStorage

        workspace = con.force_fetch(Workspace)
        data_dir = workspace.assets().abspath() / "videos"
        storage = LocalWebmStorage(data_dir, host="workspace-assets")
        api_key = os.getenv("VOLCENGINE_API_KEY", "")
        _log_v(f"provider: creating DoubaoVideoGenerator (api_key={'set' if api_key else 'MISSING'})")
        return DoubaoVideoGenerator(
            api_key=api_key,
            storage=storage,
        )
