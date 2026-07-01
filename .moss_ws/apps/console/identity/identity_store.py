"""读 identity 名册 → JSON,供前端侧栏渲染。

走 Storage 抽象(PersonRegistry / ProfileStore)读户口与认知;faces/voice 的**文件
列表**因 Storage 协议无列目录能力,通过 `sub_storage(...).abspath()` 拿到目录再枚举
(与 enroll_voice.py 同法),不硬编码裸路径。
"""

from pathlib import Path

from ghoshell_moss.contracts import Storage

from framework.identity import PersonRegistry, ProfileStore

_IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
_AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
_VOICE_EMB = "voice_ecapa.json"  # 存在即「已录入声纹」的硬证据


class IdentityStore:
    def __init__(self, workspace) -> None:
        # 用框架注入的 workspace,别自建 LocalWorkspace —— 后者的 runtime() 会解析到
        # 项目根 /runtime 而非 .moss_ws/runtime,导致读不到名册(且违反裸路径约定)。
        self._identity: Storage = workspace.runtime().sub_storage("identity")
        self._registry = PersonRegistry(self._identity)
        self._profiles = ProfileStore(self._identity)

    # -- 目录定位(经 Storage 抽象,不碰裸路径) --

    def _person_dir(self, pid: str, sub: str) -> Path:
        return Path(self._identity.sub_storage(pid).sub_storage(sub).abspath())

    def identity_root(self) -> Path:
        return Path(self._identity.abspath())

    def _list_media(self, pid: str, sub: str, exts: set[str]) -> list[str]:
        d = self._person_dir(pid, sub)
        if not d.is_dir():
            return []
        return sorted(
            p.name for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts
        )

    def _has_voice_embedding(self, pid: str) -> bool:
        return (self._person_dir(pid, "embeddings") / _VOICE_EMB).is_file()

    # -- 对外 --

    def list_people(self) -> list[dict]:
        people: list[dict] = []
        for ref in self._registry.list(enabled_only=True):
            pid = ref.person_id
            profile = self._profiles.load(pid)
            name = profile.meta.name if profile and profile.meta.name else pid
            faces = self._list_media(pid, "faces", _IMG_EXT)
            voices = self._list_media(pid, "voice", _AUDIO_EXT)
            has_voice = self._has_voice_embedding(pid) or bool(
                profile and profile.meta.voice
            )
            people.append(
                {
                    "person_id": pid,
                    "name": name,
                    "has_voice": has_voice,
                    "has_face": bool(profile and profile.meta.face),
                    "faces": [f"/media/{pid}/faces/{n}" for n in faces],
                    "voices": [
                        {"name": n, "url": f"/media/{pid}/voice/{n}"} for n in voices
                    ],
                }
            )
        # 有声纹的人排前面,其次按名字,稳定可读。
        people.sort(key=lambda p: (not p["has_voice"], p["name"]))
        return people

    def media_path(self, pid: str, sub: str, filename: str) -> Path | None:
        """把 (pid, sub, filename) 解析成 identity 目录内的真实文件,防路径穿越。"""
        if sub not in ("faces", "voice"):
            return None
        base = self._person_dir(pid, sub).resolve()
        target = (base / filename).resolve()
        if base not in target.parents or not target.is_file():
            return None
        return target
