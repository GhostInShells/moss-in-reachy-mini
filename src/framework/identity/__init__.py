"""identity 模块:把"认识一个人"分成识别(recognition)与认知(cognition)两层,
由 person_id 连接。一人一目录,聚合人脸、声纹等识别手段与认知 profiles。

声纹归因(attribution 子包)2026-07-20 hearing-app-migration 步骤4 收编——
原 hearing 框架的 recognize/attribution/ + contracts/speaker.py。
attribution 内部细节多,不在顶层 re-export,消费方走
``from framework.identity.attribution import SpeakerAttributor`` 等。
"""

from framework.identity.models import Encounter, Profile, ProfileMeta, Relation
from framework.identity.person_id import make_person_id, slugify
from framework.identity.profile_store import ProfileStore
from framework.identity.recognizer import Recognizer
from framework.identity.registry import PersonRef, PersonRegistry
from framework.identity.service import IdentityService, IdentityServiceProvider
from framework.identity.channel import IdentityChannel, identity_chan
from framework.identity.person_binder import PersonBinder, PersonBinderProvider
from framework.identity.attribution import VoiceprintStore

__all__ = [
    "Encounter",
    "Profile",
    "ProfileMeta",
    "Relation",
    "make_person_id",
    "slugify",
    "ProfileStore",
    "Recognizer",
    "PersonRef",
    "PersonRegistry",
    "IdentityService",
    "IdentityServiceProvider",
    "IdentityChannel",
    "identity_chan",
    "PersonBinder",
    "PersonBinderProvider",
    "VoiceprintStore",
]
