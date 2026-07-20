"""identity 模块:把"认识一个人"分成识别(recognition)与认知(cognition)两层,
由 person_id 连接。一人一目录,聚合人脸、(将来)声纹等识别手段与认知 profiles。
"""

from framework.identity.models import Encounter, Profile, ProfileMeta, Relation
from framework.identity.person_id import make_person_id, slugify
from framework.identity.profile_store import ProfileStore
from framework.identity.recognizer import Recognizer
from framework.identity.registry import PersonRef, PersonRegistry
from framework.identity.service import IdentityService, IdentityServiceProvider
from framework.identity.channel import IdentityChannel, identity_chan
from framework.identity.voice_recognizer import VoiceRecognizer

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
    "VoiceRecognizer",
]
