"""Structured file editor — vendored from MOSShell (Anthropic text_editor 血统).

五动词契约 view/create/str_replace/insert/undo_edit,挂 ghost 层 main channel
(``editor_chan``, 仿 ``framework/desktop`` 先例)。vendor 细节见
``_openhands/UPSTREAM.md``;设计决策见 feature
``file-editor-ghost-channel``。
"""

from framework.editor._default import DefaultFileEditor
from framework.editor.channel import (
    build_file_editor_channel,
    editor_chan,
    new_file_editor_channel,
)
from framework.editor.contracts_file_editor import (
    FileEditor,
    FileEditorError,
    FileEditorResult,
    FileValidationError,
    NoEditHistoryError,
    ParameterInvalidError,
    ParameterMissingError,
)

__all__ = [
    "build_file_editor_channel",
    "editor_chan",
    "new_file_editor_channel",
    "DefaultFileEditor",
    "FileEditor",
    "FileEditorResult",
    "FileEditorError",
    "ParameterMissingError",
    "ParameterInvalidError",
    "FileValidationError",
    "NoEditHistoryError",
]
