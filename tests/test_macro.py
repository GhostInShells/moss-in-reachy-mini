"""Unit tests for MacroRepository.

Covers save/load round-trip, frontmatter parsing edge cases, unicode names,
missing-file handling, and list/delete operations.
"""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ghoshell_moss.contracts import LocalStorage
from ghoshell_moss.core import ChannelCtx, MOSShell
from ghoshell_moss.core.blueprint.channel_builder import new_command
from ghoshell_moss.core.concepts.command import CommandStackResult
from ghoshell_moss.core.ctml import new_ctml_shell

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from framework.macro.commands import run_macro, save_macro
from framework.macro.repository import MacroRepository, _parse_file, _sanitise_filename


# ===================================================================
# Frontmatter parsing
# ===================================================================

class TestParseFile:
    def test_basic_round_trip(self):
        raw = (
            "---\n"
            "name: 晴天_v1\n"
            "description: 抒情风格\n"
            "---\n"
            '<apps.bodies_reachy_mini.body:dance name="groovy_sway" />\n'
        )
        meta, body = _parse_file(raw)
        assert meta["name"] == "晴天_v1"
        assert meta["description"] == "抒情风格"
        assert body.strip() == '<apps.bodies_reachy_mini.body:dance name="groovy_sway" />'

    def test_body_contains_delimiter(self):
        """Only the first two --- lines split frontmatter; body may contain more."""
        raw = (
            "---\n"
            "name: test\n"
            "---\n"
            "line one\n"
            "---\n"
            "line three\n"
        )
        meta, body = _parse_file(raw)
        assert meta["name"] == "test"
        assert "---" in body
        assert body.count("---") == 1

    def test_missing_delimiter_raises(self):
        with pytest.raises(ValueError):
            _parse_file("no frontmatter here\n")

    def test_empty_description_omitted(self):
        raw = (
            "---\n"
            "name: bare\n"
            "---\n"
            '<sleep duration="1.0" />\n'
        )
        meta, body = _parse_file(raw)
        assert meta["name"] == "bare"
        assert "description" not in meta
        assert body.strip() == '<sleep duration="1.0" />'

    def test_whitespace_after_delimiter(self):
        raw = (
            "---  \n"
            "name: spaced\n"
            "---\t\n"
            "body\n"
        )
        meta, body = _parse_file(raw)
        assert meta["name"] == "spaced"
        assert body.strip() == "body"

    def test_comments_ignored(self):
        raw = (
            "---\n"
            "name: commented\n"
            "# this is ignored\n"
            "description: real desc\n"
            "---\n"
            "body\n"
        )
        meta, body = _parse_file(raw)
        assert meta["name"] == "commented"
        assert meta["description"] == "real desc"
        assert "# this is ignored" not in meta.values()

    def test_colon_in_value_preserved(self):
        raw = (
            "---\n"
            "name: test\n"
            "url: https://example.com:8080/path\n"
            "---\n"
            "body\n"
        )
        meta, body = _parse_file(raw)
        assert meta["url"] == "https://example.com:8080/path"


# ===================================================================
# Filename sanitisation
# ===================================================================

class TestSanitiseFilename:
    def test_unicode_preserved(self):
        assert _sanitise_filename("晴天_v1") == "晴天_v1"

    def test_special_chars_replaced(self):
        assert _sanitise_filename("a/b\\c") == "a_b_c"

    def test_whitespace_collapsed(self):
        assert _sanitise_filename("hello   world") == "hello_world"

    def test_multiple_underscores_collapsed(self):
        assert _sanitise_filename("a!!!b") == "a_b"

    def test_empty_string(self):
        assert _sanitise_filename("") == ""

    def test_only_special_chars(self):
        assert _sanitise_filename("!!!") == ""

    def test_leading_trailing_underscores_stripped(self):
        assert _sanitise_filename("!hello!") == "hello"


# ===================================================================
# MacroRepository
# ===================================================================

class TestMacroRepository:
    @pytest.fixture
    def repo(self, tmp_path):
        storage = LocalStorage(tmp_path / "ctml_macros")
        return MacroRepository(storage)

    def test_save_and_load(self, repo):
        repo.save("test_pb", "A test macro", '<sleep duration="1.0" />\n')
        meta, body = repo.load("test_pb")
        assert meta["name"] == "test_pb"
        assert meta["description"] == "A test macro"
        assert body.strip() == '<sleep duration="1.0" />'

    def test_save_overwrites(self, repo):
        repo.save("dup", "first", "<a />")
        repo.save("dup", "second", "<b />")
        meta, body = repo.load("dup")
        assert meta["description"] == "second"
        assert body.strip() == "<b />"

    def test_load_missing_raises(self, repo):
        with pytest.raises(FileNotFoundError):
            repo.load("nonexistent")

    def test_delete_existing(self, repo):
        repo.save("to_delete", "desc", "<c />")
        assert repo.delete("to_delete") is True
        with pytest.raises(FileNotFoundError):
            repo.load("to_delete")

    def test_delete_missing(self, repo):
        assert repo.delete("never_existed") is False

    def test_list_macros_sorted(self, repo):
        repo.save("zebra", "z", "")
        repo.save("alpha", "a", "")
        repo.save("beta", "b", "")
        results = repo.list_macros()
        names = [r["name"] for r in results]
        assert names == ["alpha", "beta", "zebra"]

    def test_list_skips_corrupt(self, repo):
        repo.save("good", "g", "<ok />")
        bad_path = repo._storage.abspath() / "bad.ctml"
        bad_path.write_text("not valid frontmatter\n", encoding="utf-8")
        results = repo.list_macros()
        assert len(results) == 1
        assert results[0]["name"] == "good"

    def test_unicode_name_round_trip(self, repo):
        repo.save("晴天_v1", "抒情风格", '<dance name="sway" />\n')
        meta, body = repo.load("晴天_v1")
        assert meta["name"] == "晴天_v1"
        assert "晴天" in str(repo._storage.abspath() / _sanitise_filename("晴天_v1"))

    def test_list_empty(self, repo):
        assert repo.list_macros() == []

    def test_load_malformed_raises(self, repo):
        bad_path = repo._storage.abspath() / "bad.ctml"
        bad_path.write_text("not valid frontmatter\n", encoding="utf-8")
        with pytest.raises(ValueError):
            repo.load("bad")

    def test_list_ignores_non_ctml(self, repo):
        """非 .ctml 文件不应出现在 list_macros 结果中。"""
        repo.save("keep", "k", "<ok />")
        repo._storage.put("notes.txt", b"just text")
        results = repo.list_macros()
        assert len(results) == 1
        assert results[0]["name"] == "keep"

    def test_save_empty_body(self, repo):
        filename = repo.save("empty_body", "no ctml", "")
        meta, body = repo.load("empty_body")
        assert meta["name"] == "empty_body"
        assert body.strip() == ""
        assert filename == "empty_body.ctml"

    def test_save_returns_filename(self, repo):
        filename = repo.save("ret_test", "desc", "<cmd />")
        assert filename == "ret_test.ctml"

    def test_multiple_macros_isolated(self, repo):
        repo.save("a", "first", "<a />")
        repo.save("b", "second", "<b />")
        meta_a, body_a = repo.load("a")
        meta_b, body_b = repo.load("b")
        assert meta_a["name"] == "a"
        assert body_a.strip() == "<a />"
        assert meta_b["name"] == "b"
        assert body_b.strip() == "<b />"


# ===================================================================
# save_macro / run_macro commands
# ===================================================================

class TestSaveMacroCommand:
    async def _ctml_stream(self, *contents):
        for c in contents:
            yield MagicMock(content=c)

    @pytest.mark.asyncio
    async def test_success(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro(
                "morning_routine",
                self._ctml_stream('<move joint="head" angle="0"/>'),
                description="开机问候流程",
            )

        assert "saved" in result.lower()
        meta, body = repo.load("morning_routine")
        assert meta["description"] == "开机问候流程"
        assert body.strip() == '<move joint="head" angle="0"/>'

    @pytest.mark.asyncio
    async def test_empty_body_returns_error(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro("empty", self._ctml_stream(), description="no body")

        assert "error" in result.lower()
        assert repo.list_macros() == []

    @pytest.mark.asyncio
    async def test_error_propagates(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            with patch.object(repo, "save", side_effect=RuntimeError("disk full")):
                with pytest.raises(RuntimeError, match="disk full"):
                    await save_macro("x", self._ctml_stream("<a/>"), description="y")


class TestSaveMacroRunMode:
    async def _ctml_stream(self, *contents):
        for c in contents:
            yield MagicMock(content=c)

    @pytest.mark.asyncio
    async def test_returns_CommandStackResult(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro(
                "run_test",
                self._ctml_stream('<echo text="hello"/>'),
                mode="run",
            )

        assert isinstance(result, CommandStackResult)

    @pytest.mark.asyncio
    async def test_executes_tasks(self, tmp_path):
        """mode=run streams tasks for execution (like run_macro)."""
        recorded = []

        async def echo(text: str):
            recorded.append(text)

        shell = new_ctml_shell()
        shell.main_channel.build.add_command(new_command(echo, name="echo"))

        async with shell:
            storage = LocalStorage(tmp_path / "macros")
            repo = MacroRepository(storage)

            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await save_macro(
                    "greet",
                    self._ctml_stream('<echo text="hello"/>\n<echo text="world"/>'),
                    description="greeting macro",
                    mode="run",
                )
                assert isinstance(result, CommandStackResult)

                tasks = []
                async with result:
                    async for task in result:
                        tasks.append(task)

                for task in tasks:
                    shell.push_task(task)
                await asyncio.sleep(0.5)
                await shell.wait_until_idle()

            assert recorded == ["hello", "world"]

    @pytest.mark.asyncio
    async def test_saves_on_callback(self, tmp_path):
        """save only happens when callback fires (after framework finishes tasks)."""
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro(
                "save_test",
                self._ctml_stream("<a/>"),
                description="callback test",
                mode="run",
            )

        # Before callback: macro not on disk
        with pytest.raises(FileNotFoundError):
            repo.load("save_test")

        # Trigger callback (framework does this after all tasks finish)
        owner = MagicMock()
        owner.done.return_value = False
        await result.callback(owner)

        # After callback: macro saved
        meta, _ = repo.load("save_test")
        assert meta["name"] == "save_test"
        assert meta["description"] == "callback test"

    @pytest.mark.asyncio
    async def test_empty_body_returns_error(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro(
                "empty",
                self._ctml_stream(),
                mode="run",
            )

        assert isinstance(result, str)
        assert "error" in result.lower()
        assert repo.list_macros() == []

    @pytest.mark.asyncio
    async def test_save_not_called_before_callback(self, tmp_path):
        """Save should only happen in callback, not during token collection."""
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await save_macro(
                "lazy_save",
                self._ctml_stream("<echo text='hi'/>"),
                mode="run",
            )

        # Macro should NOT be saved yet — callback hasn't fired
        with pytest.raises(FileNotFoundError):
            repo.load("lazy_save")


class TestRunMacroCommand:
    @pytest.mark.asyncio
    async def test_end_to_end(self, tmp_path):
        recorded = []

        async def echo(text: str):
            recorded.append(text)

        shell = new_ctml_shell()
        shell.main_channel.build.add_command(new_command(echo, name="echo"))

        async with shell:
            storage = LocalStorage(tmp_path / "macros")
            repo = MacroRepository(storage)
            repo.save("greet", "greeting", '<echo text="hello"/>\n<echo text="world"/>')

            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await run_macro("greet")
                assert isinstance(result, CommandStackResult)

                tasks = []
                async with result:
                    async for task in result:
                        tasks.append(task)

                for task in tasks:
                    shell.push_task(task)
                await asyncio.sleep(0.5)
                await shell.wait_until_idle()

            assert recorded == ["hello", "world"]

    @pytest.mark.asyncio
    async def test_not_found_with_hint(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        repo.save("macro_a", "a", "<a/>")
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await run_macro("missing")

        assert "not found" in result.lower()
        assert "macro_a" in result

    @pytest.mark.asyncio
    async def test_not_found_empty(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await run_macro("missing")

        assert "not found" in result.lower()
        assert "no macros found" in result.lower()

    @pytest.mark.asyncio
    async def test_corrupt_macro(self, tmp_path):
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        storage.put("bad.ctml", b"not valid frontmatter\n")
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await run_macro("bad")

        assert "corrupt" in result.lower()

    @pytest.mark.asyncio
    async def test_rejects_malformed_body(self, tmp_path):
        """run_macro validates CTML body; returns error on malformed XML (unquoted attr)."""
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        # Save malformed CTML (unquoted attribute value — valid XML requires quotes)
        repo.save("bad", "test", '<sleep duration=1.0/>')
        shell = new_ctml_shell()

        async with shell:
            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await run_macro("bad")

        assert isinstance(result, str)
        assert "invalid" in result.lower()

    @pytest.mark.asyncio
    async def test_rejects_empty_body(self, tmp_path):
        """run_macro returns error for empty CTML body."""
        storage = LocalStorage(tmp_path / "macros")
        repo = MacroRepository(storage)
        repo.save("bare", "empty body", "")
        shell = new_ctml_shell()

        original = ChannelCtx.get_contract

        def _get(contract):
            if contract is MacroRepository:
                return repo
            if contract is MOSShell:
                return shell
            return original(contract)

        with patch.object(ChannelCtx, "get_contract", side_effect=_get):
            result = await run_macro("bare")

        assert isinstance(result, str)
        assert "empty" in result.lower()


# ===================================================================
# ignore_wrong_command — unknown channels silently skipped
# ===================================================================

class TestIgnoreWrongCommand:
    """Commands for non-existent channels should be silently skipped."""

    @pytest.mark.asyncio
    async def test_run_macro_skips_unknown_channel(self, tmp_path):
        """run_macro with unknown channel (e.g. xgo not connected) should not fail."""
        recorded = []

        async def echo(text: str):
            recorded.append(text)

        shell = new_ctml_shell()
        shell.main_channel.build.add_command(new_command(echo, name="echo"))

        async with shell:
            storage = LocalStorage(tmp_path / "macros")
            repo = MacroRepository(storage)
            # Mix of valid command (echo on main) and unknown channel (xgo:bark)
            repo.save(
                "mixed",
                "mixed channels",
                '<echo text="hello"/>\n'
                '<xgo:bark name="woof"/>\n'
                '<echo text="world"/>',
            )

            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await run_macro("mixed")
                assert isinstance(result, CommandStackResult)

                tasks = []
                async with result:
                    async for task in result:
                        tasks.append(task)

                for task in tasks:
                    shell.push_task(task)
                await asyncio.sleep(0.5)
                await shell.wait_until_idle()

        # Valid commands should still execute
        assert recorded == ["hello", "world"]

    @pytest.mark.asyncio
    async def test_run_macro_all_unknown_channels(self, tmp_path):
        """run_macro with only unknown channel commands should not fail, just be empty."""
        recorded = []

        async def echo(text: str):
            recorded.append(text)

        shell = new_ctml_shell()
        shell.main_channel.build.add_command(new_command(echo, name="echo"))

        async with shell:
            storage = LocalStorage(tmp_path / "macros")
            repo = MacroRepository(storage)
            repo.save(
                "only_xgo",
                "only unknown",
                '<xgo:bark name="woof"/>\n'
                '<jetarm:motion name="wave"/>',
            )

            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await run_macro("only_xgo")
                assert isinstance(result, CommandStackResult)

                tasks = []
                async with result:
                    async for task in result:
                        tasks.append(task)

                for task in tasks:
                    shell.push_task(task)
                await asyncio.sleep(0.5)
                await shell.wait_until_idle()

        # No valid commands executed, no error raised
        assert recorded == []

    @pytest.mark.asyncio
    async def test_save_macro_run_mode_skips_unknown_channel(self, tmp_path):
        """save_macro mode=run should also skip unknown channels."""
        recorded = []

        async def echo(text: str):
            recorded.append(text)

        shell = new_ctml_shell()
        shell.main_channel.build.add_command(new_command(echo, name="echo"))

        async def _ctml_stream(*contents):
            for c in contents:
                yield MagicMock(content=c)

        async with shell:
            storage = LocalStorage(tmp_path / "macros")
            repo = MacroRepository(storage)

            original = ChannelCtx.get_contract

            def _get(contract):
                if contract is MacroRepository:
                    return repo
                if contract is MOSShell:
                    return shell
                return original(contract)

            with patch.object(ChannelCtx, "get_contract", side_effect=_get):
                result = await save_macro(
                    "mixed_run",
                    _ctml_stream(
                        '<echo text="hello"/>\n'
                        '<xgo:bark name="woof"/>\n'
                        '<echo text="world"/>',
                    ),
                    mode="run",
                )
                assert isinstance(result, CommandStackResult)

                tasks = []
                async with result:
                    async for task in result:
                        tasks.append(task)

                for task in tasks:
                    shell.push_task(task)
                await asyncio.sleep(0.5)
                await shell.wait_until_idle()

        assert recorded == ["hello", "world"]
