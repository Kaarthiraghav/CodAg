"""Unit tests for user profile synthesis and implicit habit reflection."""

from pathlib import Path
from unittest.mock import MagicMock

from codag.memory.profile import ProfileEngine


def test_profile_engine_crud(tmp_path: Path):
    db_file = tmp_path / "memory.db"
    engine = ProfileEngine(db_file)

    # Initially empty
    assert engine.get_full_profile() == {}
    assert engine.format_profile_for_prompt() == ""

    # Add aspect
    engine.update_aspect(
        aspect="work_style",
        summary="Prefers structured documentation and PDF study sheets",
        details=["Requests detailed lecture notes", "Uses macOS Preview for reading"],
    )

    prof = engine.get_full_profile()
    assert "work_style" in prof
    assert len(prof["work_style"]["details"]) == 2
    assert "Requests detailed lecture notes" in prof["work_style"]["details"]

    formatted = engine.format_profile_for_prompt()
    assert "<user_profile_and_habits>" in formatted
    assert "Work Style" in formatted
    assert "Requests detailed lecture notes" in formatted


def test_profile_reflection_with_mock_llm(tmp_path: Path):
    db_file = tmp_path / "memory.db"
    engine = ProfileEngine(db_file)

    mock_llm = MagicMock()
    mock_resp = MagicMock()
    mock_resp.message.content = '{"traits": [{"aspect": "projects", "observation": "Working on Web Mining module on external drive"}, {"aspect": "work_style", "observation": "Prefers comprehensive 5-day structured study plans"}]}'
    mock_llm.chat.return_value = mock_resp

    obs = engine.reflect_on_interaction(
        turn_id="turn_123",
        user_message="In the External Hard Disk there is a folder called Web Mining. Make a study plan for 5 days.",
        assistant_message="Here is your 5-day study plan covering all topics.",
        tools_used=["files.read_file", "files.list_directory"],
        llm=mock_llm,
        model="qwen3.5:9b",
    )

    assert len(obs) == 2
    assert "Working on Web Mining module on external drive" in obs

    # Verify profile was populated
    full = engine.get_full_profile()
    assert "projects" in full
    assert "work_style" in full
    assert "Working on Web Mining module on external drive" in full["projects"]["details"]


def test_agent_run_turn_reflects_tools_used(tmp_path: Path, monkeypatch):
    """Ensure Agent.run_turn tracks executed tool names and triggers ProfileEngine reflection."""
    from codag.config import CodagConfig, PathsConfig
    from codag.core.agent import Agent
    from codag.core.types import RiskTier, ToolResult
    from codag.skills.base import tool
    from codag.skills.registry import SkillRegistry

    cfg = CodagConfig(paths=PathsConfig(data_dir=str(tmp_path)))
    registry = SkillRegistry()

    @tool(name="files.dummy_echo", tier=RiskTier.READ, description="Echo text for testing.")
    def dummy_echo(text: str) -> ToolResult:
        return ToolResult(call_id="", ok=True, content=f"echo: {text}")

    registry.register(dummy_echo)
    agent = Agent(cfg, registry=registry)
    agent.confirm_ux.request_approval = lambda *a, **kw: True

    tc = MagicMock()
    tc.id = "call_1"
    tc.function.name = "files.dummy_echo"
    tc.function.arguments = {"text": "hello"}
    tc.thought_signature = None

    resp1 = MagicMock()
    resp1.message.content = ""
    resp1.message.tool_calls = [tc]
    resp1.prompt_eval_count = 10
    resp1.eval_count = 5
    resp1.thinking_tokens = 0
    resp1.model = "qwen3.5:9b"

    resp2 = MagicMock()
    resp2.message.content = "Done echoing."
    resp2.message.tool_calls = None
    resp2.prompt_eval_count = 15
    resp2.eval_count = 6
    resp2.thinking_tokens = 0
    resp2.model = "qwen3.5:9b"

    agent.llm.chat = MagicMock(side_effect=[resp1, resp2])
    captured_tools: list[list[str]] = []

    def fake_reflect(**kwargs):
        captured_tools.append(kwargs.get("tools_used", []))
        return []

    agent.profile_engine.reflect_on_interaction = MagicMock(side_effect=fake_reflect)
    monkeypatch.setattr("codag.core.agent.extract_facts_from_user_message", lambda *a, **kw: [])

    chunks = list(agent.run_turn("read file test.txt"))
    assert any("Done echoing." in c for c in chunks)
    assert captured_tools == [["files.dummy_echo"]]
