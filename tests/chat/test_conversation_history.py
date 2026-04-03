import json

import pytest

from src.chat.converstation_history import ConversationHistory


@pytest.mark.parametrize(
    "messages,expected_flatten",
    [
        # Single user/assistant pair
        (
            [("user", "Hello"), ("assistant", "Hi there!")],
            "USER: Hello\n\nASSISTANT: Hi there!",
        ),
        # Dictionary content should be serialized
        (
            [("user", {"amount": 100, "currency": "USD"})],
            f"USER: {json.dumps({'amount': 100, 'currency': 'USD'})}",
        ),
        # Empty history
        ([], ""),
    ],
)
def test_flatten_messages(
    messages: list[tuple[str, str]], expected_flatten: str
) -> None:
    """Test that ConversationHistory.flatten() correctly formats the message history."""
    history = ConversationHistory(max_turns=5)
    for role, content in messages:
        history.append(role, content)
    assert history.flatten() == expected_flatten


@pytest.mark.parametrize(
    "max_turns,inputs,expected_messages",
    [
        # max_turns=2, 6 messages input → only last 4 messages kept
        (
            2,
            [
                ("user", "U1"),
                ("assistant", "A1"),
                ("user", "U2"),
                ("assistant", "A2"),
                ("user", "U3"),
                ("assistant", "A3"),
            ],
            ["U2", "A2", "U3", "A3"],
        ),
        # max_turns=1, 4 messages input → only last 2 messages kept
        (
            1,
            [("user", "U1"), ("assistant", "A1"), ("user", "U2"), ("assistant", "A2")],
            ["U2", "A2"],
        ),
        # max_turns=3, fewer messages than limit → all kept
        (3, [("user", "U1"), ("assistant", "A1")], ["U1", "A1"]),
    ],
)
def test_max_turns_limit(
    max_turns: int, inputs: list[tuple[str, str]], expected_messages: list[str]
) -> None:
    """Test that ConversationHistory respects the max_turns limit and retains recent messages."""
    history = ConversationHistory(max_turns=max_turns)
    for role, content in inputs:
        history.append(role, content)
    flattened = history.flatten()
    for msg in expected_messages:
        assert msg in flattened
    # Ensure older messages are removed
    for old_msg in [m for m, _ in inputs[: -max_turns * 2]]:
        assert old_msg not in flattened
