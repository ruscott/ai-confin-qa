import json


class ConversationHistory:
    """Flat storage of user & assistant messages with max_turns limit."""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self.history: list[dict[str, str]] = []

    @property
    def messages(self):
        return self.history
    
    def append(self, role: str, content: str | dict[str, str]) -> None:
        """Add a message to the history, ensuring max_turns limit is respected."""
        if isinstance(content, dict):
            content = json.dumps(content)
        self.history.append({"role": role, "content": str(content)})

        # Keep only the last `max_turns` exchanges (user+assistant)
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2 :]

    def flatten(self) -> str:
        """Flatten all messages into a single string for OpenAIChatModel."""
        lines = []
        for msg in self.history:
            role = msg["role"].upper()
            content = msg["content"]
            lines.append(f"{role}: {content}")
        return "\n\n".join(lines)

    def get_user_messages(self) -> list[str]:
        """Get all user messages in the history."""
        messages = [f"USER: {msg['content']}" for msg in self.history if msg["role"] == "user"]
        return "\n\n".join(messages)