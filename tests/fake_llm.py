from types import SimpleNamespace


class FakeLLM:
    """Returns the scripted replies in order and records the prompts."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.replies.pop(0))