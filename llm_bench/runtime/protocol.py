"""Runtime protocol definition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..types import ChatMessage, GenerationParams, GenerationResult, ToolDefinition


@runtime_checkable
class Runtime(Protocol):
    """Protocol for model runtimes supporting chat completions with tools."""

    @property
    def name(self) -> str:
        """Runtime identifier (e.g., 'qwen-2.5-14b')."""
        ...

    @property
    def model_id(self) -> str:
        """Model identifier (e.g., 'Qwen/Qwen2.5-14B-Instruct')."""
        ...

    async def generate(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        tools: list[ToolDefinition] | None = None,
    ) -> GenerationResult:
        """Run chat completion and return result."""
        ...

    def is_available(self) -> bool:
        """Check if the runtime endpoint is reachable."""
        ...
