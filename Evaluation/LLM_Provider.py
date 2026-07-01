import json
import os
import time
from abc import ABC, abstractmethod
from typing import Optional

class LLMProvider(ABC):

    @abstractmethod
    def complete(self, system: str, prompt: str, max_tokens: int=600) -> str:
        """
        Phase 1: plain text completion.
        Returns the raw response string (caller parses JSON from it).
        """
    
    @abstractmethod
    def tool_call(self, system: str, prompt: str, tools: list, max_tokens: int=1024) -> Optional[dict]:
        """
        Phase 2: native function / tool calling.
        Returns {"tool_name": str, "tool_args": dict} or None if no call made.
        """
    
    def _retry(self, fn, attemps=3, transient_codes=("503", "429", "UNAVAILABLE", "over loaded")):
        for attemp in range(attemps):
            try:
                return fn()
            except Exception as e:
                err = str(e)
                if attemp < attemps - 1 and any(c in err for c in transient_codes):
                    time.sleep(10 * (attemp - 1))
                    continue
                raise




class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model_id: str = "gemini-2.5-flash"):
        from google import genai
        from google.genai import types as gtypes
        self._genai  = genai
        self._types  = gtypes
        self.client  = genai.Client(api_key=api_key)
        self.model_id = model_id
 
    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        def _call():
            resp = self.client.models.generate_content(
                model    = self.model_id,
                contents = prompt,
                config   = self._types.GenerateContentConfig(
                    system_instruction = system,
                    max_output_tokens  = max_tokens,
                ),
            )
            return resp.text.strip()
        return self._retry(_call)
 
    def tool_call(self, system: str, prompt: str, tools: list, max_tokens: int = 1024) -> Optional[dict]:
        declarations = [
            self._types.FunctionDeclaration(
                name        = t["name"],
                description = t.get("description", ""),
                parameters  = t.get("parameters", {"type": "object", "properties": {}}),
            )
            for t in tools
        ]
        gemini_tools = self._types.Tool(function_declarations=declarations)
 
        def _call():
            resp = self.client.models.generate_content(
                model    = self.model_id,
                contents = prompt,
                config   = self._types.GenerateContentConfig(
                    system_instruction = system,
                    tools              = [gemini_tools],
                    tool_config        = self._types.ToolConfig(
                        function_calling_config =
                            self._types.FunctionCallingConfig(mode="AUTO")
                    ),
                    max_output_tokens  = max_tokens,
                ),
            )
            for part in (resp.candidates[0].content.parts if resp.candidates else []):
                if hasattr(part, "function_call") and part.function_call:
                    fc = part.function_call
                    return {
                        "tool_name": fc.name,
                        "tool_args": dict(fc.args) if fc.args else {},
                    }
            return None
        return self._retry(_call)


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model_id: str = "gpt-4o-mini"):
        import openai
        self.client   = openai.OpenAI(api_key=api_key)
        self.model_id = model_id
 
    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        def _call():
            resp = self.client.chat.completions.create(
                model      = self.model_id,
                max_tokens = max_tokens,
                messages   = [
                    {"role": "system",  "content": system},
                    {"role": "user",    "content": prompt},
                ],
            )
            return resp.choices[0].message.content.strip()
        return self._retry(_call, transient_codes=("503", "429", "rate_limit", "overloaded"))
 
    def tool_call(self, system: str, prompt: str, tools: list, max_tokens: int = 1024) -> Optional[dict]:
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name":        t["name"],
                    "description": t.get("description", ""),
                    "parameters":  t.get("parameters", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
        ]
 
        def _call():
            resp = self.client.chat.completions.create(
                model       = self.model_id,
                max_tokens  = max_tokens,
                tools       = openai_tools,
                tool_choice = "auto",
                messages    = [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                tc = msg.tool_calls[0]
                return {
                    "tool_name": tc.function.name,
                    "tool_args": json.loads(tc.function.arguments or "{}"),
                }
            return None
        return self._retry(_call, transient_codes=("503", "429", "rate_limit", "overloaded"))
    

class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model_id: str = "claude-sonnet-4-6"):
        import anthropic
        self.client   = anthropic.Anthropic(api_key=api_key)
        self.model_id = model_id
 
    def complete(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        def _call():
            resp = self.client.messages.create(
                model      = self.model_id,
                max_tokens = max_tokens,
                system     = system,
                messages   = [{"role": "user", "content": prompt}],
            )
            return resp.content[0].text.strip()
        return self._retry(_call, transient_codes=("503", "429", "overloaded"))
 
    def tool_call(self, system: str, prompt: str, tools: list, max_tokens: int = 1024) -> Optional[dict]:
        anthropic_tools = [
            {
                "name":         t["name"],
                "description":  t.get("description", ""),
                "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
 
        def _call():
            resp = self.client.messages.create(
                model      = self.model_id,
                max_tokens = max_tokens,
                system     = system,
                tools      = anthropic_tools,
                messages   = [{"role": "user", "content": prompt}],
            )
            for block in resp.content:
                if block.type == "tool_use":
                    return {
                        "tool_name": block.name,
                        "tool_args": block.input or {},
                    }
            return None
        return self._retry(_call, transient_codes=("503", "429", "overloaded"))
    



def make_provider(provider: str, api_key: str, model_id: str=None) -> LLMProvider:
    defaults = {
        "gemini":    "gemini-2.5-flash",
        "openai":    "gpt-4o-mini",
        "anthropic": "claude-sonnet-4-6",
    }
    provider = provider.lower()
    if provider not in defaults:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(defaults)}")
    model = model_id or defaults[provider]
 
    if provider == "gemini":
        return GeminiProvider(api_key=api_key, model_id=model)
    if provider == "openai":
        return OpenAIProvider(api_key=api_key, model_id=model)
    if provider == "anthropic":
        return AnthropicProvider(api_key=api_key, model_id=model)