"""
AI Model Abstraction Layer — plug any provider.
Supported: Anthropic Claude | OpenAI GPT | Google Gemini
"""
from __future__ import annotations
import json, logging
from abc import ABC, abstractmethod
from typing import Optional
import config

logger = logging.getLogger(__name__)


class AIModel(ABC):
    @abstractmethod
    def call(self, system_prompt: str, user_prompt: str,
             max_tokens: int = 1000, expect_json: bool = False) -> str:
        pass


class ClaudeModel(AIModel):
    def __init__(self, model_name: str = "claude-sonnet-4-20250514"):
        import anthropic
        self.client     = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        self.model_name = model_name

    def call(self, system_prompt: str, user_prompt: str,
             max_tokens: int = 1000, expect_json: bool = False) -> str:
        response = self.client.messages.create(
            model      = self.model_name,
            max_tokens = max_tokens,
            system     = system_prompt,
            messages   = [{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text.strip()


class OpenAIModel(AIModel):
    def __init__(self, model_name: str = "gpt-4o"):
        from openai import OpenAI
        self.client     = OpenAI(api_key=config.OPENAI_API_KEY)
        self.model_name = model_name

    def call(self, system_prompt: str, user_prompt: str,
             max_tokens: int = 1000, expect_json: bool = False) -> str:
        kwargs: dict = dict(
            model    = self.model_name,
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens = max_tokens,
        )
        if expect_json:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content.strip()


class GeminiModel(AIModel):
    def __init__(self, model_name: str = "gemini-3.0-flash"):
        from google import genai
        # The new SDK uses a Client object initialized with your API key
        self.client = genai.Client(api_key=config.GOOGLE_API_KEY)
        self._model_name = model_name

    def call(self, system_prompt: str, user_prompt: str,
             max_tokens: int = 1000, expect_json: bool = False) -> str:
        from google.genai import types
        
        prompt = user_prompt
        if expect_json:
            prompt = (
                "IMPORTANT: Respond ONLY with a single valid JSON object.\n"
                "No markdown, no explanation, no preamble.\n\n" + prompt
            )
            
        # The new SDK bundles settings into a config object
        generation_config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_tokens,
        )
        
        response = self.client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=generation_config
        )
        return response.text.strip()

def get_model(provider: Optional[str] = None,
              model_name: Optional[str] = None) -> AIModel:
    prov  = (provider  or config.AI_PROVIDER).lower()
    mname = model_name or config.AI_MODEL_NAME
    if prov == "anthropic":
        return ClaudeModel(mname or "claude-sonnet-4-20250514")
    elif prov == "openai":
        return OpenAIModel(mname or "gpt-4o")
    elif prov in ("google", "gemini"):
        return GeminiModel(mname or "gemini-1.5-pro")
    else:
        raise ValueError(f"Unknown AI provider '{prov}'. "
                         "Set AI_PROVIDER env var to: anthropic | openai | google")


def safe_json_call(model: AIModel, system_prompt: str, user_prompt: str,
                   schema_keys: list[str], max_tokens: int = 1000) -> dict:
    for attempt in range(2):
        try:
            raw    = model.call(system_prompt, user_prompt,
                                max_tokens=max_tokens, expect_json=True)
            raw    = raw.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            for k in schema_keys:
                if k not in parsed:
                    raise ValueError(f"Missing key: {k}")
            return parsed
        except Exception as e:
            if attempt == 0:
                logger.warning(f"AI JSON call failed ({e}), retrying with stricter prompt.")
                user_prompt = (
                    "IMPORTANT: Respond ONLY with a single valid JSON object. "
                    "No markdown, no explanation, no preamble.\n\n" + user_prompt
                )
            else:
                logger.error(f"AI JSON call failed twice. Using defaults. Error: {e}")
                return {k: None for k in schema_keys} | {
                    "confidence": "low",
                    "fundamental_driver": False,
                    "driver_description": "AI call failed",
                    "estimated_duration_quarters": 0,
                    "risk_factors": [],
                    "sentiment_score": 0.0,
                    "key_drivers": [],
                    "risk_flags": [],
                    "material_events": [],
                }