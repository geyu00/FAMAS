from __future__ import annotations

import os

import requests


class LLMChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        provider: str = "openai",
        timeout: int = 300,
    ) -> None:
        self.model = model
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.provider = provider.lower()
        self.timeout = timeout
        resolved_api_key = api_key or self._load_api_key_from_env(self.provider)

        if self.provider in {"openai", "deepseek"}:
            if not resolved_api_key:
                raise ValueError(
                    f"{self.provider} models require an api_key. "
                    f"Pass --api-key or set {self.provider.upper()}_API_KEY."
                )
            self.headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {resolved_api_key}",
            }
        else:
            raise ValueError(f"Unsupported provider: {provider}. Only 'openai' and 'deepseek' are supported.")

    @staticmethod
    def _load_api_key_from_env(provider: str) -> str | None:
        env_key_map = {
            "openai": "OPENAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
        }
        env_name = env_key_map.get(provider)
        if env_name is None:
            return None
        return os.getenv(env_name)

    def ask(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        response = requests.post(
            self.url,
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        if not response.ok:
            raise RuntimeError(f"API request failed: {response.status_code} - {response.text}")

        response_json = response.json()
        content = response_json["choices"][0]["message"]["content"].strip()
        if response_json["choices"][0].get("finish_reason") == "length":
            print("Warning: LLM output was truncated.")
        return content
