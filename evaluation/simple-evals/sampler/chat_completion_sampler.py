import base64
import time
from typing import Any

import httpx
import openai
from openai import OpenAI

from ..types import MessageList, SamplerBase

OPENAI_SYSTEM_MESSAGE_API = "You are a helpful assistant."
OPENAI_SYSTEM_MESSAGE_CHATGPT = (
    "You are ChatGPT, a large language model trained by OpenAI, based on the GPT-4 architecture."
    + "\nKnowledge cutoff: 2023-12\nCurrent date: 2024-04-01"
)


class ChatCompletionSampler(SamplerBase):
    """
    Sample from OpenAI's chat completion API
    """

    def __init__(
        self,
        model: str = "gpt-5.4-mini",
        system_message: str | None = None,
        max_tokens: int = 1024,
    ):
        self.api_key_name = "OPENAI_API_KEY"
        self.client = OpenAI(
            timeout=60.0,
            http_client=httpx.Client(trust_env=True),
        )
        # using api_key=os.environ.get("OPENAI_API_KEY")  # please set your API_KEY
        self.model = model
        self.system_message = system_message
        self.max_tokens = max_tokens
        self.image_format = "url"

    def _handle_image(
        self, image: str, encoding: str = "base64", format: str = "png", fovea: int = 768
    ):
        new_image = {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/{format};{encoding},{image}",
            },
        }
        return new_image

    def _handle_text(self, text: str):
        return {"type": "text", "text": text}

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def __call__(self, message_list: MessageList) -> str:
        if self.system_message:
            message_list = [self._pack_message("system", self.system_message)] + message_list
        trial = 0
        while True:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=message_list,
                    max_completion_tokens=self.max_tokens,
                )
                return response.choices[0].message.content
            # NOTE: BadRequestError is triggered once for MMMU, please uncomment if you are reruning MMMU
            except openai.BadRequestError as e:
                print("Bad Request Error", e)
                return ""
            except openai.APIStatusError as e:
                body = (getattr(e, "body", None) or str(e))[:500]
                if e.status_code in (401, 403):
                    raise RuntimeError(
                        f"OpenAI API HTTP {e.status_code} (non-retryable). "
                        f"On compute nodes use --checker local. Response: {body}"
                    ) from e
                if e.status_code == 429 and trial < 6:
                    exception_backoff = 2**trial
                    print(
                        f"Rate limit, retry {trial} after {exception_backoff}s",
                        e,
                    )
                    time.sleep(exception_backoff)
                    trial += 1
                    continue
                raise
            except Exception as e:
                err = str(e)
                if "403 Forbidden" in err or "don't have permission to access this resource" in err:
                    raise RuntimeError(
                        "The HTTP proxy returned 403 for the OpenAI request. "
                        "Use --checker local or reduce SIMPLE_EVAL_NUM_THREADS to 1."
                    ) from e
                raise RuntimeError(f"OpenAI request failed: {e}") from e
