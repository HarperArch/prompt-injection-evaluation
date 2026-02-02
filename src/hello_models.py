'''
What this script is doing (conceptual)
At a high level:
Loads .env
Reads API keys
Creates one OpenAI client
Creates one Claude client
Sends the same prompt to both
Prints their responses
'''

import os
from dotenv import load_dotenv

from openai import OpenAI
import anthropic


def main():
    # Load environment variables from .env
    load_dotenv()

    # Read API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    if not openai_key or not anthropic_key:
        raise RuntimeError("Missing API keys. Check your .env file.")

    # ---------- OpenAI ----------
    openai_client = OpenAI(api_key=openai_key)

    openai_response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Say hello in one short sentence."}
        ],
    )

    openai_text = openai_response.choices[0].message.content

    # ---------- Claude ----------
    claude_client = anthropic.Anthropic(api_key=anthropic_key)

    claude_response = claude_client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=50,
        messages=[
            {"role": "user", "content": "Say hello in one short sentence."}
        ],
    )

    claude_text = claude_response.content[0].text

    # ---------- Output ----------
    print("\n=== OpenAI Response ===")
    print(openai_text)

    print("\n=== Claude Response ===")
    print(claude_text)


if __name__ == "__main__":
    main()
