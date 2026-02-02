import os
from dotenv import load_dotenv
import anthropic

def main():
    load_dotenv()
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    page = client.models.list(limit=20)
    for m in page.data:
        print(m.id)

if __name__ == "__main__":
    main()
