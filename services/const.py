import os
from dotenv import load_dotenv

# load env-variables
load_dotenv()

# export envs
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is not set in environment variables.")
