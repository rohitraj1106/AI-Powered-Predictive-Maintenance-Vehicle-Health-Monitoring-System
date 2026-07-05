from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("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")
)