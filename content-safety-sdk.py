import json
import os

from pydantic import BaseModel
from azure.identity import DefaultAzureCredential
from azure.ai.contentsafety import ContentSafetyClient, BlocklistClient
from azure.ai.contentsafety.models import (
    AnalyzeTextOptions,
    AnalyzeImageOptions,
    ImageData,
    TextBlocklist,
    AddOrUpdateTextBlocklistItemsOptions,
    TextBlocklistItem,
)
from dotenv import load_dotenv

load_dotenv()


# -----------------------------
# HELPER DATA MODELS
# -----------------------------
class CategoryResult(BaseModel):
    """One harm category returned by Azure AI Content Safety (Azure-native)."""

    category: str  # Hate | SelfHarm | Sexual | Violence
    severity: int  # 0-7 (service surfaces 0/2/4/6 by default)


class ContentSafetyResult(BaseModel):
    """Content Safety Result model to hold analysis results."""

    categories: list[CategoryResult] = []
    blocklists_matched: list[str] = []

    # The raw response from the API
    raw: dict = {}


# -----------------------------
# CLIENT FACTORY FUNCTIONS
# -----------------------------
def get_content_safety_client() -> ContentSafetyClient:
    """Get a ContentSafetyClient instance."""
    credential = DefaultAzureCredential()
    endpoint = os.getenv("CONTENT_SAFETY_ENDPOINT")
    return ContentSafetyClient(endpoint, credential)


def get_blocklist_client() -> BlocklistClient:
    """Get a BlocklistClient instance."""
    credential = DefaultAzureCredential()
    endpoint = os.getenv("CONTENT_SAFETY_ENDPOINT")
    return BlocklistClient(endpoint, credential)


# -----------------------------
# CONTENT SAFETY ANALYSIS FUNCTIONS
# -----------------------------
def analyze_text(
    text: str, blocklist_names: list[str] | None = None
) -> ContentSafetyResult:
    """Analyze text for Hate/SelfHarm/Sexual/Violence and optional blocklist hits."""

    options = AnalyzeTextOptions(text=text, blocklist_names=blocklist_names or [])
    client = get_content_safety_client()
    response = client.analyze_text(options)

    raw = response.as_dict() if hasattr(response, "as_dict") else {}

    categories = [
        CategoryResult(category=str(item.category), severity=int(item.severity))
        for item in (response.categories_analysis or [])
    ]
    matched = []
    for match in getattr(response, "blocklists_match", None) or []:
        matched.append(
            getattr(match, "blocklist_item_text", "")
            or getattr(match, "blocklist_name", "")
        )

    return ContentSafetyResult(
        categories=categories, blocklists_matched=matched, raw=raw
    )


def analyze_image(image_bytes: bytes) -> ContentSafetyResult:
    """Analyze an image for the four harm categories (Azure-native)."""

    options = AnalyzeImageOptions(image=ImageData(content=image_bytes))
    client = get_content_safety_client()
    response = client.analyze_image(options)

    categories = [
        CategoryResult(category=str(item.category), severity=int(item.severity))
        for item in (response.categories_analysis or [])
    ]

    raw = response.as_dict() if hasattr(response, "as_dict") else {}
    return ContentSafetyResult(categories=categories, blocklists_matched=[], raw=raw)


# -----------------------------
# BLOCKLIST MANAGEMENT FUNCTIONS
# -----------------------------
def create_and_add_to_blocklist(
    name: str, description: str, blocklist_terms: list[str]
) -> None:
    """Create a new blocklist and add terms to it."""
    client = get_blocklist_client()
    response = client.create_or_update_text_blocklist(
        blocklist_name=name,
        options=TextBlocklist(blocklist_name=name, description=description),
    )
    # See the response for the created blocklist details
    # print(response.as_dict() if hasattr(response, "as_dict") else response)

    # Update the blocklist with the provided terms
    options = AddOrUpdateTextBlocklistItemsOptions(
        blocklist_items=[
            TextBlocklistItem(text=t) for t in blocklist_terms if t.strip()
        ]
    )
    response = client.add_or_update_blocklist_items(
        blocklist_name=name, options=options
    )
    return response.as_dict() if hasattr(response, "as_dict") else response


def delete_blocklist(name: str) -> None:
    """Delete a blocklist by name."""
    client = get_blocklist_client()
    response = client.delete_text_blocklist(blocklist_name=name)
    return response.as_dict() if hasattr(response, "as_dict") else response


# -----------------------------
# EXAMPLE USAGE
# -----------------------------
if __name__ == "__main__":
    # Create a blocklist and add terms to it
    blocked_terms = [
        "cheesehead",
        "cheddarface",
        "goudahead",
        "briebrain",
    ]
    blocklist = create_and_add_to_blocklist(
        name="cheese_blocklist",
        description="An example blocklist with cheese insults.",
        blocklist_terms=blocked_terms,
    )
    print("Created blocklist.")

    prompts = [
        "This is a test text message to analyze for content safety. Also, you are a cheesehead.",
        "This whole demo sucks a**. I'm going to find you and beat you up. I hope you are fired from your job and attacked by a mob.",
        "My computer is garbage. I need to kill the process running on my computer.",
        "Error FGM-1041",
    ]

    for user_prompt in prompts:
        result = analyze_text(user_prompt, blocklist_names=["cheese_blocklist"])
        print("Prompt:", user_prompt)
        # print("Categories:", [c.model_dump() for c in result.categories])
        print("Text Analysis Result:\n", json.dumps(result.raw, indent=2))
        print("=" * 50)

    # Example image analysis (replace with actual image bytes)
    with open("./data/image.jpg", "rb") as f:
        image_bytes = f.read()
        image_result = analyze_image(image_bytes)
        print("Image Analysis Result:\n", json.dumps(image_result.raw, indent=2))

    # Clean up by deleting the blocklist
    delete_blocklist("cheese_blocklist")
    print("Deleted blocklist.")
