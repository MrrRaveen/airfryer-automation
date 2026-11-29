import datetime
import json
import os
import re
import time
import urllib.parse
import feedparser
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from pydantic import BaseModel, Field

# Strictly matched to your website categories (Title Case)
ALLOWED_LABELS = [
    "Appetizer",
    "Beverages",
    "Bread",
    "Pasta",
    "Salad",
    "Soup",
    "Sweet",
    "Vegan",
]

GITHUB_REPO = os.environ.get(
    "GITHUB_REPOSITORY"
)  # Auto-provided by GitHub Actions (user/repo)
BLOG_ID = os.environ["BLOG_ID"]


class RecipePost(BaseModel):
    title: str = Field(
        description="Catchy, SEO-optimized Air Fryer recipe title"
    )
    slug: str = Field(description="URL-friendly lowercase hyphenated slug")
    label: str = Field(
        description=f"Must be EXACTLY ONE from: {', '.join(ALLOWED_LABELS)}"
    )
    image_prompt: str = Field(
        description="Detailed food photography prompt for the finished dish, 4k, natural lighting, appetizing, no text"
    )
    meta_description: str = Field(
        description="150-character SEO meta description"
    )
    html_content: str = Field(
        description="Full, rich, structured HTML article (without the top hero image, which is added automatically)"
    )


def get_blogger_service():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["BLOGGER_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["BLOGGER_CLIENT_ID"],
        client_secret=os.environ["BLOGGER_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/blogger"],
    )
    return build("blogger", "v3", credentials=creds)


def get_existing_posts(service):
    """Fetches recent posts to prevent duplicates and provide internal backlinks."""
    try:
        res = (
            service.posts()
            .list(blogId=BLOG_ID, maxResults=30, fetchBodies=False)
            .execute()
        )
        items = res.get("items", [])
        return [
            {"title": p["title"], "url": p["url"]}
            for p in items
            if "url" in p
        ]
    except Exception as e:
        print(f"Warning fetching existing posts: {e}")
        return []


def get_google_trends_context():
    """Fetches live daily trends from Google Trends RSS to inspire timely recipe angles."""
    trends = []
    for geo in ["US", "GB"]:
        feed = feedparser.parse(f"https://trends.google.com/trending/rss?geo={geo}")
        for entry in feed.entries[:15]:
            trends.append(entry.title)
    return list(dict.fromkeys(trends))[:20]


def generate_recipe_data(existing_posts, trends):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    existing_titles = (
        [p["title"] for p in existing_posts] if existing_posts else ["None yet"]
    )
    internal_links_list = (
        "\n".join([f"- {p['title']}: {p['url']}" for p in existing_posts[:15]])
        if existing_posts
        else "No existing posts yet."
    )
    current_month = datetime.datetime.utcnow().strftime("%B %Y")

    prompt = f"""
    You are an expert food blogger and SEO specialist running an Air Fryer recipe website.
    Current Date: {current_month}
    Current Google Trends Topics: {', '.join(trends)}

    Task:
    1. Pick a high-search-demand, popular Air Fryer recipe idea right now (inspired by current seasonal food trends, viral air fryer dishes, or relevant food angles from the trends above).
    2. DO NOT duplicate any of these already-published recipes: {', '.join(existing_titles)}.
    3. Choose ONLY ONE category label from this exact list: {ALLOWED_LABELS}. Make sure the recipe genuinely fits that category!
    4. Write a comprehensive, easy-to-understand, SEO-optimized HTML blog post (`html_content`).
       - Use clean semantic HTML (`<p>`, `<h2>`, `<h3>`, `<ul>`, `<ol>`, `<table>`, `<strong>`). Do NOT include `<html>`, `<head>`, `<body>`, or `<h1>` tags.
       - Include:
         * An engaging introduction explaining why this air fryer recipe is trending and delicious.
         * Quick Recipe Overview box/table (Prep Time, Cook Time, Total Time, Servings, Temperature, Calories).
         * Ingredients list with exact measurements.
         * Step-by-step instructions (easy for beginners).
         * Pro Tips for maximum crispiness & common mistakes to avoid.
         * Storage & Reheating instructions.
         * 3 Frequently Asked Questions (FAQ).
         * Valid `<script type="application/ld+json">` Recipe Schema at the bottom for Google Rich Snippets.
       - **Internal Backlinks:** Naturally embed 2 to 3 `<a href="...">` links to relevant existing posts from this list (if available):
         {internal_links_list}
       - **External Backlinks:** Naturally embed 1 to 2 `<a href="..." target="_blank" rel="noopener noreferrer">` links to authoritative sources (such as `https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/safe-temperature-charts` for safe internal cooking temperatures or `https://fdc.nal.usda.gov/` for ingredient nutrition).
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RecipePost,
            temperature=0.7,
        ),
    )
    return json.loads(response.text)


def generate_and_save_image(image_prompt, slug):
    """Generates a free AI food image and saves it locally in the repo for jsDelivr CDN hosting."""
    os.makedirs("images", exist_ok=True)
    timestamp = int(time.time())
    filename = f"{slug[:40]}-{timestamp}.jpg"
    filepath = os.path.join("images", filename)

    encoded_prompt = urllib.parse.quote(
        f"{image_prompt}, professional food photography, editorial lighting, shallow depth of field, appetizing"
    )
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1200&height=675&nologo=true&seed={timestamp}"

    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200 and len(resp.content) > 10000:
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                # jsDelivr serves GitHub repo files fast & reliably as permanent image URLs
                cdn_url = f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@main/images/{filename}"
                return cdn_url
        except Exception as e:
            print(f"Image attempt {attempt + 1} failed: {e}")
            time.sleep(5)

    raise RuntimeError("Failed to generate recipe image after 3 attempts.")


def main():
    service = get_blogger_service()
    existing_posts = get_existing_posts(service)
    trends = get_google_trends_context()

    print("Generating SEO recipe content...")
    recipe = generate_recipe_data(existing_posts, trends)

    # Enforce exact label match with Capital first letter
    chosen_label = recipe["label"].strip().capitalize()
    if chosen_label not in ALLOWED_LABELS:
        chosen_label = "Appetizer"

    clean_slug = re.sub(r"[^a-z0-9-]", "", recipe["slug"].lower()) or "air-fryer-recipe"
    print(f"Generating image for: {recipe['title']} [{chosen_label}]")
    image_url = generate_and_save_image(recipe["image_prompt"], clean_slug)

    # Place main image at the very start of the article so Blogger uses it as the post thumbnail
    hero_image_html = f"""
    <div class="separator" style="clear: both; text-align: center; margin-bottom: 20px;">
        <img src="{image_url}" alt="{recipe['title']}" title="{recipe['title']}" style="max-width: 100%; height: auto; border-radius: 12px;" />
    </div>
    """

    full_html = hero_image_html + "\n" + recipe["html_content"]

    post_body = {
        "kind": "blogger#post",
        "blog": {"id": BLOG_ID},
        "title": recipe["title"],
        "content": full_html,
        "labels": [chosen_label],  # Strictly 1 matching label
    }

    published = service.posts().insert(blogId=BLOG_ID, body=post_body, isDraft=False).execute()
    print(f"Successfully published: {published.get('url')} with label: {chosen_label}")


if __name__ == "__main__":
    main()
