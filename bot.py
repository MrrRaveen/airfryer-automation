import datetime
import json
import os
import random
import re
import textwrap
import time
import urllib.parse
import feedparser
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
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

SITE_DOMAIN = "airfryerhaven.blogspot.com"
GITHUB_REPO = os.environ.get("GITHUB_REPOSITORY")
BLOG_ID = os.environ["BLOG_ID"].strip()

# Primary model first, followed by fallback models if the primary stays overloaded
GEMINI_MODELS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip(),
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


class RecipePost(BaseModel):
    title: str = Field(description="Catchy, SEO-optimized Air Fryer recipe title")
    slug: str = Field(description="URL-friendly lowercase hyphenated slug")
    label: str = Field(description=f"Must be EXACTLY ONE from: {', '.join(ALLOWED_LABELS)}")
    image_prompt: str = Field(description="Detailed food photography prompt for the finished dish, 4k, natural lighting, appetizing, no text")
    meta_description: str = Field(description="150-character SEO meta description")
    pin1_headline: str = Field(description="Pin 1 bold uppercase headline, 2 to 4 short words, e.g. CRISPY AIR FRYER")
    pin1_subtitle: str = Field(description="Pin 1 short subtitle, 3 to 6 words, e.g. Chicken Drumsticks in 30 Mins")
    pin2_headline: str = Field(description="Pin 2 bold uppercase curiosity/benefit headline, 2 to 4 short words, e.g. EASY AIR FRYER")
    pin2_subtitle: str = Field(description="Pin 2 short benefit subtitle, 3 to 6 words, e.g. Quick Dinner & Crispy Snack")
    pinterest_description: str = Field(description="SEO-rich Pinterest pin description with 4-5 relevant hashtags")
    html_content: str = Field(description="Full, rich, structured HTML article (without the top hero image)")


def get_blogger_service():
    creds = Credentials(
        token=None,
        refresh_token=os.environ["BLOGGER_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["BLOGGER_CLIENT_ID"].strip(),
        client_secret=os.environ["BLOGGER_CLIENT_SECRET"].strip(),
        scopes=["https://www.googleapis.com/auth/blogger"],
    )
    return build("blogger", "v3", credentials=creds)


def get_existing_posts(service):
    """Fetches recent posts to prevent duplicates and provide internal backlinks."""
    try:
        res = service.posts().list(blogId=BLOG_ID, maxResults=30, fetchBodies=False).execute()
        items = res.get("items", [])
        return [{"title": p["title"], "url": p["url"]} for p in items if "url" in p]
    except Exception as e:
        print(f"Warning fetching existing posts: {e}", flush=True)
        return []


def get_google_trends_context():
    """Fetches live daily trends from Google Trends RSS to inspire timely recipe angles."""
    trends = []
    for geo in ["US", "GB"]:
        try:
            feed = feedparser.parse(f"https://trends.google.com/trending/rss?geo={geo}")
            for entry in feed.entries[:15]:
                trends.append(entry.title)
        except Exception as e:
            print(f"Warning fetching Google Trends ({geo}): {e}", flush=True)
    return list(dict.fromkeys(trends))[:20]


def generate_recipe_data(existing_posts, trends):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())

    existing_titles = [p["title"] for p in existing_posts] if existing_posts else ["None yet"]
    internal_links_list = (
        "\n".join([f"- {p['title']}: {p['url']}" for p in existing_posts[:15]])
        if existing_posts
        else "No existing posts yet."
    )
    current_month = datetime.datetime.now(datetime.timezone.utc).strftime("%B %Y")

    prompt = f"""
    You are an expert food blogger, Pinterest marketer, and SEO specialist running an Air Fryer recipe website ({SITE_DOMAIN}).
    Current Date: {current_month}
    Current Google Trends Topics: {', '.join(trends)}

    Task:
    1. Pick a high-search-demand, popular Air Fryer recipe idea right now.
    2. DO NOT duplicate any of these already-published recipes: {', '.join(existing_titles)}.
    3. Choose ONLY ONE category label from this exact list: {ALLOWED_LABELS}. Make sure the recipe genuinely fits that category.
    4. Also generate punchy, short text overlays for 2 Pinterest pins (`pin1_headline`, `pin1_subtitle`, `pin2_headline`, `pin2_subtitle`) and an SEO `pinterest_description`.
    5. Write a comprehensive, easy-to-understand, SEO-optimized HTML blog post (`html_content`).
       - Use clean semantic HTML (`<p>`, `<h2>`, `<h3>`, `<ul>`, `<ol>`, `<table>`, `<strong>`). Do NOT include `<html>`, `<head>`, `<body>`, or `<h1>` tags.
       - Include:
         * Engaging introduction explaining why this air fryer recipe is trending and delicious.
         * Quick Recipe Overview table (Prep Time, Cook Time, Total Time, Servings, Temperature, Calories).
         * Ingredients list with exact measurements.
         * Step-by-step instructions.
         * Pro Tips for maximum crispiness & common mistakes to avoid.
         * Storage & Reheating instructions.
         * 3 Frequently Asked Questions (FAQ).
         * Valid `<script type="application/ld+json">` Recipe Schema at the bottom.
       - Internal Backlinks: Naturally embed 2 to 3 `<a href="...">` links to relevant existing posts from:
         {internal_links_list}
       - External Backlinks: Naturally embed 1 to 2 `<a href="..." target="_blank" rel="noopener noreferrer">` links to authoritative sources (such as `https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/safe-temperature-charts` or `https://fdc.nal.usda.gov/`).
    """

    models_to_try = list(dict.fromkeys(GEMINI_MODELS))
    last_error = None

    for model_name in models_to_try:
        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            try:
                print(f"Calling {model_name} (attempt {attempt}/{max_attempts})...", flush=True)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RecipePost,
                        temperature=0.7,
                    ),
                )
                return json.loads(response.text)
            except Exception as e:
                last_error = e
                err_str = str(e)
                is_transient = (
                    "503" in err_str
                    or "UNAVAILABLE" in err_str
                    or "429" in err_str
                    or "RESOURCE_EXHAUSTED" in err_str
                )
                if is_transient and attempt < max_attempts:
                    wait_seconds = (6 * (2 ** (attempt - 1))) + random.uniform(0.5, 3.0)
                    print(
                        f"{model_name} overloaded ({err_str[:80]}). Waiting {wait_seconds:.1f}s before retry...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                else:
                    print(f"Moving past {model_name} due to error: {err_str[:120]}", flush=True)
                    break

    raise RuntimeError(f"All Gemini models failed after retries. Last error: {last_error}")


def generate_and_save_image(image_prompt, slug):
    """Generates a food image and saves it locally in the repo for jsDelivr CDN hosting."""
    os.makedirs("images", exist_ok=True)
    timestamp = int(time.time())
    filename = f"{slug[:40]}-{timestamp}.jpg"
    filepath = os.path.join("images", filename)

    encoded_prompt = urllib.parse.quote(
        f"{image_prompt}, vertical food photography, dish centered in lower two thirds, clean dark moody space at top, editorial lighting, appetizing"
    )
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1000&height=1250&nologo=true&seed={timestamp}"

    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=45)
            if resp.status_code == 200 and len(resp.content) > 10000:
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                cdn_url = f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@main/images/{filename}"
                return cdn_url, filepath
        except Exception as e:
            print(f"Image attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(3)

    raise RuntimeError("Failed to generate recipe image after 3 attempts.")


def load_font(size, bold=True):
    candidates = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_pinterest_pin(bg_path, output_path, headline, subtitle, variant=1):
    """Creates a 1000x1500 Pinterest Pin with top gradient, bold headline, peach subtitle, and domain footer."""
    W, H = 1000, 1500
    base = Image.open(bg_path).convert("RGB")

    if variant == 1:
        pin = ImageOps.fit(base, (W, H), method=Image.Resampling.LANCZOS, centering=(0.5, 0.55))
    else:
        w_orig, h_orig = base.size
        cropped = base.crop((int(w_orig * 0.05), int(h_orig * 0.04), int(w_orig * 0.95), int(h_orig * 0.96)))
        pin = ImageOps.fit(cropped, (W, H), method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))
        pin = ImageEnhance.Contrast(pin).enhance(1.06)
        pin = ImageEnhance.Color(pin).enhance(1.08)

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top dark gradient vignette
    gradient_height = 680
    for y in range(gradient_height):
        alpha = int(215 * ((1 - (y / gradient_height)) ** 1.45))
        draw.line([(0, y), (W, y)], fill=(15, 12, 10, alpha))

    # Bottom dark footer bar + orange accent line
    footer_top = 1365
    draw.rectangle([(0, footer_top), (W, H)], fill=(26, 24, 23, 248))
    draw.line([(70, footer_top + 18), (W - 70, footer_top + 18)], fill=(230, 126, 34, 255), width=4)

    pin = Image.alpha_composite(pin.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(pin)

    # Bold White Uppercase Headline
    title_font = load_font(96, bold=True)
    wrapped_lines = textwrap.wrap(headline.upper(), width=14)[:3]
    current_y = 95
    for line in wrapped_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (W - text_w) // 2
        draw.text((x + 3, current_y + 4), line, font=title_font, fill=(0, 0, 0, 150))
        draw.text((x, current_y), line, font=title_font, fill=(255, 255, 255, 255))
        current_y += text_h + 22

    # Warm Peach/Cream Subtitle right below headline
    sub_font = load_font(42, bold=False)
    sub_lines = textwrap.wrap(subtitle, width=32)[:2]
    current_y += 12
    for line in sub_lines:
        bbox = draw.textbbox((0, 0), line, font=sub_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (W - text_w) // 2
        draw.text((x + 2, current_y + 2), line, font=sub_font, fill=(0, 0, 0, 180))
        draw.text((x, current_y), line, font=sub_font, fill=(247, 206, 168, 255))
        current_y += text_h + 12

    # Website domain in bottom footer
    domain_font = load_font(34, bold=False)
    d_bbox = draw.textbbox((0, 0), SITE_DOMAIN, font=domain_font)
    d_w = d_bbox[2] - d_bbox[0]
    draw.text(((W - d_w) // 2, footer_top + 48), SITE_DOMAIN, font=domain_font, fill=(245, 245, 245, 255))

    pin.convert("RGB").save(output_path, "JPEG", quality=92)


def send_pins_to_telegram(pin1_path, pin2_path, post_url, recipe):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

    if not token or not chat_id:
        print(
            f"Telegram credentials missing (token_set={bool(token)}, chat_id_set={bool(chat_id)}). Skipping delivery.",
            flush=True,
        )
        return

    for path in (pin1_path, pin2_path):
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            print(f"Telegram error: Pin file missing or empty at {path}", flush=True)
            return

    caption = (
        f"New Air Fryer Post Published!\n\n"
        f"Link: {post_url}\n\n"
        f"Pin 1 Title: {recipe['pin1_headline']} - {recipe['pin1_subtitle']}\n"
        f"Pin 2 Title: {recipe['pin2_headline']} - {recipe['pin2_subtitle']}\n\n"
        f"Pinterest Description:\n{recipe['pinterest_description']}"
    )[:1024]

    api_url = f"https://api.telegram.org/bot{token}/sendMediaGroup"
    media = [
        {"type": "photo", "media": "attach://pin1", "caption": caption},
        {"type": "photo", "media": "attach://pin2"},
    ]

    try:
        print(
            f"Sending 2 pins to Telegram chat_id='{chat_id}' "
            f"(sizes: {os.path.getsize(pin1_path)}B, {os.path.getsize(pin2_path)}B)...",
            flush=True,
        )
        with open(pin1_path, "rb") as f1, open(pin2_path, "rb") as f2:
            resp = requests.post(
                api_url,
                data={"chat_id": chat_id, "media": json.dumps(media)},
                files={
                    "pin1": ("pin1.jpg", f1, "image/jpeg"),
                    "pin2": ("pin2.jpg", f2, "image/jpeg"),
                },
                timeout=30,
            )

        print(f"Telegram delivery status: {resp.status_code}", flush=True)
        if resp.status_code != 200:
            print(f"Telegram API error response: {resp.text}", flush=True)
        else:
            print("Telegram delivery succeeded: both pins sent!", flush=True)
    except requests.RequestException as e:
        print(f"Telegram network/request exception: {e}", flush=True)


def main():
    print("Fetching Blogger posts and Google Trends...", flush=True)
    service = get_blogger_service()
    existing_posts = get_existing_posts(service)
    trends = get_google_trends_context()

    print("Generating SEO recipe content & Pin copy...", flush=True)
    recipe = generate_recipe_data(existing_posts, trends)

    chosen_label = recipe["label"].strip().capitalize()
    if chosen_label not in ALLOWED_LABELS:
        chosen_label = "Appetizer"

    clean_slug = re.sub(r"[^a-z0-9-]", "", recipe["slug"].lower()) or "air-fryer-recipe"
    print(f"Generating recipe image for: {recipe['title']} [{chosen_label}]", flush=True)
    image_url, local_image_path = generate_and_save_image(recipe["image_prompt"], clean_slug)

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
        "labels": [chosen_label],
    }

    published = service.posts().insert(blogId=BLOG_ID, body=post_body, isDraft=False).execute()
    post_url = published.get("url")
    print(f"Published to Blogger: {post_url}", flush=True)

    os.makedirs("pins", exist_ok=True)
    pin1_path = os.path.join("pins", f"{clean_slug}-pin1.jpg")
    pin2_path = os.path.join("pins", f"{clean_slug}-pin2.jpg")

    render_pinterest_pin(local_image_path, pin1_path, recipe["pin1_headline"], recipe["pin1_subtitle"], variant=1)
    render_pinterest_pin(local_image_path, pin2_path, recipe["pin2_headline"], recipe["pin2_subtitle"], variant=2)
    print("Generated 2 Pinterest pins.", flush=True)

    send_pins_to_telegram(pin1_path, pin2_path, post_url, recipe)


if __name__ == "__main__":
    main()
