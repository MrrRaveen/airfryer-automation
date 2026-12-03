import base64
import datetime
import io
import json
import os
import random
import re
import textwrap
import time
import feedparser
import requests
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from pydantic import BaseModel, Field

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

GEMINI_TEXT_MODELS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip(),
    "gemini-3.5-flash-lite",
]

GROQ_TEXT_MODELS = [
    os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
    "openai/gpt-oss-20b",
]

GEMINI_IMAGE_MODELS = [
    "gemini-2.5-flash-image",
    "gemini-3.1-flash-image-preview",
]

CLOUDFLARE_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"


class RecipePost(BaseModel):
    title: str = Field(description="Catchy, SEO-optimized Air Fryer recipe title")
    slug: str = Field(description="URL-friendly lowercase hyphenated slug")
    label: str = Field(description=f"Must be EXACTLY ONE from: {', '.join(ALLOWED_LABELS)}")
    image_prompt: str = Field(description="Detailed food photography prompt for the finished dish, natural daylight, rustic wood table, plated with garnish/dip, no text, no watermark")
    meta_description: str = Field(description="150-character SEO meta description")
    pin1_headline: str = Field(description="Pin 1 bold uppercase headline, 2 to 4 short words, e.g. CRISPY AIR FRYER")
    pin1_subtitle: str = Field(description="Pin 1 short subtitle, 3 to 6 words, e.g. Chicken Drumsticks in 30 Mins")
    pin2_headline: str = Field(description="Pin 2 bold title, 2 to 4 words, e.g. Juicy & Crispy")
    pin2_subtitle: str = Field(description="Pin 2 short subtitle, 2 to 4 words, e.g. Air Fryer Recipe")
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
    try:
        res = service.posts().list(blogId=BLOG_ID, maxResults=30, fetchBodies=False).execute()
        items = res.get("items", [])
        return [{"title": p["title"], "url": p["url"]} for p in items if "url" in p]
    except Exception as e:
        print(f"Warning fetching existing posts: {e}", flush=True)
        return []


def get_google_trends_context():
    trends = []
    for geo in ["US", "GB"]:
        try:
            feed = feedparser.parse(f"https://trends.google.com/trending/rss?geo={geo}")
            for entry in feed.entries[:15]:
                trends.append(entry.title)
        except Exception as e:
            print(f"Warning fetching Google Trends ({geo}): {e}", flush=True)
    return list(dict.fromkeys(trends))[:20]


def build_recipe_prompt(existing_posts, trends):
    existing_titles = [p["title"] for p in existing_posts] if existing_posts else ["None yet"]
    internal_links_list = (
        "\n".join([f"- {p['title']}: {p['url']}" for p in existing_posts[:12]])
        if existing_posts
        else "No existing posts yet."
    )
    current_month = datetime.datetime.now(datetime.timezone.utc).strftime("%B %Y")

    return f"""
    You are an expert food blogger, Pinterest marketer, and SEO specialist running an Air Fryer recipe website ({SITE_DOMAIN}).
    Current Date: {current_month}
    Current Google Trends Topics: {', '.join(trends)}

    Task:
    1. Pick a high-search-demand, popular Air Fryer recipe idea right now.
    2. DO NOT duplicate any of these already-published recipes: {', '.join(existing_titles)}.
    3. Choose ONLY ONE category label from this exact list: {ALLOWED_LABELS}. Make sure the recipe genuinely fits that category.
    4. Generate punchy text overlays for 2 Pinterest pins (`pin1_headline`, `pin1_subtitle`, `pin2_headline`, `pin2_subtitle`) and an SEO `pinterest_description`.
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


def normalize_recipe_dict(data):
    validated = RecipePost.model_validate(data)
    return validated.model_dump()


def generate_with_gemini(prompt):
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY not set.")

    client = genai.Client(api_key=gemini_key)
    models_to_try = list(dict.fromkeys([m for m in GEMINI_TEXT_MODELS if m]))
    last_error = None

    for model_name in models_to_try:
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            try:
                print(f"Calling Gemini {model_name} (attempt {attempt}/{max_attempts})...", flush=True)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=RecipePost,
                        temperature=0.7,
                    ),
                )
                return normalize_recipe_dict(json.loads(response.text))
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
                    wait_seconds = 4 + random.uniform(0.5, 2.0)
                    print(
                        f"Gemini {model_name} busy ({err_str[:80]}). Retrying in {wait_seconds:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                else:
                    print(f"Gemini {model_name} failed ({err_str[:120]}). Trying next model...", flush=True)
                    break

    raise RuntimeError(f"Gemini failed: {last_error}")


def generate_with_groq(prompt):
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY not set.")

    schema_hint = {
        "title": "string",
        "slug": "string",
        "label": f"one of {ALLOWED_LABELS}",
        "image_prompt": "string",
        "meta_description": "string",
        "pin1_headline": "string",
        "pin1_subtitle": "string",
        "pin2_headline": "string",
        "pin2_subtitle": "string",
        "pinterest_description": "string",
        "html_content": "string",
    }

    models_to_try = list(dict.fromkeys([m for m in GROQ_TEXT_MODELS if m]))
    last_error = None

    for model_name in models_to_try:
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                print(f"Calling Groq {model_name} (attempt {attempt}/{max_attempts})...", flush=True)
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {groq_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "temperature": 0.7,
                        "max_tokens": 4096,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You return strictly valid JSON matching this structure: "
                                    + json.dumps(schema_hint)
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                    },
                    timeout=60,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")

                content = resp.json()["choices"][0]["message"]["content"]
                return normalize_recipe_dict(json.loads(content))
            except Exception as e:
                last_error = e
                err_str = str(e)
                is_transient = (
                    "429" in err_str
                    or "503" in err_str
                    or "500" in err_str
                    or "rate_limit" in err_str.lower()
                )
                if is_transient and attempt < max_attempts:
                    wait_seconds = (4 * (2 ** (attempt - 1))) + random.uniform(0.5, 2.5)
                    print(
                        f"Groq {model_name} rate-limited/busy ({err_str[:80]}). Retrying in {wait_seconds:.1f}s...",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
                else:
                    print(f"Groq {model_name} failed ({err_str[:120]}). Trying next option...", flush=True)
                    break

    raise RuntimeError(f"Groq failed: {last_error}")


def generate_recipe_data(existing_posts, trends):
    prompt = build_recipe_prompt(existing_posts, trends)
    errors = []

    for provider_name, fn in [("Gemini", generate_with_gemini), ("Groq", generate_with_groq)]:
        try:
            return fn(prompt)
        except Exception as e:
            print(f"{provider_name} provider error: {e}", flush=True)
            errors.append(f"{provider_name}: {e}")

    raise RuntimeError("All AI providers failed: " + " | ".join(errors))


def generate_image_with_gemini(prompt_text, aspect_ratio="3:2"):
    """Tries gemini-2.5-flash-image and gemini-3.1-flash-image-preview (2 attempts each)."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY not set for image generation.")

    client = genai.Client(api_key=gemini_key)
    last_error = None

    for model_name in GEMINI_IMAGE_MODELS:
        for attempt in range(1, 3):  # 2 attempts per model
            try:
                print(f"Generating image via {model_name} (attempt {attempt}/2)...", flush=True)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
                    ),
                )
                for part in response.candidates[0].content.parts:
                    if part.inline_data and part.inline_data.data:
                        raw_bytes = part.inline_data.data
                        if isinstance(raw_bytes, str):
                            raw_bytes = base64.b64decode(raw_bytes)
                        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                        print(f"Image generated cleanly via {model_name} ({img.size}).", flush=True)
                        return img
                raise RuntimeError("No image bytes returned in Gemini response.")
            except Exception as e:
                last_error = e
                print(f"{model_name} image attempt {attempt}/2 failed: {str(e)[:120]}", flush=True)
                if attempt < 2:
                    time.sleep(3 + random.uniform(0.5, 1.5))

    raise RuntimeError(f"All Gemini image models failed: {last_error}")


def generate_image_with_cloudflare(prompt_text, width=1200, height=800):
    """Fallback watermark-free image generation using Cloudflare Workers AI."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN not set.")

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CLOUDFLARE_IMAGE_MODEL}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    # Snap dimensions to multiples of 64 within Cloudflare limits
    cf_width = min(1024, max(512, (width // 64) * 64))
    cf_height = min(1024, max(512, (height // 64) * 64))

    last_error = None
    for attempt in range(1, 3):
        try:
            print(f"Generating fallback image via Cloudflare {CLOUDFLARE_IMAGE_MODEL} (attempt {attempt}/2)...", flush=True)
            resp = requests.post(
                url,
                headers=headers,
                json={
                    "prompt": prompt_text,
                    "width": cf_width,
                    "height": cf_height,
                    "steps": 6,
                },
                timeout=60,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")

            content_type = resp.headers.get("Content-Type", "")
            if "application/json" in content_type:
                b64_img = resp.json()["result"]["image"]
                img_bytes = base64.b64decode(b64_img)
            else:
                img_bytes = resp.content

            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            print(f"Fallback image generated via Cloudflare ({img.size}).", flush=True)
            return img
        except Exception as e:
            last_error = e
            print(f"Cloudflare image attempt {attempt}/2 failed: {str(e)[:120]}", flush=True)
            if attempt < 2:
                time.sleep(3)

    raise RuntimeError(f"Cloudflare image generation failed: {last_error}")


def fetch_watermark_free_image(prompt_text, aspect_ratio="3:2", width=1200, height=800):
    """Tries Gemini image models first (2 attempts each), then falls back to Cloudflare Workers AI."""
    try:
        return generate_image_with_gemini(prompt_text, aspect_ratio=aspect_ratio)
    except Exception as gemini_err:
        print(f"Switching to Cloudflare image fallback ({gemini_err})", flush=True)
        return generate_image_with_cloudflare(prompt_text, width=width, height=height)


def generate_and_save_recipe_images(image_prompt, slug):
    """Generates a watermark-free 1200x800 horizontal Blogger image plus a companion shot for Pin 2."""
    os.makedirs("images", exist_ok=True)
    timestamp = int(time.time())
    hero_filename = f"{slug[:40]}-{timestamp}.jpg"
    hero_path = os.path.join("images", hero_filename)

    hero_prompt = (
        f"Editorial food photography of {image_prompt}. Soft bright natural daylight coming from a window on the left, "
        f"served on a ceramic plate on a rustic wooden kitchen table with a small dipping sauce bowl, fresh herbs, and fork. "
        f"Golden crispy air-fried texture, shallow depth of field, magazine-quality DSLR photo, no text, no watermark."
    )

    raw_hero = fetch_watermark_free_image(hero_prompt, aspect_ratio="3:2", width=1024, height=704)
    hero_img = ImageOps.fit(raw_hero, (1200, 800), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    hero_img.save(hero_path, "JPEG", quality=93)

    detail_prompt = (
        f"Close-up editorial food photo of {image_prompt} served on a wooden board or air fryer basket with fresh herbs and dipping sauce, "
        f"bright natural window lighting, crispy appetizing details, DSLR macro food photography, no text, no watermark."
    )
    try:
        raw_detail = fetch_watermark_free_image(detail_prompt, aspect_ratio="4:3", width=1024, height=768)
        detail_img = ImageOps.fit(raw_detail, (1200, 800), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    except Exception as e:
        print(f"Companion image skipped, reusing main shot for Pin 2 collage: {e}", flush=True)
        detail_img = hero_img.copy()

    cdn_url = f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@main/images/{hero_filename}"
    return cdn_url, hero_path, detail_img


def load_font(size, bold=True):
    candidates = [
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_pin1_hero_style(hero_path, output_path, headline, subtitle):
    """Pin 1 (1000x1500): Top dark gradient, bold white uppercase headline, warm peach subtitle, orange rule, domain footer."""
    W, H = 1000, 1500
    base = Image.open(hero_path).convert("RGB")
    pin = ImageOps.fit(base, (W, H), method=Image.Resampling.LANCZOS, centering=(0.5, 0.55))

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    gradient_height = 680
    for y in range(gradient_height):
        alpha = int(215 * ((1 - (y / gradient_height)) ** 1.45))
        draw.line([(0, y), (W, y)], fill=(15, 12, 10, alpha))

    footer_top = 1365
    draw.rectangle([(0, footer_top), (W, H)], fill=(26, 24, 23, 248))
    draw.line([(70, footer_top + 18), (W - 70, footer_top + 18)], fill=(230, 126, 34, 255), width=4)

    pin = Image.alpha_composite(pin.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(pin)

    title_font = load_font(92, bold=True)
    wrapped_lines = textwrap.wrap(headline.upper(), width=14)[:3]
    current_y = 90
    for line in wrapped_lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (W - text_w) // 2
        draw.text((x + 3, current_y + 4), line, font=title_font, fill=(0, 0, 0, 160))
        draw.text((x, current_y), line, font=title_font, fill=(255, 255, 255, 255))
        current_y += text_h + 20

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

    domain_font = load_font(34, bold=False)
    d_bbox = draw.textbbox((0, 0), SITE_DOMAIN, font=domain_font)
    d_w = d_bbox[2] - d_bbox[0]
    draw.text(((W - d_w) // 2, footer_top + 48), SITE_DOMAIN, font=domain_font, fill=(245, 245, 245, 255))

    pin.convert("RGB").save(output_path, "JPEG", quality=92)


def render_pin2_collage_style(hero_path, detail_img, output_path, headline, subtitle):
    """Pin 2 (1000x1500): Two-photo split collage with cream center banner, pill domain badge, and dark bottom bar."""
    W, H = 1000, 1500
    pin = Image.new("RGB", (W, H), (247, 243, 237))
    draw = ImageDraw.Draw(pin)

    hero_base = Image.open(hero_path).convert("RGB")
    top_photo = ImageOps.fit(hero_base, (W, 540), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    bottom_photo = ImageOps.fit(detail_img.convert("RGB"), (W, 535), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))

    pin.paste(top_photo, (0, 0))

    banner_top, banner_bottom = 540, 890
    draw.rectangle([(0, banner_top), (W, banner_bottom)], fill=(247, 243, 237))

    main_font = load_font(62, bold=True)
    main_lines = textwrap.wrap(headline, width=22)[:2]
    y_cursor = banner_top + 28
    for line in main_lines:
        bbox = draw.textbbox((0, 0), line, font=main_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((W - tw) // 2, y_cursor), line, font=main_font, fill=(32, 52, 74))
        y_cursor += th + 8

    dot_y = y_cursor + 12
    for x in range(220, W - 220, 18):
        draw.ellipse([(x, dot_y), (x + 6, dot_y + 6)], fill=(195, 175, 145))

    sub_font = load_font(46, bold=True)
    sub_lines = textwrap.wrap(subtitle, width=28)[:1]
    y_cursor = dot_y + 22
    for line in sub_lines:
        bbox = draw.textbbox((0, 0), line, font=sub_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((W - tw) // 2, y_cursor), line, font=sub_font, fill=(32, 52, 74))
        y_cursor += th + 10

    pill_font = load_font(30, bold=True)
    p_bbox = draw.textbbox((0, 0), SITE_DOMAIN, font=pill_font)
    pw = p_bbox[2] - p_bbox[0]
    ph = p_bbox[3] - p_bbox[1]
    pill_w = pw + 56
    pill_h = ph + 24
    pill_x1 = (W - pill_w) // 2
    pill_y1 = banner_bottom - pill_h - 14
    draw.rounded_rectangle(
        [(pill_x1, pill_y1), (pill_x1 + pill_w, pill_y1 + pill_h)],
        radius=pill_h // 2,
        fill=(255, 255, 255),
    )
    draw.text(
        ((W - pw) // 2, pill_y1 + (pill_h - ph) // 2 - 3),
        SITE_DOMAIN,
        font=pill_font,
        fill=(32, 52, 74),
    )

    pin.paste(bottom_photo, (0, banner_bottom))

    footer_y = 1425
    draw.rectangle([(0, footer_y), (W, H)], fill=(38, 58, 79))
    tagline = "Bringing Delicious Recipes to Your Kitchen"
    tag_font = load_font(32, bold=False)
    t_bbox = draw.textbbox((0, 0), tagline, font=tag_font)
    t_w = t_bbox[2] - t_bbox[0]
    draw.text(((W - t_w) // 2, footer_y + 20), tagline, font=tag_font, fill=(255, 255, 255))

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
    print(f"Generating horizontal recipe image for: {recipe['title']} [{chosen_label}]", flush=True)
    image_url, local_hero_path, detail_img = generate_and_save_recipe_images(recipe["image_prompt"], clean_slug)

    hero_image_html = f"""
    <div class="separator" style="clear: both; text-align: center; margin-bottom: 24px;">
        <img src="{image_url}" alt="{recipe['title']}" title="{recipe['title']}" style="width: 100%; max-width: 800px; height: auto; aspect-ratio: 3 / 2; object-fit: cover; border-radius: 10px;" />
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

    render_pin1_hero_style(local_hero_path, pin1_path, recipe["pin1_headline"], recipe["pin1_subtitle"])
    render_pin2_collage_style(local_hero_path, detail_img, pin2_path, recipe["pin2_headline"], recipe["pin2_subtitle"])
    print("Generated 2 Pinterest pins.", flush=True)

    send_pins_to_telegram(pin1_path, pin2_path, post_url, recipe)


if __name__ == "__main__":
    main()
