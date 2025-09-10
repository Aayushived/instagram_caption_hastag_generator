# app.py  — Streamlit version of your IG Caption + Vision workflow (+ SEO descriptions)
import os, json, re, base64
from typing import List, Dict, Any
import streamlit as st
from openai import OpenAI

# -------------------- Config --------------------
st.set_page_config(page_title="IG Caption Generator", page_icon="✨", layout="wide")

# 🔑 Embed API key here (local only — not for production)
OPENAI_API_KEY = "sk-xxxxxxxxxxxxxxxxxxx" #Replcae the API Key

if not OPENAI_API_KEY or OPENAI_API_KEY == "sk-your_real_api_key_here":
    st.error("⚠️ Please replace OPENAI_API_KEY in app.py with your real key.")
    client = None
else:
    client = OpenAI(api_key=OPENAI_API_KEY)

# --- Multiselect with inline "➕ Custom…" option ---
def multiselect_with_inline_custom(
    label: str,
    options_key: str,
    selected_key: str,
    default_options: list[str],
    default_selected: list[str],
    allow_duplicates: bool = False,
):
    SENTINEL = "➕ Custom…"

    # bootstrap options & selected in session
    if options_key not in st.session_state:
        st.session_state[options_key] = default_options[:]
    if selected_key not in st.session_state:
        st.session_state[selected_key] = default_selected[:]

    # compose options list with sentinel at the end
    opts = st.session_state[options_key] + [SENTINEL]

    # render multiselect
    current = st.multiselect(
        label,
        options=opts,
        default=st.session_state[selected_key],
        key=f"ms_{selected_key}",
    )

    # if user chose the sentinel, show inline input
    if SENTINEL in current:
        cols = st.columns([3,1])
        with cols[0]:
            new_val = st.text_input(
                f"Add custom {label.lower()}",
                key=f"ti_{selected_key}",
                placeholder=f"Type a {label.lower()} and click Add",
            )
        with cols[1]:
            if st.button("Add", key=f"btn_{selected_key}", use_container_width=True):
                v = (new_val or "").strip()
                if v:
                    # add to options if missing
                    if v not in st.session_state[options_key]:
                        st.session_state[options_key].append(v)

                    # replace sentinel in current selection with the new value
                    new_sel = [x for x in current if x != SENTINEL]
                    if allow_duplicates or v not in new_sel:
                        new_sel.append(v)

                    # persist selection + clear input
                    st.session_state[selected_key] = new_sel
                    st.session_state[f"ti_{selected_key}"] = ""
                    # force UI refresh so the multiselect reflects the change immediately
                    st.rerun()
        # while waiting for Add, keep previous selection without duplicating sentinel
        current = [x for x in current if x != SENTINEL]

    # persist selection if changed
    if current != st.session_state[selected_key]:
        st.session_state[selected_key] = current

    return st.session_state[selected_key]

# -------------------- Helpers --------------------
def tidy_hashtags(brief: str, keywords: List[str], location: List[str], mode: str = "balanced", cap: int = 30):
    seeds = set()
    for k in keywords or []:
        k = re.sub(r'[^a-zA-Z0-9\s-]', '', k).strip()
        if k:
            seeds.add(k)
    for token in re.findall(r"[a-zA-Z][a-zA-Z ]{2,}", (brief or "")):
        token = token.lower().strip()
        if len(token.split()) <= 3 and token not in {"with", "and", "the"}:
            seeds.add(token)

    niche, mid, broad = [], [], ["#Fashion", "#Style", "#OOTD"]
    for t in sorted(seeds):
        ht = "#" + t.title().replace(" ", "")
        if len(t.split()) >= 2:
            niche.append(ht)
        else:
            mid.append(ht)

    if location:
        for loc in location[:3]:
            niche.insert(0, f"#{loc.title()}")

    if mode == "niche-heavy":
        niche = niche[:18]; mid = mid[:8]; broad = broad[:4]
    elif mode == "broad-heavy":
        niche = niche[:10]; mid = mid[:8]; broad = broad[:12]
    elif mode == "location-first":
        niche = niche[:15]; mid = mid[:10]; broad = broad[:5]
    else:
        niche = niche[:15]; mid = mid[:10]; broad = broad[:8]

    alltags = (niche + mid + broad)[:cap]
    return {
        "niche": alltags[:len(niche)],
        "mid": alltags[len(niche):len(niche)+len(mid)],
        "broad": alltags[len(niche)+len(mid):]
    }

def normalize_product_json(p: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(p, dict) and "product" in p and isinstance(p["product"], dict):
        p = p["product"]
    return {
        "title": p.get("title", "unknown"),
        "short_description": p.get("short_description", "") or "unknown",
        "long_description": p.get("long_description", "") or "unknown",
        "category": p.get("category", "") or "unknown",
        "attributes": p.get("attributes", {}) if isinstance(p.get("attributes", {}), dict) else {},
        "use_cases": p.get("use_cases", []) if isinstance(p.get("use_cases", []), list) else [],
        "care_instructions": p.get("care_instructions", []) if isinstance(p.get("care_instructions", []), list) else [],
        "suggested_tags": p.get("suggested_tags", []) if isinstance(p.get("suggested_tags", []), list) else [],
    }

def build_keywords_from_product(p: Dict[str, Any]) -> List[str]:
    tokens = set()
    for val in (p.get("attributes") or {}).values():
        if not val:
            continue
        for s in str(val).split():
            s = str(s).strip().lower()
            if s:
                tokens.add(s)
    for tag in p.get("suggested_tags", []) or []:
        t = str(tag).replace("#", "").strip().lower()
        if t:
            tokens.add(t)
    for s in str(p.get("category", "")).split():
        s = s.strip().lower()
        if s:
            tokens.add(s)
    for w in str(p.get("title", "")).split():
        w = w.strip().lower()
        if 3 <= len(w) <= 20:
            tokens.add(w)
    for sw in ["with","and","for","the","a","an","of","to","in","by","on"]:
        tokens.discard(sw)
    return list(tokens)[:25]

# -------------------- OpenAI Calls --------------------
VISION_SYSTEM_PROMPT = """You are a product copy assistant.
Return a SINGLE JSON object with exactly these top-level keys:
title, short_description, long_description, category, attributes, use_cases, care_instructions, suggested_tags.
"""

CAPTION_SYSTEM_PROMPT = """You are an Instagram copywriter. Produce concise, on-brand captions with a strong hook, clear CTA, and natural emojis.
Return STRICT JSON with keys: captions {short, medium, long}, hashtags {niche, mid, broad}, first_comment, tone_notes.
"""

SEO_SYSTEM_PROMPT = """You are an e-commerce SEO copywriter.
Write **search-optimized** product content that is factually grounded in the provided product info.
Return STRICT JSON with exactly these keys:
- seo_title (<= 60 chars)
- product_title
- bullet_points (array of 5 short bullets)
- long_description (150–300 words, scannable paragraphs)
- meta_title (<= 60 chars)
- meta_description (<= 155 chars)
- keywords (10–20 phrases)
- slug (lowercase, hyphenated, safe)
- json_ld (a schema.org Product object as compact JSON string)
Do NOT invent brands or specs. If unknown, omit that detail rather than guessing.
"""

def openai_describe_image(file_bytes: bytes, content_type: str) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("Missing API key")
    b64 = base64.b64encode(file_bytes).decode("utf-8")
    data_url = f"data:{content_type or 'image/jpeg'};base64,{b64}"
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type":"text","text":"Describe the product in this image for an e-commerce listing."},
                {"type":"image_url","image_url":{"url": data_url}}
            ]}
        ],
    )
    return normalize_product_json(json.loads(resp.choices[0].message.content))

def openai_generate_captions(payload: Dict[str, Any]) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("Missing API key")
    user_prompt = f"""Brand voice: {payload['voice']}; Audience: {', '.join(payload['audience'])}; Language: {payload['language']};
Location: {', '.join(payload.get('location') or []) or 'None'}; Length: {payload['length']}; CTA: {', '.join(payload['cta'])};
Style: {payload['style']}; Tone: {payload['tone']}; Emoji density: {payload['emojis']}; Platform: {payload['platform']}; Post type: {payload['post_type']};
Season/Event: {payload.get('season') or 'None'};
Key brand words: {', '.join(payload['keywords']) or 'None'};
Words to avoid: {', '.join(payload['dont_say']) or 'None'};

Post description:
\"\"\"{payload['brief']}\"\"\"\

Return strict JSON with:
- captions: {{ short, medium, long }} (distinct hooks and structure)
- hashtags: {{ niche, mid, broad }} (leave empty arrays; server will fill rule-based)
- first_comment: a single string (optional extra hashtags if needed)
- tone_notes: 1–2 bullets explaining copy choices
"""
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0.8,
        messages=[
            {"role": "system", "content": CAPTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"}
    )
    llm = json.loads(resp.choices[0].message.content)
    llm["hashtags"] = tidy_hashtags(
        brief=payload["brief"],
        keywords=payload["keywords"],
        location=payload.get("location") or [],
        mode=payload["hashtags_mode"],
        cap=30
    )
    if not payload["first_comment"]:
        llm["first_comment"] = ""
    return llm

def openai_generate_seo(product: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """
    product: dict with title, short_description, long_description, category, attributes, etc.
    settings: brand, target_query, price, availability, marketplace, tone
    """
    if client is None:
        raise RuntimeError("Missing API key")

    # Build a compact product summary for the prompt
    attrs_str = ", ".join([f"{k}: {v}" for k, v in (product.get("attributes") or {}).items()])
    prod_summary = f"""
Title: {product.get('title','unknown')}
Category: {product.get('category','unknown')}
Short: {product.get('short_description','unknown')}
Long: {product.get('long_description','unknown')}
Attributes: {attrs_str or '—'}
Suggested tags: {', '.join(product.get('suggested_tags') or [])}
"""

    user_prompt = f"""
Target query: {settings.get('target_query') or '—'}
Brand (optional): {settings.get('brand') or '—'}
Price (optional): {settings.get('price') or '—'}
Availability (optional): {settings.get('availability') or 'In stock'}
Marketplace (optional): {settings.get('marketplace') or 'Generic storefront'}
Tone: {settings.get('seo_tone') or 'neutral, helpful'}

Product information to base the SEO copy on:
\"\"\"{prod_summary.strip()}\"\"\"
"""

    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        temperature=0.5,
        messages=[
            {"role": "system", "content": SEO_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

# -------------------- UI --------------------
st.title("📸→📝 Instagram Caption Generator")
st.write("Upload a product photo or type a brief, then generate captions + hashtags. Now with SEO product descriptions too!")

with st.expander("API status"):
    st.write({"OPENAI_API_KEY_present": bool(OPENAI_API_KEY)})

col_left, col_right = st.columns([1, 1])

# ----- Left: Image upload & product extraction -----
with col_left:
    st.subheader("1) Product Image (optional)")
    img = st.file_uploader("Upload a product photo", type=["jpg", "jpeg", "png", "webp"])
    product = None
    if img is not None:
        st.image(img, caption="Preview", use_container_width=True)
        if st.button("Extract Product Description"):
            try:
                product = openai_describe_image(img.read(), img.type)
                st.session_state["product"] = product
                # Pre-fill the brief below
                long_or_combo = (product.get("long_description") or "").strip() or \
                                " — ".join([product.get("title",""), product.get("short_description","")]).strip(" —")
                st.session_state["brief"] = long_or_combo
                # Keywords merge
                auto_kw = build_keywords_from_product(product)
                prev_kw = st.session_state.get("keywords", [])
                merged = list({*prev_kw, *auto_kw})
                st.session_state["keywords"] = merged[:30]
                st.success("Description & keywords auto-filled!")
            except Exception as e:
                st.error(f"Extract failed: {e}")

    # Show last extracted product summary
    if "product" in st.session_state:
        p = st.session_state["product"]
        with st.container(border=True):
            st.caption("Extracted Product Summary")
            st.markdown(f"**Title:** {p.get('title','unknown')}")
            st.markdown(f"**Category:** {p.get('category','unknown')}")
            attrs = p.get("attributes") or {}
            if attrs:
                st.markdown("**Attributes:** " + ", ".join([f"{k}: {v}" for k,v in attrs.items()]))
            tags = p.get("suggested_tags") or []
            st.markdown("**Tags:** " + (", ".join(tags) if tags else "—"))

# ----- Right: Brief & options -----
with col_right:
    st.subheader("2) Post Brief / Description")

    default_brief = st.session_state.get("brief", "")
    brief = st.text_area("Describe the post (or use image extraction)", value=default_brief, height=140)
    st.session_state["brief"] = brief

    st.caption(f"Characters: {len(brief)}")

    st.subheader("3) Controls")

    voice = st.selectbox("Voice", ["luxury","playful","casual","minimalist","street","romantic","educational","bold"], index=0)
    language = st.selectbox("Language", ["English","Hindi","Gujarati","Hinglish","Bilingual"], index=0)
    length = st.selectbox("Length", ["short","medium","long","story"], index=1)
    tone = st.selectbox("Tone", ["casual","formal","inspirational","humorous"], index=0)
    emojis = st.selectbox("Emoji Density", ["none","light","medium","heavy"], index=2)
    style = st.selectbox("Style", ["salesy","storytelling","educational","testimonial","influencer-style"], index=1)
    hashtags_mode = st.selectbox("Hashtags Mode", ["balanced","niche-heavy","broad-heavy","location-first"], index=0)
    platform = st.selectbox("Platform", ["Instagram","Facebook","LinkedIn","Twitter"], index=0)
    post_type = st.selectbox("Post Type", ["single image","carousel","reel","story","product launch"], index=0)
    season = st.selectbox("Season/Event", ["","Diwali","Christmas","Valentine's Day","Summer Sale"], index=0)

    # Audience (with inline Custom…)
    audience = multiselect_with_inline_custom(
        label="Audience",
        options_key="opt_audience",
        selected_key="sel_audience",
        default_options=["Gen-Z", "Millennials", "Working Professionals", "Couples", "Fashion Enthusiasts",
                         "Fitness Lovers", "B2B Buyers"],
        default_selected=["Gen-Z"],
    )

    # Location (with inline Custom…)
    location = multiselect_with_inline_custom(
        label="Location",
        options_key="opt_location",
        selected_key="sel_location",
        default_options=["Mumbai", "Delhi", "Bengaluru", "Dubai", "Global"],
        default_selected=["Mumbai"],
    )

    # CTA (with inline Custom…)
    cta = multiselect_with_inline_custom(
        label="CTA",
        options_key="opt_cta",
        selected_key="sel_cta",
        default_options=["Shop Now", "Link in Bio", "DM to order", "Save this Post", "Tag a Friend",
                         "Share with Someone", "Follow for More"],
        default_selected=["DM to order"],
    )

    # keywords / banned words (comma-separated)
    kw_default = st.session_state.get("keywords", [])
    kw_text = st.text_input(
        "Keywords (comma-separated)",
        value=", ".join(kw_default) if kw_default else "",
        placeholder="e.g., anti tarnish, handcrafted, festive",
    )
    keywords = [k.strip() for k in kw_text.split(",") if k.strip()]
    st.session_state["keywords"] = keywords  # keep in state for image-autofill merge

    ban_text = st.text_input(
        "Words to avoid (comma-separated)",
        value="",
        placeholder="e.g., cheap, 100% guarantee",
    )
    dont_say = [b.strip() for b in ban_text.split(",") if b.strip()]

    # ✅ Added controls:
    variants = st.number_input("How many caption variants?", min_value=1, max_value=10, value=3, step=1)
    first_comment = st.checkbox("Generate First Comment", value=True)

# ----- Generate (Captions/Hashtags) -----
st.markdown("---")
generate_col, _ = st.columns([1, 3])
with generate_col:
    if st.button("✨ Generate Captions & Hashtags", type="primary", use_container_width=False):
        if not OPENAI_API_KEY:
            st.error("Missing OPENAI_API_KEY.")
        elif not (brief or "").strip():
            st.error("Please provide a brief or extract from an image first.")
        else:
            with st.spinner("Generating…"):
                try:
                    payload = {
                        "brief": brief.strip(),
                        "voice": voice,
                        "audience": audience,
                        "language": language,
                        "location": location,
                        "length": length,
                        "cta": cta,
                        "keywords": keywords,
                        "dont_say": dont_say,
                        "tone": tone,
                        "emojis": emojis,
                        "style": style,
                        "hashtags_mode": hashtags_mode,
                        "platform": platform,
                        "post_type": post_type,
                        "season": season or None,
                        "audience_action": "engage",
                        "variants": variants,
                        "first_comment": first_comment,
                    }
                    out = openai_generate_captions(payload)
                    st.session_state["result"] = out
                    st.success("Done!")
                except Exception as e:
                    st.error(f"OpenAI call failed: {e}")

# ----- Results (Captions/Hashtags) -----
if "result" in st.session_state:
    res = st.session_state["result"]
    st.header("Results")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Captions")
        st.code(f"""Short:
{res.get('captions', {}).get('short', '')}

Medium:
{res.get('captions', {}).get('medium', '')}

Long:
{res.get('captions', {}).get('long', '')}
""", language="markdown")
    with c2:
        st.subheader("Hashtags")
        niche = " ".join(res.get("hashtags", {}).get("niche", []))
        mid = " ".join(res.get("hashtags", {}).get("mid", []))
        broad = " ".join(res.get("hashtags", {}).get("broad", []))
        st.code(f"""Niche:
{niche}

Mid:
{mid}

Broad:
{broad}
""", language="markdown")

    st.subheader("First Comment")
    st.code(res.get("first_comment", ""), language="markdown")

    if res.get("tone_notes"):
        st.subheader("Tone Notes")
        st.write(res["tone_notes"])

# ===================== SEO SECTION =====================
st.markdown("---")
st.header("🔍 SEO-Optimized Product Description")

# Build a product dict source: prefer extracted product; else, synthesize from brief
def product_from_state_or_brief() -> Dict[str, Any]:
    if "product" in st.session_state:
        return st.session_state["product"]
    # Fallback: create a minimal product object from the brief + keywords
    return {
        "title": "unknown",
        "short_description": (brief or "unknown")[:120],
        "long_description": brief or "unknown",
        "category": "unknown",
        "attributes": {"notes": ", ".join(keywords) if keywords else ""},
        "use_cases": [],
        "care_instructions": [],
        "suggested_tags": [f"#{k.replace(' ', '')}" for k in (keywords or [])][:10],
    }

# SEO controls
seo_cols = st.columns(3)
with seo_cols[0]:
    target_query = st.text_input("Target search query (optional)", placeholder="e.g., gold-plated hoop earrings")
with seo_cols[1]:
    brand = st.text_input("Brand (optional)", placeholder="e.g., Luminory")
with seo_cols[2]:
    price = st.text_input("Price (optional)", placeholder="e.g., ₹1499")

seo_cols2 = st.columns(3)
with seo_cols2[0]:
    availability = st.selectbox("Availability", ["In stock","Out of stock","Preorder"], index=0)
with seo_cols2[1]:
    marketplace = st.selectbox("Marketplace style", ["Generic storefront","Amazon","Flipkart","Etsy","Shopify"], index=0)
with seo_cols2[2]:
    seo_tone = st.selectbox("SEO tone", ["neutral, helpful","premium & elegant","friendly & approachable","technical & precise"], index=0)

if st.button("🧠 Generate SEO Description", use_container_width=False):
    prod = product_from_state_or_brief()
    with st.spinner("Writing SEO copy…"):
        try:
            seo = openai_generate_seo(
                product=prod,
                settings={
                    "target_query": target_query,
                    "brand": brand,
                    "price": price,
                    "availability": availability,
                    "marketplace": marketplace,
                    "seo_tone": seo_tone,
                },
            )
            st.session_state["seo"] = seo
            st.success("SEO content generated!")
        except Exception as e:
            st.error(f"OpenAI SEO call failed: {e}")

# Show SEO results
if "seo" in st.session_state:
    seo = st.session_state["seo"]
    st.subheader("SEO Output")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**SEO Title**")
        st.code(seo.get("seo_title", ""), language="markdown")
        st.markdown("**Product Title**")
        st.code(seo.get("product_title", ""), language="markdown")
        st.markdown("**Meta Title**")
        st.code(seo.get("meta_title", ""), language="markdown")
        st.markdown("**Meta Description**")
        st.code(seo.get("meta_description", ""), language="markdown")
        st.markdown("**Slug**")
        st.code(seo.get("slug", ""), language="markdown")

    with c4:
        st.markdown("**Bullet Points (5)**")
        bullets = seo.get("bullet_points", []) or []
        st.code("\n".join([f"• {b}" for b in bullets]), language="markdown")
        st.markdown("**Keywords**")
        st.code(", ".join(seo.get("keywords", []) or []), language="markdown")

    st.markdown("**Long Description**")
    st.write(seo.get("long_description", ""))

    st.markdown("**JSON-LD (schema.org Product)**")
    # If the model returns json_ld as a string, try to pretty print; otherwise, dump it
    json_ld_raw = seo.get("json_ld", "")
    try:
        json_ld_obj = json.loads(json_ld_raw) if isinstance(json_ld_raw, str) else json_ld_raw
        st.json(json_ld_obj, expanded=False)
        json_ld_download = json.dumps(json_ld_obj, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        st.code(str(json_ld_raw), language="json")
        json_ld_download = str(json_ld_raw)

    # Downloads
    st.download_button(
        "⬇️ Download SEO JSON",
        data=json.dumps(seo, ensure_ascii=False, indent=2),
        file_name="seo_product_copy.json",
        mime="application/json",
    )
    st.download_button(
        "⬇️ Download JSON-LD",
        data=json_ld_download,
        file_name="product.jsonld",
        mime="application/ld+json",
    )
