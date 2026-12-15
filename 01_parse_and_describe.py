"""
Appendix code 1 of 2: parse the Instagram and Facebook data exports and describe the dataset.

Project: "How mental-health ads reach a user without health targeting" (IGA 538, Harvard Kennedy School)

What it does
  1. Reads only the export files listed in FILES below (message folders are never opened).
  2. Writes tidy tables to analysis_out/appendix/data/ (Parquet):
       ads.parquet          one row per ad impression (ads_viewed.json)
       activity.parquet     one row per item of the user's own activity (views, likes, saves, searches, ...)
       categories.parquet   Meta's "other categories used to reach you"
       interests.parquet    Facebook "Ads interests"
       lists.parquet        advertisers holding a list that includes the user, with the list type
  3. Prints and saves a description of the dataset: record counts and date ranges per source
     (analysis_out/appendix/tables/dataset_description.csv).

Privacy: everything runs locally. The script prints counts and date ranges only, never the content of
individual records.

Requirements: Python 3.10+, pandas, pyarrow.
Run from the project folder (the paper uses the exports downloaded on October 30, 2026):
    python3 appendix/01_parse_and_describe.py --instagram exports/<instagram folder> --facebook exports/<facebook folder>
"""
from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis_out" / "appendix"
IG: Path = Path()          # Instagram export folder (JSON), set in main()
FB: Path = Path()          # Facebook export folder (HTML), set in main()
TZ = "America/New_York"                                                # all times are reported in Boston time

# Export files used, by role. Paths are relative to the Instagram export.
FILES = {
    "ads":            "ads_information/ads_and_topics/ads_viewed.json",
    "posts viewed":   "ads_information/ads_and_topics/posts_viewed.json",
    "videos watched": "ads_information/ads_and_topics/videos_watched.json",
    "threads viewed": "your_instagram_activity/threads/threads_viewed.json",
    "stories viewed": "your_instagram_activity/story_interactions/stories_viewed.json",
    "likes":          "your_instagram_activity/likes/liked_posts.json",
    "saves":          "your_instagram_activity/saved/saved_posts.json",
    "follows":        "connections/followers_and_following/following.json",
    "websites visited": "logged_information/link_history/link_history.json",
    "searches":       "logged_information/recent_searches/word_or_phrase_searches.json",
    "categories":     "ads_information/instagram_ads_and_businesses/other_categories_used_to_reach_you.json",
    "lists":          "ads_information/instagram_ads_and_businesses/advertisers_using_your_activity_or_information.json",
}
FB_INTERESTS = "logged_information/other_logged_information/ads_interests.html"


# ---------------------------------------------------------------------------------------------------------
# Reading Meta's record format
# ---------------------------------------------------------------------------------------------------------
def fix_text(s):
    """Meta exports store UTF-8 text as latin-1 escapes ('Ã©' for 'é'); undo that."""
    if not isinstance(s, str):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def load(rel: str):
    path = IG / rel
    if "messages" in rel or "inbox" in rel:                            # safeguard: never read messages
        raise ValueError("message files are not read")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def label(e: dict, name: str) -> str:
    """Value of one labelled field of a record ('Caption', 'URL', ...)."""
    for lv in e.get("label_values", []):
        if lv.get("label") == name:
            return fix_text(lv.get("value")) or ""
    return ""


def section(e: dict, title: str) -> dict:
    """First entry of a titled sub-section of a record, e.g. the 'Owner' of a post."""
    for lv in e.get("label_values", []):
        if lv.get("title") == title:
            items = lv.get("dict", [])
            if items:
                return {d.get("label"): fix_text(d.get("value")) for d in items[0].get("dict", [])}
    return {}


def to_time(seconds) -> pd.Series:
    return pd.to_datetime(pd.Series(seconds, dtype="float64"), unit="s", utc=True).dt.tz_convert(TZ)


# ---------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------
def parse_ads() -> pd.DataFrame:
    """One row per ad impression. An ad is identified by its post URL."""
    rows = []
    for e in load(FILES["ads"]):
        rows.append({"timestamp": e["timestamp"], "advertiser": section(e, "Owner").get("Name") or "(unknown)",
                     "url": label(e, "URL"), "caption": label(e, "Caption")[:400]})
    ads = pd.DataFrame(rows)
    ads["time"] = to_time(ads["timestamp"])
    return ads.sort_values("timestamp").reset_index(drop=True)


def parse_activity(ad_urls: set[str]) -> pd.DataFrame:
    """The user's own activity. `owner` is the account that posted the item; `text` is the short text used
    later to label each item by topic ('owner: caption', page title and domain, or the search query)."""
    rows = []
    for kind in ["posts viewed", "videos watched", "stories viewed", "likes", "saves"]:
        for e in load(FILES[kind]) or []:
            url = label(e, "URL")
            if kind == "videos watched" and (label(e, "Ad library public URL") or url in ad_urls):
                continue                                               # an ad logged as a video: not activity
            owner = section(e, "Owner").get("Name") or ""
            caption = label(e, "Caption")
            text = f"{owner}: {caption}" if owner else caption
            rows.append({"kind": kind, "timestamp": e.get("timestamp"), "owner": owner, "caption": caption[:400],
                         "url": url, "text": text[:400]})
    threads = (load(FILES["threads viewed"]) or {}).get("text_post_app_text_post_app_posts_seen", [])
    for e in threads:                                                  # Threads posts seen (author only)
        m = e.get("string_map_data", {})
        author = fix_text(m.get("Author", {}).get("value") or "")
        rows.append({"kind": "threads viewed", "timestamp": m.get("Time", {}).get("timestamp"), "owner": author,
                     "caption": "", "url": m.get("URL", {}).get("href") or "", "text": author})
    for e in load(FILES["websites visited"]) or []:
        link = label(e, "Website link you visited")
        title = label(e, "Title of website page you visited")
        rows.append({"kind": "websites visited", "timestamp": e.get("timestamp"), "owner": "", "caption": "",
                     "url": link, "text": f"{title} ({urlparse(link).netloc})"[:400]})
    for s in (load(FILES["searches"]) or {}).get("searches_keyword", []):
        m = s.get("string_map_data", {})
        rows.append({"kind": "searches", "timestamp": m.get("Time", {}).get("timestamp"), "owner": "",
                     "caption": "", "url": "", "text": m.get("Search", {}).get("value") or ""})
    for block in (load(FILES["follows"]) or {}).get("relationships_following", []):
        for s in block.get("string_list_data", []):
            rows.append({"kind": "follows", "timestamp": s.get("timestamp"), "owner": block.get("title") or
                         s.get("value") or "", "caption": "", "url": s.get("href") or "", "text": ""})
    act = pd.DataFrame(rows)
    act = act[act["timestamp"].notna()].drop_duplicates(["kind", "timestamp", "url", "owner", "caption"]).copy()
    act["time"] = to_time(act["timestamp"])
    return act.sort_values("timestamp").reset_index(drop=True)


def parse_categories() -> pd.DataFrame:
    doc = load(FILES["categories"]) or {}
    cats = [fix_text(v["value"]).strip() for lv in doc.get("label_values", []) for v in lv.get("vec", [])]
    return pd.DataFrame({"category": list(dict.fromkeys(c for c in cats if c))})


def parse_lists() -> pd.DataFrame:
    """Advertisers that uploaded a list containing the user ('customer list'), or logged the user through
    their website or app ('website / app activity')."""
    def list_type(lbl: str) -> str:
        low = lbl.lower()
        if "store you visited" in low or "in_person" in low:
            return "store_visit"
        if "interaction" in low or "remarketing" in low or "website" in low:
            return "website_activity"
        return "customer_list"
    rows = [{"advertiser": fix_text(v["value"]), "type": list_type(str(lv.get("label", "")))}
            for lv in (load(FILES["lists"]) or {}).get("label_values", []) for v in lv.get("vec", [])
            if isinstance(v, dict) and v.get("value")]
    return pd.DataFrame(rows).drop_duplicates()


class _HTMLText(HTMLParser):
    """Visible text of an HTML page, one string per text node."""
    def __init__(self):
        super().__init__(); self.text, self.skip = [], False
    def handle_starttag(self, tag, attrs):
        self.skip = self.skip or tag in ("style", "script", "title")
    def handle_endtag(self, tag):
        if tag in ("style", "script", "title"):
            self.skip = False
    def handle_data(self, s):
        if s.strip() and not self.skip:
            self.text.append(s.strip())


def parse_interests() -> pd.DataFrame:
    """Facebook 'Ads interests' (HTML export). The page header ends with '<from> to <until>'; every text
    node after it is one interest."""
    p = _HTMLText(); p.feed((FB / FB_INTERESTS).read_text(encoding="utf-8"))
    start = next(k for k, s in enumerate(p.text) if s == "to") + 2
    return pd.DataFrame({"interest": p.text[start:]})


# ---------------------------------------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------------------------------------
def describe(ads, act, cats, interests, lists) -> pd.DataFrame:
    fmt = lambda t: t.strftime("%Y-%m-%d %H:%M")
    rows = [{"source": "ads seen (impressions)", "records": len(ads), "first": fmt(ads["time"].min()),
             "last": fmt(ads["time"].max())}]
    for kind, g in act.groupby("kind", sort=False):
        rows.append({"source": kind, "records": len(g), "first": fmt(g["time"].min()), "last": fmt(g["time"].max())})
    rows += [{"source": "targeting categories", "records": len(cats), "first": "undated", "last": "undated"},
             {"source": "ad interests (Facebook)", "records": len(interests), "first": "undated", "last": "undated"},
             {"source": "advertisers holding a list", "records": lists["advertiser"].nunique(), "first": "undated",
              "last": "undated"}]
    return pd.DataFrame(rows)


def main():
    global IG, FB
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--instagram", required=True, help="Instagram export folder (JSON format)")
    ap.add_argument("--facebook", required=True, help="Facebook export folder (HTML format)")
    args = ap.parse_args()
    IG, FB = Path(args.instagram), Path(args.facebook)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    ads = parse_ads()
    act = parse_activity(set(ads["url"]))
    cats, interests, lists = parse_categories(), parse_interests(), parse_lists()
    for name, df in [("ads", ads), ("activity", act), ("categories", cats), ("interests", interests),
                     ("lists", lists)]:
        df.to_parquet(OUT / "data" / f"{name}.parquet", index=False)

    desc = describe(ads, act, cats, interests, lists)
    desc.to_csv(OUT / "tables" / "dataset_description.csv", index=False)
    print("Dataset description (Boston time)\n")
    print(desc.to_string(index=False))
    print(f"\nAds: {len(ads):,} impressions · {ads['url'].nunique()} unique ads · "
          f"{ads['advertiser'].nunique()} advertisers")
    print("Advertisers holding a list, by type:", lists.groupby("type")["advertiser"].nunique().to_dict())
    print(f"\nTables written to {OUT / 'data'}")


if __name__ == "__main__":
    main()
