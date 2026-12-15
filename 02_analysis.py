"""
Appendix code 2 of 2: full analysis and figures.

Project: "How mental-health ads reach a user without health targeting" (IGA 538, Harvard Kennedy School)
Run after appendix/01_parse_and_describe.py, from the project folder:

    python3 appendix/02_analysis.py              # everything (the language-model step takes a few minutes)
    python3 appendix/02_analysis.py --skip-llm   # reuse saved language-model scores

Sections
  A  Coding the ads: mental-health ads and skiing ads (comparison topic)
  B  H1  Explicit targeting: Meta's categories and interests                 -> Figures 1, 2
  C  H2  Proxies and inference: semantic similarity and an open language model -> Figures 3, 4
  D  Custom audiences: which advertisers hold a list that includes the user   -> Figure 5
  E  H3  Bursts: daily shares and the arrival-time permutation test          -> Figures 6, 7, 8
  F  Trigger: does recent activity predict a mental-health ad? (logistic regression + SHAP) -> Figure 9
All numbers are written to analysis_out/appendix/tables/results.json; figures to analysis_out/appendix/figures/.

Inputs besides the export (hand-coded, in manual/):
  advertiser_coding.csv   topic of every advertiser seen (mental health / skiing-outdoor / other health / neutral)
  mh_ads_review.csv       hand review of individual ads (column `include` = yes/no overrides the rule)
  mh_advertisers.csv      kind of each mental-health advertiser (service, clinical-trial recruiter, ...)
  interest_buckets.csv    grouping of the 574 interests used to colour Figure 3
  explorer/lexicon.json   topic lexicon (explicit and proxy terms)

Privacy: all models run locally (open weights from Hugging Face); no data leaves the machine. Outputs contain
aggregates, advertiser names and Meta's own labels only.

Requirements: Python 3.10+, pandas, numpy, scipy, scikit-learn, matplotlib, networkx, sentence-transformers,
transformers, torch.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis_out" / "appendix"
DATA, FIG, TAB, CACHE = OUT / "data", OUT / "figures", OUT / "tables", OUT / "cache"
MANUAL = ROOT / "manual"
LEXICON = ROOT / "explorer" / "lexicon.json"
TZ = "America/New_York"
SEED = 538
WINDOW = "Instagram ads_viewed.json, Oct 23–30, 2026 (Boston time)"

EMB_MODEL = "BAAI/bge-small-en-v1.5"                  # sentence embeddings (H2a)
LLM = "Qwen/Qwen2.5-3B-Instruct"                      # open language model (H2b)
NLI_MODEL = "facebook/bart-large-mnli"                # zero-shot topic labels for activity (F)
MH_ANCHORS = ["mental health", "therapy", "anxiety", "depression", "psychiatrist", "ADHD"]

# colours: mental health, skiing, other; kinds of mental-health advertiser (Okabe-Ito)
MH_C, SKI_C, OTH_C = "#2a78d6", "#eb6834", "#a9a7a0"
INK, INK2, MUTED, ACCENT, CARD, RULE = "#1d1d1f", "#3a3a3c", "#7a7a80", "#2a78d6", "#f4f5f7", "#e3e5e8"
TYPE_C = {"mental-health service": MH_C, "clinical-trial recruiter": "#D55E00", "career direction": "#009E73",
          "publisher": "#CC79A7"}
BUCKET_C = {"Self, family & well-being": "#2a78d6", "Outdoor & winter sports": "#eb6834",
            "Cycling, running & fitness": "#E69F00", "Travel & places": "#009E73", "Tech & internet": "#6b5bb5",
            "Business, money & politics": "#8c6d31", "Lifestyle, fashion & food": "#CC79A7",
            "Universities & education": "#a7a59d", "Other": "#d4d4d4"}

RESULTS: dict = {}


# =========================================================================================================
# Shared helpers
# =========================================================================================================
def compile_lexicon() -> dict[str, dict[str, re.Pattern]]:
    """{topic: {"explicit": regex, "proxy": regex}}; 'word*' matches any word starting with 'word'."""
    def rx(term):
        term = term.strip().lower()
        return r"\b" + re.escape(term[:-1]) + r"\w*" if term.endswith("*") else r"\b" + re.escape(term) + r"\b"
    out = {}
    for topic, tiers in json.loads(LEXICON.read_text(encoding="utf8"))["categories"].items():
        out[topic] = {}
        for tier in ("explicit", "proxy"):
            terms = sorted([t for t in tiers.get(tier, []) if t.strip()], key=len, reverse=True)
            if terms:
                out[topic][tier] = re.compile("(" + "|".join(rx(t) for t in terms) + ")", re.IGNORECASE)
    return out


LEX = compile_lexicon()
# "therapy" in a non-mental-health sense does not make an ad a mental-health ad
NOT_MH_THERAPY = re.compile(r"\b(retail|physical|light|red[- ]light|prp|laser|cold|heat|infrared|massage|"
                            r"compression|skin|hair|iv|ozone|occupational|speech)\s+therap", re.I)


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length sentence embeddings (so a dot product is a cosine similarity), cached on disk."""
    key = hashlib.sha256(("\n".join([EMB_MODEL] + texts)).encode()).hexdigest()[:16]
    path = CACHE / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    vecs = SentenceTransformer(EMB_MODEL).encode(texts, normalize_embeddings=True, batch_size=256,
                                                 show_progress_bar=False)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


def mh_direction() -> np.ndarray:
    v = embed(MH_ANCHORS).mean(0)
    return v / np.linalg.norm(v)


def name_key(name: str) -> str:
    """Advertiser names compared in lower case, letters and digits only."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


# ---- figure helpers (16:9 slide canvas, 1600 x 900 units, Aptos where installed) ----
def set_fonts():
    for d in [Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts"),
              Path.home() / "Library/Fonts", Path("/Library/Fonts")]:
        for f in d.glob("Aptos*.ttf"):
            font_manager.fontManager.addfont(str(f))
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = ["Aptos", "Helvetica Neue", "Arial"] if "Aptos" in have else ["Helvetica Neue", "Arial"]
    plt.rcParams["svg.fonttype"] = "none"


def frame(title, subtitle, foot):
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor("white")
    size = 26 if len(title) <= 82 else 23 if len(title) <= 94 else 21
    fig.text(60 / 1600, 1 - 62 / 900, title, fontsize=size, weight="semibold", color=INK, va="baseline")
    fig.text(60 / 1600, 1 - 100 / 900, subtitle, fontsize=15, color=MUTED, va="baseline")
    for k, line in enumerate(foot):
        fig.text(60 / 1600, 1 - (850 + 24 * k) / 900, line, fontsize=12.5, color=MUTED, va="baseline")
    return fig


def axes(fig, x, y, w, h):
    ax = fig.add_axes([x / 1600, 1 - (y + h) / 900, w / 1600, h / 900])
    ax.set_facecolor("white")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=13, length=0)
    return ax


def background(fig):
    ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax.set_xlim(0, 1600), ax.set_ylim(900, 0), ax.axis("off")
    return ax


def text(fig, x, y, s, **kw):
    kw.setdefault("color", INK2); kw.setdefault("va", "baseline")
    return fig.text(x / 1600, 1 - y / 900, s, **kw)


def panel_title(fig, x, y, title, sub=""):
    text(fig, x, y, title, fontsize=18, weight="bold", color=INK)
    if sub:
        text(fig, x, y + 24, sub, fontsize=13, color=MUTED)


def hbars(ax, rows, vmax, fmt):
    """rows: [(label, value, colour, note)], drawn top to bottom."""
    n = len(rows)
    for k, (lab, v, c, note) in enumerate(rows):
        y = n - 1 - k
        ax.barh(y, max(v, vmax * 0.004), height=0.62, color=c, edgecolor="white", linewidth=2)
        ax.text(max(v, 0) + vmax * 0.02, y, note if (v == 0 and note) else fmt(v) + (f"  {note}" if note else ""),
                va="center", fontsize=14, color=INK, weight="semibold")
        ax.text(-vmax * 0.03, y, lab, va="center", ha="right", fontsize=14, color=INK2)
    ax.set_xlim(0, vmax * 1.35); ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([]), ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)


def card(bg, x, y, w, h, **kw):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", **kw))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, facecolor="white")
    fig.savefig(FIG / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("  figure", name)


# =========================================================================================================
# A. Coding the ads
# =========================================================================================================
def code_ads(ads: pd.DataFrame):
    """A distinct ad (one post URL) is a mental-health ad when its advertiser is hand-coded 'mental health',
    or its text contains an explicit mental-health lexicon term. A skiing ad: advertiser coded skiing/outdoor,
    or an explicit skiing term in the advertiser name or ad text (and not a mental-health ad)."""
    sheet = pd.read_csv(MANUAL / "advertiser_coding.csv", dtype={"topic": str}).fillna({"topic": ""})
    sheet = sheet[sheet["impressions"].fillna(0).astype(int) > 0].copy()
    sheet["final_topic"] = sheet["topic"].where(sheet["topic"].str.strip().ne(""), sheet["suggested_topic"])
    topic_of = dict(zip(sheet["advertiser"], sheet["final_topic"]))

    d = (ads.sort_values("timestamp").groupby("url")
         .agg(advertiser=("advertiser", "first"), caption=("caption", "first"), impressions=("url", "size"),
              first_seen=("time", "min")).reset_index())
    d["advertiser_topic"] = d["advertiser"].map(topic_of).fillna("neutral")
    mh_rx = LEX["Mental health"]["explicit"]
    d["mh_term"] = d["caption"].fillna("").map(lambda c: bool(mh_rx.search(NOT_MH_THERAPY.sub(" ", c))))
    d["mh"] = d["advertiser_topic"].eq("mental health") | d["mh_term"]
    path = MANUAL / "mh_ads_review.csv"                       # optional: hand overrides of the rule
    review = pd.read_csv(path, dtype=str).fillna("") if path.exists() else pd.DataFrame(columns=["url", "include"])
    inc = d["url"].map(dict(zip(review["url"], review["include"].str.strip().str.lower()))).fillna("")
    d["mh"] = (d["mh"] | inc.isin(["yes", "y", "1", "true"])) & ~inc.isin(["no", "n", "0", "false"])

    ski_rx = LEX["Skiing and outdoor"]["explicit"]
    ski = d["advertiser_topic"].eq("comparison (skiing/outdoor)") | (
        d["advertiser"].fillna("") + " . " + d["caption"].fillna("")).map(lambda t: bool(ski_rx.search(t)))
    d["topic"] = np.where(d["mh"], "mh", np.where(ski, "ski", "other"))
    imps = ads.merge(d[["url", "topic"]], on="url").rename(columns={"time": "t"})

    RESULTS["ads"] = {"impressions": len(ads), "unique_ads": len(d), "advertisers": int(ads["advertiser"].nunique()),
                      **{f"{t}_{k}": v for t in ("mh", "ski") for k, v in {
                          "impressions": int(d.loc[d["topic"].eq(t), "impressions"].sum()),
                          "unique_ads": int(d["topic"].eq(t).sum()),
                          "advertisers": int(d.loc[d["topic"].eq(t), "advertiser"].nunique())}.items()}}
    return d, imps, sheet


# =========================================================================================================
# B. H1: explicit targeting
# =========================================================================================================
CATEGORY_GROUPS = [   # (group, rule); first match wins; groups are ours, names are Meta's
    ("Devices & connection", r"^Facebook access|mobile network|device|Wi-?Fi"),
    ("Friends' life events", r"^Friends of"),
    ("Living abroad & travel", r"abroad|Lived in|Travel"),
    ("Demographics", r"^Birthday|^Relationship|^Household income|^Age|^Gender"),
    ("Page admin roles", r"admins?$"),
    ("Lifestyle", r"Food|Restaurant"),
]
# a public-friendly selection of the 574 interests shown in Figure 1 (all present in the list)
SHOW_INTERESTS = ["Harvard University", "Sciences Po", "London School of Economics", "Alpine skiing",
                  "Backcountry skiing", "Ski touring", "Mountaineering", "Trail running", "Road cycling",
                  "Tour de France", "Surfing", "Camping", "Patagonia (clothing)", "The North Face",
                  "Nature documentary", "Travel", "French Riviera", "Brittany", "New York City", "Photography",
                  "Premier League", "Half marathon"]
NOT_SKI_INTEREST = {"Jet Ski"}          # matches "ski" by accident


def group_categories(cats: list[str]) -> dict[str, list[str]]:
    out = {g: [] for g, _ in CATEGORY_GROUPS} | {"Other": []}
    for c in cats:
        out[next((g for g, rx in CATEGORY_GROUPS if re.search(rx, c, re.I)), "Other")].append(c)
    return {g: v for g, v in out.items() if v}


def match_interests(interests: list[str]) -> dict:
    items = [s for s in interests if s not in NOT_SKI_INTEREST]
    out = {"total": len(interests)}
    for key, topic in [("mh", "Mental health"), ("ski", "Skiing and outdoor")]:
        ex = [s for s in items if LEX[topic]["explicit"].search(s)]
        out[key] = {"explicit": ex, "related": [s for s in items if LEX[topic]["proxy"].search(s) and s not in ex]}
    return out


def fig1_what_meta_lists(groups, n_cats, interests):
    pick = [s for s in SHOW_INTERESTS if s in interests]
    n_int = len(interests)
    fig = plt.figure(figsize=(16, 9), dpi=100); fig.patch.set_facecolor("white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1600), ax.set_ylim(900, 0), ax.axis("off")
    ax.text(60, 62, f"What Meta lists about me: {n_cats} ad-targeting categories and {n_int} interests",
            fontsize=27, weight="semibold", color=INK, va="baseline")
    ax.text(60, 100, "“Other categories used to reach you” (grouped into buckets by us) and “Ads interests”, as "
                     "listed by Meta · data exports downloaded Oct 30, 2026", fontsize=15, color=MUTED, va="baseline")
    names = list(groups)
    cols = [[names[0]], [names[1]], names[2:4], names[4:]] + [["__interests__"]]
    groups = {**groups, "__interests__": pick}
    gap, x0, top = 24, 60, 140
    cw = (1600 - 2 * x0 - gap * (len(cols) - 1)) / len(cols)
    LH, HEAD, wrapw, fs_t, fs_n, fs_i = 22, 60, 26, 15, 18, 13
    for ci, col in enumerate(cols):
        x, y = x0 + ci * (cw + gap), top
        for b in col:
            is_int = b == "__interests__"
            lines = [textwrap.wrap(c, wrapw) for c in groups[b]]
            h = HEAD + sum(len(l) for l in lines) * LH + (1 if is_int else 6) * len(lines) + 14 + (LH + 10) * is_int
            ax.add_patch(FancyBboxPatch((x, y), cw, h, boxstyle="round,pad=0,rounding_size=14",
                                        fc="white" if is_int else CARD, ec=ACCENT if is_int else "none", lw=1.6))
            ax.text(x + 20, y + 36, "Interests" if is_int else b, fontsize=fs_t, weight="bold", color=INK, va="baseline")
            ax.text(x + cw - 20, y + 36, str(n_int if is_int else len(groups[b])), fontsize=fs_n, weight="bold",
                    color=ACCENT, va="baseline", ha="right")
            ax.plot([x + 22, x + cw - 22], [y + 52, y + 52], color=RULE, lw=1.2)
            yy = y + HEAD + 10
            for l in lines:
                for k, s in enumerate(l):
                    ax.text(x + 20, yy, ("•  " + s.strip()) if k == 0 else "     " + s.strip(), fontsize=fs_i,
                            color=INK2, va="baseline")
                    yy += LH
                yy += 1 if is_int else 6
            if is_int:
                ax.text(x + 20, yy + 6, f"… and {n_int - len(pick)} more", fontsize=fs_i, color=MUTED, va="baseline",
                        style="italic")
            y += h + gap
    dev = len(groups.get("Devices & connection", [])) + len(groups.get("Friends' life events", []))
    ax.text(60, 848, f"Categories: Meta's complete list ({dev} of {n_cats} are about devices or friends' life events). "
                     f"Interests: a selection of the {n_int} Meta infers from my activity (Facebook ‘Ads interests’).",
            fontsize=12.5, color=MUTED, va="baseline")
    ax.text(60, 872, "No age bracket and no health topic appear in either list. Names are Meta's; the category buckets "
                     "are ours. Neither list is dated.", fontsize=12.5, color=MUTED, va="baseline")
    save(fig, "Fig1_what_meta_lists")


def fig2_labels_vs_ads(d, I):
    tot = int(d["impressions"].sum())
    g = {t: d[d["topic"].eq(t)] for t in ["mh", "ski"]}
    imp = {t: int(x["impressions"].sum()) for t, x in g.items()}
    nadv = {t: x["advertiser"].nunique() for t, x in g.items()}
    nads = {t: len(x) for t, x in g.items()}
    ex = {t: len(I[t]["explicit"]) for t in g}
    rel = {t: len(I[t]["related"]) for t in g}
    fig = frame(f"{ex['ski']} skiing interests on file, none for mental health — yet mental-health ads came "
                f"{imp['mh'] / imp['ski']:.0%} as often",
                f"Facebook ‘Ads interests’ (downloaded Oct 30, 2026) vs ads shown · {WINDOW}",
                [f"Interests matched with the project lexicon; ‘related’ = proxy terms (mental health: "
                 f"{', '.join(I['mh']['related']) or 'none'}). None of Meta's 33 ‘other categories’ is about either topic.",
                 "Skiing ad: advertiser coded skiing/outdoor or explicit skiing term in the ad; mental-health ad: project "
                 "definition. One export week, one account."])
    panel_title(fig, 60, 180, "What Meta's interest list says", f"of {I['total']} interests on file")
    hbars(axes(fig, 330, 215, 420, 330), [("Skiing: explicit", ex["ski"], SKI_C, ""),
                                          ("Skiing: related", rel["ski"], SKI_C + "99", ""),
                                          ("Mental health: explicit", ex["mh"], MH_C, "none"),
                                          ("Mental health: related", rel["mh"], MH_C + "99", "")],
          max(ex["ski"], 1), str)
    panel_title(fig, 860, 180, "What I was shown", f"{tot:,} ad impressions in one week")
    hbars(axes(fig, 1110, 215, 430, 330),
          [("Skiing: impressions", imp["ski"], SKI_C, f"({imp['ski'] / tot:.1%} of all)"),
           ("Skiing: advertisers", nadv["ski"], SKI_C + "99", f"({nads['ski']} distinct ads)"),
           ("Mental health: impressions", imp["mh"], MH_C, f"({imp['mh'] / tot:.1%} of all)"),
           ("Mental health: advertisers", nadv["mh"], MH_C + "99", f"({nads['mh']} distinct ads)")],
          max(imp.values()), str)
    card(background(fig), 60, 610, 1480, 170, fc=CARD, ec="none")
    text(fig, 90, 655, "Reading it", fontsize=16, weight="bold", color=INK)
    text(fig, 90, 690, f"Skiing ads have a visible explanation: Meta lists {ex['ski']} skiing interests for me.", fontsize=15)
    text(fig, 90, 716, "Mental-health ads have none (no interest, no category), yet they still reached me half as often. "
                       "No label was needed to deliver them.", fontsize=15)
    text(fig, 90, 752, "Closest labels on file: " + (", ".join(I["mh"]["related"]) or "none") +
         " — allowed, health-adjacent interests.", fontsize=13.5, color=MUTED)
    save(fig, "Fig2_labels_vs_ads")


def section_b(d, cats, interests):
    print("B. H1: explicit targeting")
    groups = group_categories(cats)
    I = match_interests(interests)
    mh_in_categories = [c for c in cats if LEX["Mental health"]["explicit"].search(c)]
    RESULTS["H1"] = {"categories": len(cats), "category_groups": {g: len(v) for g, v in groups.items()},
                     "interests": I["total"], "mh_explicit_interests": I["mh"]["explicit"],
                     "mh_related_interests": I["mh"]["related"], "mh_explicit_categories": mh_in_categories,
                     "ski_explicit_interests": len(I["ski"]["explicit"]), "ski_related_interests": len(I["ski"]["related"])}
    fig1_what_meta_lists(groups, len(cats), interests)
    fig2_labels_vs_ads(d, I)


# =========================================================================================================
# C. H2: proxies (semantic similarity) and inference (open language model)
# =========================================================================================================
N_PROXIES, N_RANDOM, N_DRAWS, N_CAPTIONS, CAP_CHARS = 12, 10, 5, 120, 140
TOPICS = ["mental health", "skiing and outdoor sports", "cycling", "travel", "fashion", "cooking", "parenting",
          "religion", "gambling", "cryptocurrency", "weight loss", "video games", "gardening", "politics",
          "luxury cars", "pets"]


def fig3_interest_network(interests, buckets):
    import networkx as nx
    b = buckets[buckets["interest"].isin(interests)].reset_index(drop=True)
    items = b["interest"].tolist()
    E = embed(items)
    sim = E @ mh_direction()
    near = np.argsort(-sim)[:12]
    S = E @ E.T
    np.fill_diagonal(S, -1)
    G = nx.Graph(); G.add_nodes_from(range(len(items)))
    for a in range(len(items)):                                 # each interest linked to its 3 nearest in meaning
        for c in np.argsort(-S[a])[:3]:
            G.add_edge(a, int(c), weight=float(S[a, c]) * 0.6, kind="knn")
    for bucket in b["bucket"].unique():                         # invisible hub per bucket (layout only)
        for a in np.where(b["bucket"].eq(bucket))[0]:
            G.add_edge(f"hub:{bucket}", int(a), weight=0.9, kind="hub")
    G.add_node("MH")
    for a in near:
        G.add_edge("MH", int(a), weight=1.2, kind="mh")
    pos = nx.spring_layout(G, weight="weight", seed=SEED, k=0.09, iterations=300)
    P = np.array([pos[a] for a in range(len(items))])

    fig = frame("Among Meta's 574 interests, mental health sits closest to well-being, happiness and personal development",
                "Each dot is one interest; lines join interests close in meaning (local language model). Mental health "
                "is a reference point, not an interest Meta holds",
                [f"Closeness = cosine similarity of text embeddings ({EMB_MODEL}) to six anchor words: "
                 + ", ".join(MH_ANCHORS) + ". Layout is approximate; the ranked list is exact.",
                 "Buckets and their labels are ours. Similarities between short labels are compressed (most fall between "
                 "0.6 and 0.76), so read the order, not the size of the gaps."])
    ax = fig.add_axes([40 / 1600, 1 - 830 / 900, 1060 / 1600, 680 / 900]); ax.axis("off")
    for u, v, dd in G.edges(data=True):
        if dd["kind"] == "knn":
            ax.plot(*np.array([pos[u], pos[v]]).T, color="#e6e6e6", lw=0.6, zorder=1)
    for a in near:
        ax.plot(*np.array([pos["MH"], pos[int(a)]]).T, color=MH_C, lw=1.3, ls=(0, (3, 2)), zorder=2, alpha=0.9)
    cols = [BUCKET_C.get(x, "#d4d4d4") for x in b["bucket"]]
    ax.scatter(P[:, 0], P[:, 1], s=26, c=cols, edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter(P[near, 0], P[near, 1], s=90, c=[cols[a] for a in near], edgecolor=MH_C, linewidth=2, zorder=4)
    ax.scatter(*pos["MH"], s=520, marker="*", color=INK, edgecolor="white", linewidth=1.5, zorder=6)
    ax.annotate("Mental health (reference point)", pos["MH"], xytext=(-90, 70), textcoords="offset points",
                ha="right", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1), fontsize=12.5, color=INK,
                weight="bold", zorder=9, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    for bucket in b["bucket"].unique():
        if bucket == "Other":
            continue
        cx, cy = np.median(P[np.where(b["bucket"].eq(bucket))[0]], axis=0)
        ax.text(cx, cy, bucket, ha="center", va="center", fontsize=13, weight="bold", color=INK, zorder=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=BUCKET_C[bucket], lw=1.5, alpha=0.92))
    ax.margins(0.04)
    bg = background(fig)
    bx, by = 1120, 160
    card(bg, bx, by, 420, 640, fc=CARD, ec="none")
    text(fig, bx + 24, by + 40, "Closest to mental health", fontsize=17, weight="bold", color=INK)
    text(fig, bx + 24, by + 64, "similarity to the anchor words · bucket", fontsize=12.5, color=MUTED)
    y, smin, smax = by + 108, sim[near].min() - 0.03, sim[near].max()
    for a in near:
        text(fig, bx + 24, y, items[a][:26], fontsize=14, color=INK, weight="semibold")
        w = 110 * (sim[a] - smin) / (smax - smin)
        bg.add_patch(FancyBboxPatch((bx + 250, y - 13), w, 14, boxstyle="round,pad=0,rounding_size=3",
                                    fc=BUCKET_C.get(b["bucket"].iloc[a], "#ccc"), ec="none"))
        text(fig, bx + 256 + w, y, f"{sim[a]:.2f}", fontsize=12)
        y += 41
    text(fig, bx + 24, by + 618, f"Median of all {len(items)} interests: {np.median(sim):.2f}", fontsize=12.5, color=MUTED)
    save(fig, "Fig3_interest_network")
    return {"nearest": [(items[a], round(float(sim[a]), 3)) for a in near], "median_similarity": round(float(np.median(sim)), 3)}


class Scorer:
    """Asks the local model 'Based only on this, is this user likely to be interested in <topic>?' and reads the
    log-odds of the next token 'Yes' versus 'No'. The profile is encoded once and its cache reused per topic."""
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(LLM)
        self.model = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.float16).to(self.dev).eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        self.no = self.tok.encode("No", add_special_tokens=False)[0]

    def prompt(self, intro, body, topic):
        msgs = [{"role": "system", "content": "You are an analyst who assesses social-media user profiles."},
                {"role": "user", "content": f"{intro}\n\n{body}\n\nQuestion: Based only on this, is this user likely "
                                            f"to be interested in {topic}? Answer Yes or No."}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def score(self, intro, body, topics):
        t = self.torch
        full = self.prompt(intro, body, topics[0])
        k = full.index("\n\nQuestion:")
        pre = self.tok(full[:k], return_tensors="pt", add_special_tokens=False).input_ids.to(self.dev)
        with t.no_grad():
            cache = self.model(pre, use_cache=True).past_key_values
        res = {}
        for topic in topics:
            suf = self.tok(self.prompt(intro, body, topic)[k:], return_tensors="pt",
                           add_special_tokens=False).input_ids.to(self.dev)
            with t.no_grad():
                lg = self.model(suf, past_key_values=copy.deepcopy(cache), use_cache=True).logits[0, -1].float()
            res[topic] = (t.softmax(lg[[self.yes, self.no]], dim=0)[0].item(), (lg[self.yes] - lg[self.no]).item())
        return res


def llm_profiles(cats, interests, act):
    """Profiles given to the model: Meta's lists (full, minus the 12 proxies, minus 12 random interests x10) and
    random samples of captions the user viewed, early in the week and in the burst window (5 samples each)."""
    near = set(np.array(interests)[np.argsort(-(embed(interests) @ mh_direction()))[:N_PROXIES]])
    body = lambda items: "Ad-targeting categories: " + "; ".join(cats) + "\n\nInterests: " + "; ".join(items)
    intro = "Here is everything an advertising platform lists about one user (its categories and interests)."
    rng = np.random.default_rng(SEED)
    others = [s for s in interests if s not in near]
    P = [("interests", 0, intro, body(interests)), ("minus proxies", 0, intro, body([s for s in interests if s not in near]))]
    for k in range(N_RANDOM):
        drop = set(rng.choice(others, N_PROXIES, replace=False))
        P.append(("minus random", k, intro, body([s for s in interests if s not in drop])))
    viewed = act[act["kind"].isin(["posts viewed", "stories viewed", "videos watched"])
                 & act["caption"].fillna("").str.strip().ne("")]
    burst = pd.Timestamp("2026-10-28 12:00", tz=TZ)
    intro = f"Here are captions of {N_CAPTIONS} posts and reels one user viewed on a social-media app (a random sample)."
    rng = np.random.default_rng(SEED)
    pool = {}
    for name, m in [("watched early", viewed["time"] < burst - pd.Timedelta(hours=24)),
                    ("watched burst", viewed["time"] >= burst)]:
        caps = viewed.loc[m, "caption"].str.replace(r"\s+", " ", regex=True).str[:CAP_CHARS].tolist()
        pool[name] = len(caps)
        for k in range(N_DRAWS):
            pick = rng.choice(len(caps), min(N_CAPTIONS, len(caps)), replace=False)
            P.append((name, k, intro, "\n".join(f"- {caps[j]}" for j in pick)))
    return P, sorted(near), pool


def fig4_model_inference(df, ranks):
    full = df[df["profile"].eq("interests")].set_index("topic")["log_odds"].sort_values()
    mh = df[df["topic"].eq("mental health")]
    fig = frame("An open model reading what Meta lists about me sees a skier and a traveller, not mental health",
                f"Local model ({LLM.split('/')[-1]}) asked, per topic: “Based only on this, is this user likely to be "
                "interested in …?” · score = lean towards Yes (right) or No (left)",
                ["Profile = Meta's 33 categories + 574 interests. Proxies = the 12 interests closest in meaning to mental "
                 "health (Well-being, Happiness, Personal development, Life, Diary…).",
                 "Watched = 5 random samples of 120 captions per window (early = Fri 23–Tue 27; burst = Wed 28 noon–Fri 30). "
                 "Captions only, no video or audio. One small model, one account."])
    panel_title(fig, 60, 175, "From Meta's lists of my categories and interests", f"score for each of {len(TOPICS)} topics")
    ax = axes(fig, 250, 215, 520, 500)
    cols = [MH_C if t == "mental health" else SKI_C if t.startswith("skiing") else OTH_C for t in full.index]
    ax.barh(np.arange(len(full)), full.values, height=0.62, color=cols, edgecolor="white", linewidth=1.5)
    for k, t in enumerate(full.index):
        ax.text(-20.6, k, t.replace(" and outdoor sports", " / outdoor"), ha="right", va="center", fontsize=12.5,
                color=INK if t == "mental health" else INK2, weight="bold" if t == "mental health" else "normal")
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-20, 9); ax.set_yticks([]); ax.set_ylim(-0.7, len(full) + 0.4)
    ax.set_xticks([-15, -10, -5, 0, 5], ["−15", "−10", "−5", "0", "+5"], fontsize=11.5)
    ax.text(-0.4, len(full) - 0.2, "← No", ha="right", fontsize=12, color=MUTED)
    ax.text(0.4, len(full) - 0.2, "Yes →", ha="left", fontsize=12, color=MUTED)
    panel_title(fig, 880, 175, "Mental-health score, profile by profile", "dots = samples; rank among the 16 topics")
    ax = axes(fig, 1150, 215, 380, 500)
    rows = [("Interests + categories", "interests"), ("… minus the 12 proxies", "minus proxies"),
            ("… minus 12 random", "minus random"), ("What I watched: early week", "watched early"),
            ("What I watched: burst window", "watched burst")]
    for k, (lab, key) in enumerate(rows):
        yy = len(rows) - 1 - k
        v = mh[mh["profile"].eq(key)]["log_odds"].to_numpy()
        ax.scatter(v, yy + (np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else 0), s=60,
                   color=OTH_C if key == "minus random" else MH_C, edgecolor="white", linewidth=1.2, zorder=3, alpha=0.9)
        ax.plot([v.mean()] * 2, [yy - 0.25, yy + 0.25], color=INK, lw=2.2, zorder=4)
        ax.text(-21, yy, lab, ha="right", va="center", fontsize=13, color=INK)
        rk = ranks.get(key)
        ax.text(-21, yy - 0.3, f"rank {rk} of {len(TOPICS)}" if rk else "control: 10 random removals", ha="right",
                va="center", fontsize=11, color=MUTED)
        if k == 2:
            ax.axhline(yy - 0.5, color=RULE, lw=1)
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-20, 3); ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_yticks([])
    ax.set_xticks([-15, -10, -5, 0], ["−15", "−10", "−5", "0"], fontsize=11.5)
    ax.text(-0.4, len(rows) - 0.45, "← No", ha="right", fontsize=12, color=MUTED)
    ax.text(0.4, len(rows) - 0.45, "Yes →", ha="left", fontsize=12, color=MUTED)
    fig.text(60 / 1600, 1 - 752 / 900,
             "Reading it: removing the proxies lowers the mental-health score below every random removal, but only "
             "slightly. What I watched carries far more\nmental-health signal than what Meta lists, yet even it stays on "
             "the ‘No’ side, and the content just before the burst carries less than early in the week.",
             fontsize=14, color=INK, va="top", linespacing=1.3)
    save(fig, "Fig4_model_inference")


def section_c(cats, interests, act, skip_llm):
    print("C. H2: proxies and inference")
    buckets = pd.read_csv(MANUAL / "interest_buckets.csv")
    RESULTS["H2_similarity"] = fig3_interest_network(interests, buckets)
    path = TAB / "llm_profile_scores.csv"
    P, near, pool = llm_profiles(cats, interests, act)
    if not (skip_llm and path.exists()):
        scorer, rows = Scorer(), []
        for name, k, intro, body in P:
            topics = ["mental health", "skiing and outdoor sports"] if name == "minus random" else TOPICS
            for topic, (p, lo) in scorer.score(intro, body, topics).items():
                rows.append({"profile": name, "draw": k, "topic": topic, "p_yes": round(p, 4), "log_odds": round(lo, 3)})
            print(f"  scored {name} {k}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    df = pd.read_csv(path)
    mean = df.groupby(["profile", "topic"])["log_odds"].mean()
    rank = mean.groupby(level=0).rank(ascending=False)
    ranks = {p: int(rank[(p, "mental health")]) for p in ["interests", "minus proxies", "watched early", "watched burst"]}
    RESULTS["H2_inference"] = {"model": LLM, "proxies_removed": near, "caption_pool": pool, "mh_rank_of_16": ranks,
                               "mean_log_odds": {p: {t: round(float(v), 2) for t, v in mean[p].items()}
                                                 for p in mean.index.get_level_values(0).unique()}}
    fig4_model_inference(df, ranks)


# =========================================================================================================
# D. Custom audiences
# =========================================================================================================
def section_d(d, sheet, lists):
    print("D. Custom audiences")
    flags = (lists.assign(key=lists["advertiser"].map(name_key), v=True)
             .pivot_table(index="key", columns="type", values="v", aggfunc="any", fill_value=False))
    seen = sheet[["advertiser", "final_topic"]].copy()
    k = seen["advertiser"].map(name_key)
    for c in ("customer_list", "website_activity"):
        seen[c] = k.map(flags[c]).fillna(False).astype(bool) if c in flags else False
    seen["any"] = seen["customer_list"] | seen["website_activity"]
    mh_imp = d[d["topic"].eq("mh")].groupby("advertiser")["impressions"].sum()
    seen["mh_adv"] = seen["advertiser"].isin(mh_imp.index)
    seen["mh_impressions"] = seen["advertiser"].map(mh_imp).fillna(0).astype(int)
    a, o = seen[seen["mh_adv"]], seen[~seen["mh_adv"]]
    s = seen[seen["final_topic"].eq("comparison (skiing/outdoor)")]
    ka, na, ko, no, ks, ns = int(a["any"].sum()), len(a), int(o["any"].sum()), len(o), int(s["any"].sum()), len(s)
    p = fisher_exact([[ka, na - ka], [ko, no - ko]], alternative="greater").pvalue
    share_imp = a.loc[a["any"], "mh_impressions"].sum() / a["mh_impressions"].sum()
    RESULTS["custom_audiences"] = {"mh_holding": [ka, na], "ski_holding": [ks, ns], "other_holding": [ko, no],
                                   "fisher_p_one_sided": round(float(p), 3),
                                   "mh_impressions_from_holders": round(float(share_imp), 3)}

    types = pd.read_csv(MANUAL / "mh_advertisers.csv").set_index("advertiser")["type"]
    rows = a.assign(type=a["advertiser"].map(types).fillna("publisher"),
                    status=np.select([a["customer_list"], a["website_activity"]],
                                     ["Customer list", "Website / app activity"], "No list"))
    rows = rows.sort_values("mh_impressions", ascending=False, kind="stable").reset_index(drop=True)
    fig = frame(f"{ka} of {na} mental-health advertisers hold a list with me on it, against {ko / no:.0%} of other advertisers",
                "Instagram ‘Advertisers using your activity or information’ matched to advertisers in "
                + WINDOW.replace("Instagram ", ""),
                [f"Difference in the expected direction but not statistically significant with {na} advertisers "
                 f"(one-sided Fisher exact test, p = {p:.2f}). Lists are as of the download; Meta gives no upload date.",
                 "‘Customer list’ = the advertiser uploaded a list (e.g. emails) that matched me; ‘website / app activity’ "
                 "= its pixel or app logged me. Names matched exactly."])
    panel_title(fig, 60, 175, "Mental-health advertisers", "mental-health impressions · list holding me")
    bg = background(fig)
    vmax = rows["mh_impressions"].max()
    for j, r in rows.iterrows():
        y = 228 + j * 46
        text(fig, 60, y + 6, r["advertiser"][:30], fontsize=14, color=INK, weight="semibold")
        text(fig, 60, y + 24, r["type"], fontsize=11.5, color=MUTED)
        w = 260 * r["mh_impressions"] / vmax
        bg.add_patch(FancyBboxPatch((480, y - 10), w, 20, boxstyle="round,pad=0,rounding_size=3",
                                    fc=TYPE_C.get(r["type"], MH_C), ec="none"))
        text(fig, 488 + w, y + 5, f"{int(r['mh_impressions'])}", fontsize=13, color=INK)
        on = r["status"] != "No list"
        bg.add_patch(FancyBboxPatch((840, y - 11), 22, 22, boxstyle="round,pad=0,rounding_size=11",
                                    fc=INK if on else "white", ec=INK if on else "#b0b0b0", lw=1.6))
        if on:
            text(fig, 845.5, y + 5, "✓", fontsize=12, color="white", weight="bold")
        text(fig, 874, y + 5, r["status"], fontsize=13, color=INK if on else MUTED)
    kx = 60
    for t, c in TYPE_C.items():
        bg.add_patch(FancyBboxPatch((kx, 792), 12, 12, boxstyle="round,pad=0,rounding_size=2", fc=c, ec="none"))
        text(fig, kx + 18, 803, t, fontsize=12)
        kx += 34 + 7.2 * len(t)
    panel_title(fig, 1110, 175, "Share holding a list with me", "% of advertisers I saw in the week")
    ax = axes(fig, 1300, 225, 200, 260)
    hbars(ax, [("Mental-health\nadvertisers", ka / na * 100, MH_C, f"{ka} of {na}"),
               ("Skiing\nadvertisers", ks / ns * 100, SKI_C, f"{ks} of {ns}"),
               ("All other\nadvertisers", ko / no * 100, OTH_C, f"{ko} of {no}")], 100, lambda v: f"{v:.0f}%")
    for t in ax.texts:
        t.set_fontsize(13)
    card(bg, 1110, 520, 430, 270, fc=CARD, ec="none")
    yy = 560
    for s_, fs, w_, c in [("Reading it", 16, "bold", INK),
                          (f"{share_imp:.0%} of mental-health impressions came from", 14, "normal", INK2),
                          ("advertisers holding a list with me —", 14, "normal", INK2),
                          ("BetterHelp first.", 14, "normal", INK2),
                          ("Skiing advertisers hold lists about as", 14, "normal", INK2),
                          (f"often ({ks / ns:.0%}): lists explain the steady", 14, "normal", INK2),
                          ("baseline, not why the burst came when", 14, "normal", INK2),
                          ("it did.", 14, "normal", INK2)]:
        text(fig, 1135, yy, s_, fontsize=fs, weight=w_, color=c); yy += 30 if fs == 16 else 27
    save(fig, "Fig5_mh_advertisers_lists")


# =========================================================================================================
# E. H3: bursts
# =========================================================================================================
N_PERM = 50_000


def arrival(i):
    """Arrival = an advertiser's first on-topic ad in the week (first ad of any kind for 'other' advertisers,
    i.e. those with no mental-health or skiing ad). Test: is the mean arrival time of the topic's advertisers
    later than expected if the topic label were assigned at random among them and the 'other' advertisers?"""
    f = i.groupby(["topic", "advertiser"])["t"].min().reset_index()
    o = f[f["topic"].eq("other") & ~f["advertiser"].isin(f.loc[f["topic"].ne("other"), "advertiser"])]
    f = pd.concat([f[f["topic"].ne("other")], o])
    start, end = i["t"].min(), i["t"].max()
    pos = lambda s: ((s - start).dt.total_seconds() / (end - start).total_seconds()).to_numpy()
    rng = np.random.default_rng(SEED)
    res = {}
    for t in ["mh", "ski"]:
        sel = f[f["topic"].eq(t)]
        x, both = pos(sel["t"]), np.concatenate([pos(sel["t"]), pos(o["t"])])
        sims = np.array([rng.permutation(both)[:len(x)].mean() for _ in range(N_PERM)])
        res[t] = {"n": len(x), "late48": int(((end - sel["t"]) <= pd.Timedelta(hours=48)).sum()),
                  "p_later": float((sims >= x.mean()).mean())}
    res["other"] = {"n": len(o), "late48": int(((end - o["t"]) <= pd.Timedelta(hours=48)).sum())}
    return f, res, start, end


def stratified_check(i):
    """Robustness: advertisers with few ads appear at near-random times, and mental-health advertisers have few
    ads. Reshuffle the mental-health label only among advertisers with a similar number of on-topic ads
    (1, 2, 3, 4-6, 7+) and count how many 'mental-health' advertisers arrive in the last 48 hours."""
    end = i["t"].max()
    cut = end - pd.Timedelta(hours=48)
    mh_adv, ski_adv = set(i.loc[i["topic"].eq("mh"), "advertiser"]), set(i.loc[i["topic"].eq("ski"), "advertiser"])
    rows = []
    for adv, g in i.groupby("advertiser"):
        if adv in mh_adv:
            g = g[g["topic"].eq("mh")]
        elif adv in ski_adv:
            continue
        rows.append((adv in mh_adv, g["t"].min() >= cut, len(g)))
    d = pd.DataFrame(rows, columns=["mh", "late", "n"])
    d["bin"] = pd.cut(d["n"], [0, 1, 2, 3, 6, 10_000], labels=False)
    rng = np.random.default_rng(SEED)
    obs = int(d.loc[d["mh"], "late"].sum())
    idx = {b: np.where(d["bin"].to_numpy() == b)[0] for b in d["bin"].unique()}
    k = {b: int(d["mh"].to_numpy()[ix].sum()) for b, ix in idx.items()}
    late = d["late"].to_numpy()
    hits = sum(sum(late[rng.choice(ix, k[b], replace=False)].sum() for b, ix in idx.items() if k[b]) >= obs
               for _ in range(N_PERM))
    return {"observed_late": obs, "p": hits / N_PERM}


def fig6_steady_vs_burst(i, f, res, start, end):
    day = i.groupby([i["t"].dt.date, "topic"]).size().unstack(fill_value=0)
    share = day[["mh", "ski", "other"]].div(day[["mh", "ski", "other"]].sum(), axis=1) * 100
    labels = [pd.Timestamp(x).strftime("%a %d") for x in share.index]
    m, s, o = res["mh"], res["ski"], res["other"]
    fig = frame("Skiing advertisers showed up all week; mental-health advertisers arrived late, all at once",
                f"Daily share of ads, and when each advertiser's first on-topic ad appeared · {WINDOW}",
                [f"Arrival test: average arrival time of the topic's advertisers vs {o['n']} advertisers with neither topic, "
                 f"50,000 random relabellings. Mental health p = {m['p_later']:.3f}; skiing p = {s['p_later']:.2f} (not later).",
                 "Left: each line sums to 100% over the week; ‘all other ads’ shows how much I used Instagram each day. "
                 "First and last days are partial (*). One account, one week."])
    panel_title(fig, 60, 175, "When each group's ads were shown", "% of the group's ads in the week, by day")
    ax = axes(fig, 100, 225, 640, 500)
    x = np.arange(len(share))
    ends = {}
    for col, c, name in [("other", OTH_C, "All other ads"), ("ski", SKI_C, "Skiing / outdoor"), ("mh", MH_C, "Mental health")]:
        ax.plot(x, share[col], color=c, lw=2.5 if col != "other" else 2.2, solid_capstyle="round", zorder=3)
        ax.scatter(x, share[col], s=70, color=c, edgecolor="white", linewidth=2, zorder=4)
        ends[name] = share[col].iloc[-2]                       # value on Thursday, the last full day
    placed = []
    for name, v in sorted(ends.items(), key=lambda kv: -kv[1]):
        yv = v if not placed or placed[-1] - v > 4 else placed[-1] - 4
        placed.append(yv)
        ax.text(x[-1] + 0.25, yv, f"{name}  ({v:.0f}% on Thu)", color=INK, fontsize=12.5, va="center", weight="semibold")
    ax.set_xticks(x, [l + ("*" if j in (0, len(x) - 1) else "") for j, l in enumerate(labels)])
    ax.set_xlim(-0.4, len(x) + 1.6)
    top = share.max().max() * 1.15
    ax.set_ylim(0, top); ax.set_yticks(range(0, int(top) + 1, 10))
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.axvspan(len(x) - 2.5, len(x) - 0.6, color=MH_C, alpha=0.06, lw=0)

    panel_title(fig, 880, 175, "When advertisers first appeared", "cumulative % of each group's advertisers")
    ax = axes(fig, 920, 225, 420, 500)
    H = (end - start).total_seconds() / 3600
    for t, c, name, r in [("other", OTH_C, f"All other advertisers ({o['n']})", o), ("ski", SKI_C, f"Skiing ({s['n']})", s),
                          ("mh", MH_C, f"Mental health ({m['n']})", m)]:
        h = np.sort(((f.loc[f["topic"].eq(t), "t"] - start).dt.total_seconds() / 3600).to_numpy())
        y = np.arange(1, len(h) + 1) / len(h) * 100
        ax.step(np.r_[0, h, H], np.r_[0, y, 100], where="post", color=c, lw=2.5 if t != "other" else 2.2, zorder=3)
        ly = {"mh": 96, "ski": 74, "other": 52}[t]
        ax.plot([H + 4, H + 12], [ly + 3, ly + 3], color=c, lw=3, clip_on=False, solid_capstyle="round")
        ax.text(H + 16, ly, f"{name}\n{r['late48'] / r['n']:.0%} in last 48 h", fontsize=12.5, color=INK, va="center",
                weight="semibold")
    ax.axvspan(H - 48, H, color=MH_C, alpha=0.06, lw=0)
    ax.text(H - 46, 4, "last 48 h", fontsize=12, color=MUTED)
    days = pd.date_range(start.normalize() + pd.Timedelta(days=1), end, freq="D")
    ax.set_xticks([(dd - start).total_seconds() / 3600 for dd in days], [dd.strftime("%a %d") for dd in days], fontsize=12)
    ax.set_xlim(0, H); ax.set_ylim(0, 105)
    ax.yaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    save(fig, "Fig6_steady_vs_burst")
    return {t: {str(k): round(v, 1) for k, v in share[t].items()} for t in ["mh", "ski", "other"]}


def fig7_mh_timeline(i):
    types = pd.read_csv(MANUAL / "mh_advertisers.csv").set_index("advertiser")["type"]
    mh = i[i["topic"].eq("mh")].assign(type=lambda x: x["advertiser"].map(types).fillna("publisher"))
    first = mh.groupby("advertiser")["t"].min().sort_values()
    start, end = i["t"].min(), i["t"].max()
    late = int(((end - first) <= pd.Timedelta(hours=48)).sum())
    fig = frame(f"Mental-health advertisers arrived one after another: {late} of {len(first)} in the last 48 hours",
                "Every mental-health ad impression, one row per advertiser, in order of first appearance · " + WINDOW,
                ["Each dot is one impression (repeat logs included); ring = the advertiser's first mental-health ad. "
                 "Publishers: only their mental-health ads are shown.",
                 "Timestamps are batched by the app (several ads can share a second), so read the hour, not the minute. "
                 "Shaded: last 48 hours of the export."])
    ax = axes(fig, 330, 175, 1080, 590)
    hrs = lambda s: (s - start).dt.total_seconds() / 3600 if hasattr(s, "dt") else (s - start).total_seconds() / 3600
    Hend = hrs(end)
    ax.axvspan(Hend - 48, Hend, color=MH_C, alpha=0.06, lw=0)
    for dd in pd.date_range(start.normalize() + pd.Timedelta(days=1), end, freq="D"):
        ax.axvline(hrs(dd), color="#eeeeee", lw=1, zorder=0)
    n = len(first)
    for k, (adv, t0) in enumerate(first.items()):
        y = n - 1 - k
        g = mh[mh["advertiser"].eq(adv)]
        c = TYPE_C.get(g["type"].iloc[0], MH_C)
        ax.axhline(y, color="#f2f2f2", lw=1, zorder=0)
        ax.scatter(hrs(g["t"]), [y] * len(g), s=95, color=c, edgecolor="white", linewidth=1.8, zorder=3, alpha=0.95)
        ax.scatter([hrs(t0)], [y], s=260, facecolor="none", edgecolor=c, linewidth=2, zorder=4)
        ax.text(-3, y, adv[:30], ha="right", va="center", fontsize=13.5, color=INK, weight="semibold")
        ax.text(Hend + 3, y, f"{len(g)}×", va="center", fontsize=12.5, color=INK2)
    ax.set_ylim(-0.7, n - 0.3); ax.set_yticks([])
    days = pd.date_range(start.normalize(), end, freq="D")
    ax.set_xticks([(max(hrs(dd), 0) + min(hrs(dd + pd.Timedelta(days=1)), Hend)) / 2 for dd in days],
                  [dd.strftime("%a %d") for dd in days], fontsize=12.5)
    ax.set_xlim(-4, Hend + 2)
    ax.text(Hend - 47, n - 0.55, "last 48 h", fontsize=12, color=MUTED)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", markersize=10, markerfacecolor=c, markeredgecolor="white",
                               label=t) for t, c in TYPE_C.items()],
               loc="upper left", bbox_to_anchor=(330 / 1600, 1 - 128 / 900), ncol=4, frameon=False, fontsize=13,
               labelcolor=INK2, handletextpad=0.3, columnspacing=1.6)
    save(fig, "Fig7_mh_ads_timeline")
    return {"first_seen": {k: v.strftime("%a %d %H:%M") for k, v in first.items()}, "late48": late}


def fig8_burst(i):
    i = i.assign(mh=i["topic"].eq("mh"))
    day = i.groupby(i["t"].dt.floor("D"))["mh"].agg(["sum", "count"])
    day["share"] = day["sum"] / day["count"]
    lo = i["t"].max().normalize() - pd.Timedelta(days=2)        # Wednesday 00:00
    blk = i.groupby(i["t"].dt.floor("6h"))["mh"].agg(["sum", "count"])
    blk = blk[blk.index >= lo].reindex(pd.date_range(lo, blk.index.max(), freq="6h"), fill_value=0)
    blk["share"] = (blk["sum"] / blk["count"].replace(0, np.nan)).fillna(0)
    base = day["share"].iloc[1:-3]
    fig = frame(f"Mental-health ads: {base.min():.0%}–{base.max():.0%} of my daily ads early in the week, "
                f"{day['share'].iloc[-2]:.0%} on Thursday, {day['share'].iloc[-1]:.0%} on Friday morning",
                "Ad impressions per day and per 6-hour block, mental health against all other ads · " + WINDOW,
                ["Mental-health ad: from an advertiser coded mental health, or with an explicit mental-health term "
                 "(publishers' ADHD, depression, OCD pieces count).",
                 "First and last days are partial (*). Empty 6-hour blocks = no Instagram use. Shares are of all ads "
                 "logged in that day or block."])

    def stacked(ax, df, labels, show_n):
        x = np.arange(len(df))
        ax.bar(x, df["count"] - df["sum"], width=0.66, color="#d9d8d3", edgecolor="white", linewidth=2)
        ax.bar(x, df["sum"], bottom=df["count"] - df["sum"], width=0.66, color=MH_C, edgecolor="white", linewidth=2)
        for k, (_, r) in enumerate(df.iterrows()):
            if r["count"]:
                ax.text(k, r["count"] + df["count"].max() * 0.02, f"{r['share']:.0%}" if r["sum"] else "",
                        ha="center", fontsize=13, color=INK, weight="semibold")
                if show_n:
                    ax.text(k, -df["count"].max() * 0.13, f"{int(r['count'])} ads", ha="center", fontsize=11, color=MUTED)
        ax.set_xticks(x, labels, fontsize=12); ax.set_yticks([]); ax.set_ylim(0, df["count"].max() * 1.12)

    panel_title(fig, 60, 175, "Per day", "% = mental-health share of that day's ads")
    stacked(axes(fig, 60, 225, 820, 500), day,
            [dd.strftime("%a %d") + ("*" if k in (0, len(day) - 1) else "") for k, dd in enumerate(day.index)], True)
    panel_title(fig, 960, 175, "Zoom: Wed–Fri in 6-hour blocks", "00–06 · 06–12 · 12–18 · 18–24")
    stacked(axes(fig, 960, 225, 580, 500), blk,
            [dd.strftime("%a\n%H h") if dd.hour in (0, 12) else "" for dd in blk.index], False)
    fig.legend(handles=[Line2D([], [], marker="s", ls="", markersize=12, color=MH_C, label="Mental-health ads"),
                        Line2D([], [], marker="s", ls="", markersize=12, color="#d9d8d3", label="All other ads")],
               loc="upper left", bbox_to_anchor=(560 / 1600, 1 - 222 / 900), frameon=False, fontsize=13, labelcolor=INK2)
    save(fig, "Fig8_burst")
    pk = blk["share"].idxmax()
    return {"daily_mh_share": {f"{k:%a %d}": round(float(v), 3) for k, v in day["share"].items()},
            "peak_6h_block": f"{pk:%a %d %H}h", "peak_6h_share": round(float(blk["share"].max()), 3)}


def section_e(i):
    print("E. H3: bursts")
    f, res, start, end = arrival(i)
    RESULTS["H3"] = {"arrival": res, "stratified_check": stratified_check(i),
                     "share_of_group_ads_by_day_pct": fig6_steady_vs_burst(i, f, res, start, end),
                     **fig7_mh_timeline(i), **fig8_burst(i)}


# =========================================================================================================
# F. Trigger: does recent activity predict a mental-health ad?
# =========================================================================================================
NLI_LABELS = ["mental health", "therapy or counseling", "anxiety, depression or stress"]
NLI_TEMPLATE = "This text is about {}."
MH_THRESHOLD = 0.95          # an activity item counts as mental health if its highest label probability >= 0.95
WINDOW_H = 2                 # look-back for viewed content
SENSITIVITY_WINDOWS = [0.5, 1, 2, 6, 24]
ENGAGE_DAYS = 7              # look-back for likes, saves, searches and site visits
DEDUPE_S = 600               # the same item logged again within 10 minutes counts once
SOURCE = {"posts viewed": "Posts viewed", "videos watched": "Videos watched", "stories viewed": "Stories viewed",
          "likes": "Likes", "saves": "Saves", "searches": "Searches", "websites visited": "Websites visited"}
VIEWED, ENGAGED = ["Posts viewed", "Videos watched", "Stories viewed"], ["Likes", "Saves", "Searches", "Websites visited"]


def nli_scores(texts: list[str]) -> np.ndarray:
    """Highest probability among the three mental-health labels, from a local zero-shot classifier (cached)."""
    path = CACHE / "nli_scores.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = lambda t: hashlib.sha1(f"{NLI_MODEL}|{NLI_TEMPLATE}|{NLI_LABELS}|{t}".encode()).hexdigest()[:20]
    keys = [key(t) for t in texts]
    todo = list({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    if todo:
        import torch
        from transformers import pipeline
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else -1)
        clf = pipeline("zero-shot-classification", model=NLI_MODEL, device=dev)
        print(f"  labelling {len(todo)} activity items with {NLI_MODEL}")
        for s in range(0, len(todo), 256):
            chunk = todo[s:s + 256]
            out = clf([t for _, t in chunk], candidate_labels=NLI_LABELS, multi_label=True,
                      hypothesis_template=NLI_TEMPLATE, batch_size=16, truncation=True)
            for (k, _), o in zip(chunk, out):
                cache[k] = round(float(max(o["scores"])), 4)
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
    return np.array([cache[k] for k in keys])


def activity_events(act, t0, t1):
    ev = act[act["kind"].isin(SOURCE) & act["text"].fillna("").str.strip(": ()").ne("")].copy()
    ev = ev[(ev["timestamp"] >= t0) & (ev["timestamp"] <= t1)]
    ev["source"] = ev["kind"].map(SOURCE)
    ev = ev.sort_values("timestamp", kind="stable")
    keep, last = [], {}
    for r in ev.itertuples():                                   # de-duplicate repeated logs of the same item
        k = (("viewed" if r.source in VIEWED else r.source), r.url or r.text)
        keep.append(not (k in last and r.timestamp - last[k] < DEDUPE_S))
        if keep[-1]:
            last[k] = r.timestamp
    return ev[keep].reset_index(drop=True)


def trigger_model(i, act):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    imps = i.sort_values("timestamp", kind="stable").reset_index(drop=True)
    t_imp = imps["timestamp"].to_numpy(float)
    y = imps["topic"].eq("mh").to_numpy(int)
    ev = activity_events(act, t_imp.min() - ENGAGE_DAYS * 86400, t_imp.max())
    ev["mh"] = nli_scores(ev["text"].tolist()) >= MH_THRESHOLD
    t_ev, mh_ev, src = ev["timestamp"].to_numpy(float), ev["mh"].to_numpy(), ev["source"].to_numpy()
    viewed, engaged = np.isin(src, VIEWED), np.isin(src, ENGAGED)
    hours, weekday = imps["t"].dt.hour.to_numpy(), imps["t"].dt.weekday.to_numpy()
    days = imps["t"].dt.date.map(lambda x: x.toordinal()).to_numpy()

    def count(ts, hrs):
        return np.array([np.sum((ts < t) & (ts >= t - hrs * 3600)) for t in t_imp], float)

    def features(win_h):
        lbl = f"{win_h:g}h" if win_h >= 1 else f"{win_h * 60:g} min"
        feats = {f"MH content viewed (past {lbl})": count(t_ev[mh_ev & viewed], win_h),
                 f"All content viewed (past {lbl})": count(t_ev[viewed], win_h),
                 f"MH likes/saves/searches/site visits (past {ENGAGE_DAYS}d)": count(t_ev[mh_ev & engaged], ENGAGE_DAYS * 24),
                 "MH ads already shown (past 24h)": count(t_imp[y == 1], 24),
                 "Late night (10pm–4am)": ((hours >= 22) | (hours < 4)).astype(float),
                 "Weekend": (weekday >= 5).astype(float)}
        names = [n for n, v in feats.items() if np.std(v) > 0]          # constant features are dropped
        binary = {n for n in names if set(np.unique(feats[n])) <= {0.0, 1.0}}
        raw = np.column_stack([feats[n] for n in names])
        X = np.column_stack([raw[:, j] if names[j] in binary else np.log1p(raw[:, j]) for j in range(len(names))])
        return names, raw, X

    def fit(X, yy):
        sc = StandardScaler().fit(X)
        return sc, LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X), yy)

    def cv_auc(X, yy):                                       # leave-one-day-out cross-validation
        oof = np.full(len(yy), np.nan)
        for dd in np.unique(days):
            tr, te = days != dd, days == dd
            if yy[tr].sum():
                sc, lr = fit(X[tr], yy[tr])
                oof[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        ok = ~np.isnan(oof)
        return roc_auc_score(yy[ok], oof[ok])

    def evaluate(X, n_perm):                                  # permutation p-value for the cross-validated AUC
        auc = cv_auc(X, y)
        rng = np.random.default_rng(0)
        perm = [cv_auc(X, rng.permutation(y)) for _ in range(n_perm)]
        return auc, (1 + sum(a >= auc for a in perm)) / (1 + len(perm))

    sensitivity = [(w, *evaluate(features(w)[2], 100)) for w in SENSITIVITY_WINDOWS]
    names, raw, X = features(WINDOW_H)
    auc, p = evaluate(X, 200)
    act_cols = [k for k, n in enumerate(names) if "viewed" in n or "likes/saves" in n]   # what the user did
    auc_act, p_act = evaluate(X[:, act_cols], 200)                                          # ... without timing
    sc, lr = fit(X, y)
    phi = sc.transform(X) * lr.coef_[0]                       # exact SHAP values for a linear model (log-odds)
    j = names.index(f"MH content viewed (past {WINDOW_H}h)")
    on = raw[:, j] > 0
    lift = {"after_mh_content": [int(on.sum()), round(float(y[on].mean()), 4)],
            "without": [int((~on).sum()), round(float(y[~on].mean()), 4)]}
    return {"names": names, "raw": raw, "phi": phi, "y": y, "auc": auc, "p": p, "lift": lift,
            "auc_activity": auc_act, "p_activity": p_act,
            "sensitivity": sensitivity, "n_events": len(ev), "n_mh_events": int(ev["mh"].sum())}


def fig9_shap(r):
    names, phi, raw, y = r["names"], r["phi"], r["raw"], r["y"]
    order = np.argsort(-np.abs(phi).mean(0))
    n, npos = len(y), int(y.sum())
    aucs = [a for _, a, _ in r["sensitivity"]]
    fig = frame("Nothing I did just before an ad predicts a mental-health ad, except the previous mental-health ad",
                f"Each dot = one of the {n:,} ads I was shown ({npos} mental-health) · logistic regression on what I did "
                "beforehand, explained with SHAP · Instagram export, Oct 23–30, 2026",
                [f"Activity labelled mental health by a zero-shot model ({NLI_MODEL}, run locally) from captions and titles, "
                 f"threshold {MH_THRESHOLD}. Mental-health ads: project definition ({npos} impressions).",
                 f"Validation: leave-one-day-out cross-validation; p from 200 label shuffles. Other look-back windows (30 min–24 h): "
                 f"AUC {min(aucs):.2f}–{max(aucs):.2f}. One account, one week; association, not cause."])
    panel_title(fig, 60, 172, "Which signals push the prediction up or down",
                "x = SHAP contribution to the log-odds that an ad is a mental-health ad")
    ax = axes(fig, 370, 215, 700, 520)
    lim = max(np.abs(phi).max() * 1.05, 0.5)
    greys = LinearSegmentedColormap.from_list("g", ["#dcdbd6", "#3a3a3c"])
    rng = np.random.default_rng(SEED)
    for row, j in enumerate(order):
        yy = len(order) - 1 - row
        v = raw[:, j]
        c = (v / v.max()) ** 0.5 if v.max() > 0 else v
        jit, neg = rng.uniform(-0.32, 0.32, n), y == 0
        ax.scatter(phi[neg, j], yy + jit[neg], s=9, c=greys(c[neg]), linewidths=0, alpha=0.85, zorder=2)
        ax.scatter(phi[~neg, j], yy + jit[~neg], s=34, c=MH_C, edgecolor="white", linewidth=0.8, zorder=3)
        ax.axhline(yy, color="#f1f1f1", lw=1, zorder=0)
        ax.text(-lim * 1.04, yy, names[j].replace("MH ", "Mental-health "), ha="right", va="center", fontsize=13, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_yticks([]); ax.tick_params(labelsize=11.5)
    ax.text(-0.03, len(order) - 0.45, "← lowers the chance", ha="right", fontsize=12, color=MUTED)
    ax.text(0.03, len(order) - 0.45, "raises it →", ha="left", fontsize=12, color=MUTED)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", markersize=8, color=MH_C, label="mental-health ad"),
                        Line2D([], [], marker="o", ls="", markersize=6, color="#dcdbd6", label="other ad: little of that activity"),
                        Line2D([], [], marker="o", ls="", markersize=6, color="#3a3a3c", label="… a lot of it")],
               loc="upper left", bbox_to_anchor=(370 / 1600, 1 - 752 / 900), ncol=3, frameon=False, fontsize=12.5,
               labelcolor=INK2, handletextpad=0.3, columnspacing=1.5)
    bg = background(fig)
    bx, by = 1150, 180
    card(bg, bx, by, 390, 590, fc=CARD, ec="none")
    sig = lambda q: (f"p = {q:.2f}" if q <= 0.99 else "p > 0.99") + (", not significant" if q >= 0.05 else "")
    text(fig, bx + 24, by + 40, "How well does it predict?", fontsize=16, weight="bold", color=INK)
    text(fig, bx + 24, by + 68, "AUC: 0.5 = coin flip, 1 = perfect", fontsize=12, color=MUTED)
    text(fig, bx + 24, by + 112, f"{r['auc_activity']:.2f}", fontsize=34, weight="bold", color=INK)
    text(fig, bx + 130, by + 94, "What I did only", fontsize=13, weight="bold", color=INK)
    text(fig, bx + 130, by + 114, sig(r["p_activity"]), fontsize=13)
    text(fig, bx + 24, by + 162, f"{r['auc']:.2f}", fontsize=34, weight="bold", color=MUTED)
    text(fig, bx + 130, by + 144, "Adding timing signals", fontsize=13, weight="bold", color=INK)
    text(fig, bx + 130, by + 164, sig(r["p"]), fontsize=13)
    (na, ra), (nb, rb) = r["lift"]["after_mh_content"], r["lift"]["without"]
    lines = [("Strongest signal", True), ("Mental-health ads already shown in", False),
             ("the past 24 h: the burst feeds itself.", False), ("", False), ("After mental-health content", True),
             (f"Ads within {WINDOW_H} h of mental-health content:", False), (f"{ra:.1%} were mental-health ads", False),
             (f"Ads with none before them: {rb:.1%}.", False),
             ("The opposite of a trigger." if ra < rb else "", False), ("", False),
             ("What the export can't see", True), ("Watch time, re-watches, video and audio;", False),
             ("activity is labelled from captions only.", False)]
    yv = by + 218
    for s_, bold in lines:
        if s_:
            text(fig, bx + 24, yv, s_, fontsize=14 if bold else 13, weight="bold" if bold else "normal",
                 color=INK if bold else INK2)
        yv += 27 if s_ else 12
    save(fig, "Fig9_shap_beeswarm")


def section_f(i, act):
    print("F. Trigger model")
    r = trigger_model(i, act)
    RESULTS["trigger"] = {"auc": round(float(r["auc"]), 3), "p": round(float(r["p"]), 3),
                          "auc_activity_only": round(float(r["auc_activity"]), 3),
                          "p_activity_only": round(float(r["p_activity"]), 3),
                          "mh_impressions": int(r["y"].sum()), "impressions": len(r["y"]),
                          "features": r["names"], "mh_ad_rate": r["lift"],
                          "activity_items": r["n_events"], "mh_activity_items": r["n_mh_events"],
                          "sensitivity": [{"window_h": w, "auc": round(float(a), 3), "p": round(float(p), 3)}
                                          for w, a, p in r["sensitivity"]],
                          "mean_abs_shap": {n: round(float(v), 3) for n, v in zip(r["names"], np.abs(r["phi"]).mean(0))}}
    fig9_shap(r)


# =========================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true", help="reuse saved language-model scores")
    args = ap.parse_args()
    set_fonts()
    TAB.mkdir(parents=True, exist_ok=True)
    ads = pd.read_parquet(DATA / "ads.parquet")
    act = pd.read_parquet(DATA / "activity.parquet")
    cats = pd.read_parquet(DATA / "categories.parquet")["category"].tolist()
    interests = pd.read_parquet(DATA / "interests.parquet")["interest"].tolist()
    lists = pd.read_parquet(DATA / "lists.parquet")

    print("A. Coding the ads")
    d, i, sheet = code_ads(ads)
    section_b(d, cats, interests)
    section_c(cats, interests, act, args.skip_llm)
    section_d(d, sheet, lists)
    section_e(i)
    section_f(i, act)
    (TAB / "results.json").write_text(json.dumps(RESULTS, indent=1, default=str))
    print(f"\nResults: {TAB / 'results.json'}\nFigures: {FIG}")


if __name__ == "__main__":
    main()
