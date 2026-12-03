import time
from typing import Optional, Dict, Any, List

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

WORKS_URL = "https://api.openalex.org/works"
SOURCES_URL = "https://api.openalex.org/sources"
SUBFIELDS_URL = "https://api.openalex.org/subfields"
TOPICS_URL = "https://api.openalex.org/topics"
PUBLISHERS_URL = "https://api.openalex.org/publishers"

if "user_credits" not in st.session_state:
    st.session_state["user_credits"] = 0



def render_color_scale_controls(
    series: pd.Series,
    key_prefix: str,
    midpoint: float | None = None,
    default_mode: str = "Percentile clipping",
) -> dict:
    """UI + Plotly kwargs for outlier-resistant color scaling (ported from LucKeyWordsStudio)."""
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {}

    c1, c2, c3 = st.columns([2, 1, 1])
    mode = c1.radio(
        "Color scaling",
        ["Auto", "Percentile clipping", "Manual clipping"],
        index=["Auto", "Percentile clipping", "Manual clipping"].index(default_mode),
        horizontal=True,
        key=f"{key_prefix}_cmode",
        help="Clips only the color bar so extreme outliers don't wash out the rest of the treemap.",
    )

    cmin, cmax = None, None
    if mode == "Percentile clipping":
        p_lo = c2.number_input("Lower %", 0.0, 49.9, 5.0, 1.0, key=f"{key_prefix}_plo")
        p_hi = c3.number_input("Upper %", 50.1, 100.0, 95.0, 1.0, key=f"{key_prefix}_phi")
        cmin, cmax = float(np.percentile(vals, p_lo)), float(np.percentile(vals, p_hi))
    elif mode == "Manual clipping":
        d_min, d_max = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        cmin = c2.number_input("Min color", value=d_min, format="%.3f", key=f"{key_prefix}_cmin")
        cmax = c3.number_input("Max color", value=d_max, format="%.3f", key=f"{key_prefix}_cmax")

    kwargs: dict = {}
    if cmin is not None and cmax is not None and cmin < cmax:
        kwargs["range_color"] = [cmin, cmax]
        eff_min, eff_max = cmin, cmax
    else:
        eff_min, eff_max = float(np.min(vals)), float(np.max(vals))

    if midpoint is not None and eff_min < midpoint < eff_max:
        kwargs["color_continuous_midpoint"] = float(midpoint)
    return kwargs



def attach_taxonomy_hierarchy(agg_df: pd.DataFrame, group_label: str, topics_tax_df: pd.DataFrame) -> pd.DataFrame:
    """Attach Domain / Field / Subfield parent columns onto agg_df when grouping by taxonomy."""
    out = agg_df.copy()
    if topics_tax_df is None or topics_tax_df.empty:
        return out

    if group_label == "PrimaryTopic":
        m = topics_tax_df[["topic_id", "subfield", "field", "domain"]].drop_duplicates("topic_id")
        out = out.merge(m, left_on="GroupID", right_on="topic_id", how="left")
        out.rename(columns={"subfield": "Subfield", "field": "Field", "domain": "Domain"}, inplace=True)
    elif group_label == "Subfield":
        m = topics_tax_df[["subfield_id", "field", "domain"]].drop_duplicates("subfield_id")
        out = out.merge(m, left_on="GroupID", right_on="subfield_id", how="left")
        out.rename(columns={"field": "Field", "domain": "Domain"}, inplace=True)
    elif group_label == "Field":
        m = topics_tax_df[["field_id", "domain"]].drop_duplicates("field_id")
        out = out.merge(m, left_on="GroupID", right_on="field_id", how="left")
        out.rename(columns={"domain": "Domain"}, inplace=True)

    for col in ["Domain", "Field", "Subfield"]:
        if col in out.columns:
            out[col] = out[col].fillna("Other / Unmapped")
    return out


def get_treemap_path_options(df: pd.DataFrame, active_group: str) -> Dict[str, List[str]]:
    """Return available multi-level treemap hierarchy paths based on active grouping."""
    opts: Dict[str, List[str]] = {f"Flat ({active_group} only)": ["Group"]}
    if active_group == "PrimaryTopic" and "Subfield" in df.columns:
        opts["Subfield → PrimaryTopic"] = ["Subfield", "Group"]
        if "Field" in df.columns:
            opts["Field → Subfield → PrimaryTopic"] = ["Field", "Subfield", "Group"]
        if "Domain" in df.columns:
            opts["Domain → Field → Subfield → PrimaryTopic"] = ["Domain", "Field", "Subfield", "Group"]
    elif active_group == "Subfield" and "Field" in df.columns:
        opts["Field → Subfield"] = ["Field", "Group"]
        if "Domain" in df.columns:
            opts["Domain → Field → Subfield"] = ["Domain", "Field", "Group"]
    elif active_group == "Field" and "Domain" in df.columns:
        opts["Domain → Field"] = ["Domain", "Group"]
    return opts




@st.cache_data(
    show_spinner="Loading taxonomy...",
    ttl=86400,
)
def fetch_all_topics_taxonomy(
    api_key: str = "",
    mailto: str = "",
) -> pd.DataFrame:
    session = requests.Session()
    email = mailto or "app@example.com"
    headers = {
        "User-Agent": f"OpenAlexAgg ({email})"
    }
    rows: List[Dict[str, Any]] = []
    page = 1
    per_page = 200
    try:
        while True:
            params: Dict[str, Any] = {
                "page": page,
                "per_page": per_page,
                "select": (
                    "id,display_name,"
                    "subfield,field,domain"
                ),
            }
            if api_key:
                params["api_key"] = api_key
            if mailto:
                params["mailto"] = mailto

            r = session.get(
                TOPICS_URL,
                params=params,
                headers=headers,
                timeout=60,
            )
            r.raise_for_status()
            results = r.json().get(
                "results", []
            )
            if not results:
                break

            for t in results:
                sf = t.get("subfield") or {}
                fl = t.get("field") or {}
                dm = t.get("domain") or {}
                rows.append({
                    "topic_id": source_id_short(
                        t.get("id") or ""
                    ),
                    "topic": (
                        t.get("display_name") or ""
                    ),
                    "subfield_id": source_id_short(
                        sf.get("id") or ""
                    ),
                    "subfield": (
                        sf.get("display_name") or ""
                    ),
                    "field_id": source_id_short(
                        fl.get("id") or ""
                    ),
                    "field": (
                        fl.get("display_name") or ""
                    ),
                    "domain_id": source_id_short(
                        dm.get("id") or ""
                    ),
                    "domain": (
                        dm.get("display_name") or ""
                    ),
                })

            if len(results) < per_page:
                break
            page += 1
            time.sleep(0.1)
    except Exception as e:
        st.sidebar.warning(
            f"Taxonomy unavailable: {e}"
        )
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["subfield_label"] = df.apply(
            lambda r: (
                f"{r['subfield']} — "
                f"{r['field']} / {r['domain']}"
            ),
            axis=1,
        )
    return df



def search_topics(
    query: str,
    api_key: str = "",
    mailto: str = "",
    max_results: int = 15,
) -> List[Dict[str, Any]]:
    if not query.strip():
        return []
    params: Dict[str, Any] = {
        "search": query.strip(),
        "per_page": max_results,
    }
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto
    try:
        r = requests.get(
            TOPICS_URL,
            params=params,
            timeout=30,
        )
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return []



def build_base_filters(
    source_ids: Optional[List[str]] = None,
    domain_ids: Optional[List[str]] = None,
    field_ids: Optional[List[str]] = None,
    subfield_ids: Optional[List[str]] = None,
    primary_topic_ids: Optional[List[str]] = None,
    work_types: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
    corresponding_only: bool = False,
    publisher_ids: Optional[List[str]] = None,
    require_abstract: bool = False,
    require_doi: bool = False,
    strict_primary_taxonomy: bool = True,
) -> List[str]:
    filters: List[str] = []
    if require_doi:
        filters.append("has_doi:true")
    if require_abstract:
        filters.append("has_abstract:true")
    if source_ids:
        filters.append(f"primary_location.source.id:{'|'.join(source_ids)}")
    if work_types:
        filters.append(f"type:{'|'.join(work_types)}")
    if countries:
        filters.append(f"authorships.institutions.country_code:{'|'.join(countries)}")
        if corresponding_only:
            filters.append("authorships.is_corresponding:true")
    if publisher_ids:
        filters.append(f"primary_location.source.host_organization_lineage:{'|'.join(publisher_ids)}")

    tax_prefix = "primary_topic" if strict_primary_taxonomy else "topics"
    if domain_ids:
        filters.append(f"{tax_prefix}.domain.id:{'|'.join(domain_ids)}")
    if field_ids:
        filters.append(f"{tax_prefix}.field.id:{'|'.join(field_ids)}")
    if subfield_ids:
        filters.append(f"{tax_prefix}.subfield.id:{'|'.join(subfield_ids)}")
    if primary_topic_ids:
        filters.append(f"primary_topic.id:{'|'.join(primary_topic_ids)}")
    return filters


def find_sources_by_name(journal_query: str, api_key: str = "", mailto: str = "", max_results: int = 25) -> List[Dict[str, Any]]:
    if not journal_query.strip():
        return []
    params: Dict[str, Any] = {
        "search": journal_query.strip(),
        "per_page": min(max_results, 200),
        "select": "id,display_name,host_organization_name,issn_l,type,works_count",
    }
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto
    r = requests.get(SOURCES_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.json().get("results", [])


@st.cache_data(show_spinner=False, ttl=3600)
def find_publishers_by_name(q: str, api_key: str = "", mailto: str = "", per_page: int = 15) -> List[Dict[str, Any]]:
    q = (q or "").strip()
    if not q:
        return []
    params: Dict[str, Any] = {"search": q, "per_page": per_page, "select": "id,display_name,works_count"}
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto
    r = requests.get(PUBLISHERS_URL, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("results", []) or []


def source_id_short(openalex_id_url: str) -> str:
    return openalex_id_url.rsplit("/", 1)[-1] if openalex_id_url else ""

### Add institutes too????
GROUP_BY_FIELD_MAP = {
    "PrimaryTopic": "primary_topic.id",
    "Subfield": "primary_topic.subfield.id",
    "Field": "primary_topic.field.id",
    "Domain": "primary_topic.domain.id",
    "JournalOrVenue": "primary_location.source.id",
    "Publisher": "primary_location.source.publisher_lineage",
}




def fetch_aggregated_portfolio(
    group_label: str,
    year_from: int,
    year_to: int,
    keyword_query: str,
    api_key: str,
    mailto: str,
    sleep_s: float,
    include_fwci: bool = True,
    source_ids: Optional[List[str]] = None,
    publisher_ids: Optional[List[str]] = None,
    domain_ids: Optional[List[str]] = None,
    field_ids: Optional[List[str]] = None,
    subfield_ids: Optional[List[str]] = None,
    primary_topic_ids: Optional[List[str]] = None,
    work_types: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
    corresponding_only: bool = False,
    require_abstract: bool = False,
    require_doi: bool = False,
    include_xpac: bool = True,
    strict_primary_taxonomy: bool = True,
    progress_cb=None,
    status_cb=None,
) -> pd.DataFrame:
    session = requests.Session()
    headers = {"User-Agent": "streamlit-openalex-aggregate/v1"}
    gb_field = GROUP_BY_FIELD_MAP[group_label]

    base_filters = build_base_filters(
        source_ids=source_ids,
        domain_ids=domain_ids,
        field_ids=field_ids,
        subfield_ids=subfield_ids,
        primary_topic_ids=primary_topic_ids,
        work_types=work_types,
        countries=countries,
        corresponding_only=corresponding_only,
        publisher_ids=publisher_ids,
        require_abstract=require_abstract,
        require_doi=require_doi,
        strict_primary_taxonomy=strict_primary_taxonomy
    )

    years = list(range(int(year_from), int(year_to) + 1))
    total_steps = len(years) * (2 if include_fwci else 1)
    step = 0
    records: Dict[tuple, Dict[str, Any]] = {}

    def _run_group_query(yr: int, sort_param: str) -> List[Dict[str, Any]]:
        yr_filters = base_filters + [f"publication_year:{yr}"]
        params: Dict[str, Any] = {
            "filter": ",".join(yr_filters),
            "group_by": gb_field,
            "sort": sort_param,
            "per_page": 200,
        }
        if include_xpac:
            params["include_xpac"] = "true"
        if keyword_query.strip():
            params["search"] = keyword_query.strip()
        if api_key:
            params["api_key"] = api_key
        if mailto:
            params["mailto"] = mailto

        r = session.get(WORKS_URL, params=params, headers=headers, timeout=60)
        try:
            st.session_state["user_credits"] += int(r.headers.get("X-RateLimit-Credits-Used", 0))
        except Exception:
            pass
        r.raise_for_status()
        return r.json().get("group_by", [])

    for yr in years:
        if status_cb:
            status_cb(f"Fetching {group_label} counts & citations for {yr}…")
        cit_groups = _run_group_query(yr, "cited_by_count.sum:desc")
        step += 1
        if progress_cb:
            progress_cb(step / total_steps)
        time.sleep(sleep_s)

        for g in cit_groups:
            key_id = source_id_short(g.get("key") or "")
            name = (g.get("key_display_name") or "").strip()
            if not key_id or not name or name.lower() == "unknown":
                continue
            cnt = int(g.get("count", 0))
            cit_sum = float(g.get("sum_cited_by_count", 0.0))
            records[(key_id, yr)] = {
                "GroupID": key_id,
                "Group": name,
                "PublicationYear": yr,
                "Papers": cnt,
                "CitationsSum": cit_sum,
                "MeanCitations": (cit_sum / cnt) if cnt > 0 else 0.0,
                "MeanFWCI": np.nan,
            }

        if include_fwci:
            if status_cb:
                status_cb(f"Fetching {group_label} mean FWCI for {yr}…")
            fwci_groups = _run_group_query(yr, "fwci.mean:desc")
            step += 1
            if progress_cb:
                progress_cb(step / total_steps)
            time.sleep(sleep_s)

            for g in fwci_groups:
                key_id = source_id_short(g.get("key") or "")
                name = (g.get("key_display_name") or "").strip()
                if not key_id or not name or name.lower() == "unknown":
                    continue
                cnt = int(g.get("count", 0))
                m_fwci = g.get("mean_fwci")
                if (key_id, yr) not in records:
                    records[(key_id, yr)] = {
                        "GroupID": key_id,
                        "Group": name,
                        "PublicationYear": yr,
                        "Papers": cnt,
                        "CitationsSum": np.nan,
                        "MeanCitations": np.nan,
                        "MeanFWCI": float(m_fwci) if m_fwci is not None else np.nan,
                    }
                else:
                    records[(key_id, yr)]["MeanFWCI"] = float(m_fwci) if m_fwci is not None else np.nan

    return pd.DataFrame(list(records.values()))

def compute_agg_growth_table(
    agg_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    smoothing: float = 1.0,
    min_total: int = 10,
) -> pd.DataFrame:
    if agg_df is None or agg_df.empty:
        return pd.DataFrame()

    y0, y1 = int(start_year), int(end_year)
    years = list(range(y0, y1 + 1)) if y1 >= y0 else [y0]
    span = max(y1 - y0, 1)

    d = agg_df[agg_df["PublicationYear"].isin(years)].copy()
    if d.empty:
        return pd.DataFrame()

    piv = d.pivot_table(index="Group", columns="PublicationYear", values="Papers", aggfunc="sum", fill_value=0)
    piv = piv.reindex(columns=years, fill_value=0)

    n_total = piv.sum(axis=1)
    piv = piv[n_total >= int(min_total)]
    if piv.empty:
        return pd.DataFrame()

    n_total = piv.sum(axis=1)
    n_start = piv[y0]
    n_end = piv[y1]
    delta = n_end - n_start
    cagr = ((n_end + float(smoothing)) / (n_start + float(smoothing))) ** (1.0 / span) - 1.0

    if len(years) >= 2:
        x = np.arange(len(years), dtype=float)
        x_diff = x - x.mean()
        y_vals = piv.values.astype(float)
        y_diff = y_vals - y_vals.mean(axis=1, keepdims=True)
        slopes = (x_diff * y_diff).sum(axis=1) / (x_diff ** 2).sum()
    else:
        slopes = np.zeros(len(piv))

    out = pd.DataFrame({
        "Group": piv.index,
        "N_total": n_total.astype(int).values,
        "N_start": n_start.astype(int).values,
        "N_end": n_end.astype(int).values,
        "Delta": delta.astype(int).values,
        "CAGR": cagr.values,
        "SlopePerYear": slopes,
    })

    hier_cols = [c for c in ["Domain", "Field", "Subfield"] if c in d.columns]
    if hier_cols:
        meta = d[["Group"] + hier_cols].drop_duplicates("Group")
        out = out.merge(meta, on="Group", how="left")

    return out.sort_values("N_total", ascending=False).reset_index(drop=True)


def compute_agg_impact_table(
    agg_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    impact_metric: str = "Normal Impact (Mean Citations)",
    min_total: int = 10,
) -> pd.DataFrame:
    if agg_df is None or agg_df.empty:
        return pd.DataFrame()

    d = agg_df[(agg_df["PublicationYear"] >= int(start_year)) & (agg_df["PublicationYear"] <= int(end_year))].copy()
    if d.empty:
        return pd.DataFrame()

    rows = []
    for grp_name, g in d.groupby("Group"):
        n_papers = int(g["Papers"].sum())
        if n_papers < int(min_total):
            continue

        cit_sum = g["CitationsSum"].sum(skipna=True)
        mean_cit = (cit_sum / n_papers) if pd.notna(cit_sum) and n_papers > 0 else np.nan

        valid_fwci = g.dropna(subset=["MeanFWCI"])
        if not valid_fwci.empty and valid_fwci["Papers"].sum() > 0:
            weighted_fwci = float((valid_fwci["MeanFWCI"] * valid_fwci["Papers"]).sum() / valid_fwci["Papers"].sum())
        else:
            weighted_fwci = np.nan

        val = weighted_fwci if impact_metric == "Global FWCI" else mean_cit
        if pd.notna(val):
            row_dict = {
                "Group": grp_name,
                "N": n_papers,
                "TotalCitations": int(cit_sum) if pd.notna(cit_sum) else 0,
                "MeanCitations": round(mean_cit, 2) if pd.notna(mean_cit) else np.nan,
                "MeanFWCI": round(weighted_fwci, 2) if pd.notna(weighted_fwci) else np.nan,
                "Impact": round(float(val), 2),
            }
            for col in ["Domain", "Field", "Subfield"]:
                if col in g.columns:
                    row_dict[col] = g[col].iloc[0]
            rows.append(row_dict)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Impact", ascending=False).reset_index(drop=True)


def build_agg_bcg_chart(
    agg_df: pd.DataFrame,
    group_label: str,
    impact_mode: str = "Normal Impact (Mean Citations)",
    growth_metric: str = "CAGR",
    start_year: int = 2023,
    end_year: int = 2025,
    smoothing: float = 1.0,
    min_papers: int = 20,
    top_n: int = 35,
):
    if agg_df is None or agg_df.empty:
        return None, pd.DataFrame()

    y0, y1 = int(start_year), int(end_year)
    years = list(range(y0, y1 + 1)) if y1 >= y0 else [y0]
    span = max(y1 - y0, 1)

    work = agg_df[agg_df["PublicationYear"].isin(years)].copy()
    if work.empty:
        return None, pd.DataFrame()

    yr_totals = work.groupby("PublicationYear").agg(CohortPapers=("Papers", "sum"), CohortCitations=("CitationsSum", "sum"))
    yr_totals["CohortMeanCit"] = (yr_totals["CohortCitations"] / yr_totals["CohortPapers"]).replace(0, np.nan)
    work = work.merge(yr_totals, on="PublicationYear", how="left")
    work["RelImpact"] = work["MeanCitations"] / work["CohortMeanCit"]

    records = []
    for grp_name, grp in work.groupby("Group"):
        n_total = int(grp["Papers"].sum())
        if n_total < int(min_papers):
            continue

        g_yr = grp.set_index("PublicationYear").reindex(years)
        counts = g_yr["Papers"].fillna(0).values
        cohort_counts = yr_totals["CohortPapers"].reindex(years).fillna(0).values
        shares = np.where(cohort_counts > 0, (counts / cohort_counts) * 100.0, 0.0)

        n_start, n_end = int(counts[0]), int(counts[-1])
        cagr = ((n_end + float(smoothing)) / (n_start + float(smoothing))) ** (1.0 / span) - 1.0

        if len(years) >= 2:
            x_idx = np.arange(len(years), dtype=float)
            count_slope = float(np.polyfit(x_idx, counts, 1)[0])
            share_slope = float(np.polyfit(x_idx, shares, 1)[0])
        else:
            count_slope, share_slope = 0.0, 0.0

        cit_sum = grp["CitationsSum"].sum(skipna=True)
        mean_cit = float(cit_sum / n_total) if pd.notna(cit_sum) and n_total > 0 else np.nan

        valid_fwci = grp.dropna(subset=["MeanFWCI"])
        mean_fwci = float((valid_fwci["MeanFWCI"] * valid_fwci["Papers"]).sum() / valid_fwci["Papers"].sum()) if not valid_fwci.empty and valid_fwci["Papers"].sum() > 0 else np.nan

        valid_rel = grp.dropna(subset=["RelImpact"])
        mean_rel = float((valid_rel["RelImpact"] * valid_rel["Papers"]).sum() / valid_rel["Papers"].sum()) if not valid_rel.empty and valid_rel["Papers"].sum() > 0 else np.nan

        yearly_imp = g_yr["MeanFWCI"].astype(float) if impact_mode == "Global FWCI" else (g_yr["RelImpact"].astype(float) if impact_mode == "Dataset-Relative Impact" else g_yr["MeanCitations"].astype(float))
        valid_mask = yearly_imp.notna().values
        impact_slope = float(np.polyfit(np.arange(len(years), dtype=float)[valid_mask], yearly_imp.values[valid_mask], 1)[0]) if valid_mask.sum() >= 2 else np.nan

        records.append({
            "Group": grp_name, "Papers": n_total, "N_start": n_start, "N_end": n_end,
            "CAGR": round(cagr, 4), "ShareSlope": round(share_slope, 3), "CountSlope": round(count_slope, 3),
            "MeanCitations": round(mean_cit, 2) if pd.notna(mean_cit) else np.nan,
            "MeanFWCI": round(mean_fwci, 2) if pd.notna(mean_fwci) else np.nan,
            "DatasetRelImpact": round(mean_rel, 2) if pd.notna(mean_rel) else np.nan,
            "ImpactSlope": round(impact_slope, 3) if pd.notna(impact_slope) else np.nan,
        })

    res = pd.DataFrame(records)
    if res.empty:
        return None, res

    if impact_mode == "Global FWCI":
        y_col, y_label, y_mid = "MeanFWCI", "Mean Global FWCI (1.0 = World Avg)", 1.0
    elif impact_mode == "Dataset-Relative Impact":
        y_col, y_label, y_mid = "DatasetRelImpact", "Dataset-Relative Impact (1.0 = Cohort Avg)", 1.0
    else:
        y_col, y_label, y_mid = "MeanCitations", "Normal Impact (Mean Citations / Paper)", float(res["MeanCitations"].median())

    res = res.dropna(subset=[y_col]).sort_values("Papers", ascending=False).head(int(top_n))
    if res.empty:
        return None, res
    if impact_mode == "Normal Impact (Mean Citations)":
        y_mid = float(res[y_col].median())

    x_labels = {"CAGR": f"CAGR ({y0}–{y1})", "ShareSlope": f"Share Growth (% pts / yr, {y0}–{y1})", "CountSlope": f"Volume Slope (papers / yr, {y0}–{y1})"}
    fig = px.scatter(
        res, x=growth_metric, y=y_col, size="Papers", color="ImpactSlope", hover_name="Group", text="Group",
        size_max=48, color_continuous_scale="Viridis", color_continuous_midpoint=0,
        labels={growth_metric: x_labels[growth_metric], y_col: y_label},
        title=f"Strategic Matrix ({group_label} | {y0}–{y1} | {impact_mode})",
    )
    if growth_metric == "CAGR":
        fig.update_xaxes(tickformat=".0%")
    fig.update_traces(textposition="top center", textfont=dict(size=10))
    fig.add_vline(x=0.0, line_dash="dash", line_color="gray", opacity=0.6)
    fig.add_hline(y=y_mid, line_dash="dash", line_color="gray", opacity=0.6)

    x_min, x_max = min(res[growth_metric].min(), 0.0), max(res[growth_metric].max(), 0.0)
    y_min, y_max = min(res[y_col].min(), y_mid), max(res[y_col].max(), y_mid)
    fig.update_layout(
        annotations=[
            dict(x=x_max, y=y_max, text="<b>STARS</b><br>(Growing + High Impact)", showarrow=False, xanchor="right", yanchor="top", font=dict(color="green", size=11)),
            dict(x=x_min, y=y_max, text="<b>IMPACT PILLARS</b><br>(Declining + High Impact)", showarrow=False, xanchor="left", yanchor="top", font=dict(color="steelblue", size=11)),
            dict(x=x_max, y=y_min, text="<b>EMERGING / QUESTION MARKS</b><br>(Growing + Lower Impact)", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="darkorange", size=11)),
            dict(x=x_min, y=y_min, text="<b>MATURE / NICHE</b><br>(Declining + Lower Impact)", showarrow=False, xanchor="left", yanchor="bottom", font=dict(color="gray", size=11)),
        ],
        height=650, showlegend=False, coloraxis_colorbar=dict(title="Impact trend<br>(slope / yr)"),
    )
    return fig, res
st.set_page_config(page_title="OpenAlex Macro Portfolio (Aggregate Prototype)", layout="wide")
st.title("OpenAlex Macro Portfolio Explorer ⚡")
st.caption("Server-side `group_by` aggregation: scan millions of papers in ~8 API credits.")

for k, v in [("agg_df", None), ("agg_group_label", "PrimaryTopic"), ("selected_journals", {}), ("source_candidates", []), ("selected_publishers_basket", {}), ("topic_basket", {})]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("Aggregate Query")
    st.metric("Session Credits Used", st.session_state["user_credits"])
    group_label = st.selectbox("Group results by (server-side)", list(GROUP_BY_FIELD_MAP.keys()), index=0)
    year_from_val, year_to_val = st.slider("Publication years", 2015, 2027, (2023, 2026), step=1)
    include_fwci = st.checkbox("Also fetch Mean FWCI (2 calls/yr)", value=True)

    api_key = st.text_input("OpenAlex API key (optional)", value="", type="password")
    mailto = st.text_input("Contact email (optional)", value="")
    keyword_query = st.text_input("Keyword / Boolean query", value="")
    work_types = st.multiselect("Work type(s)", ["article", "review", "preprint", "book-chapter", "editorial", "letter"], default=["article", "review"])

    COUNTRIES = {"US": "United States", "GB": "United Kingdom", "DE": "Germany", "FR": "France", "CN": "China", "JP": "Japan", "CA": "Canada", "AU": "Australia", "NL": "Netherlands", "CH": "Switzerland", "IT": "Italy", "ES": "Spain", "KR": "South Korea", "IN": "India"}
    #COUNTRIES = {"US": "United States", "GB": "United Kingdom", "DE": "Germany", "FR": "France", "CN": "China", "JP": "Japan", "CA": "Canada", "AU": "Australia", "NL": "Netherlands", "CH": "Switzerland", "IT": "Italy", "ES": "Spain", "KR": "South Korea", "IN": "India"}
    country_labels = st.multiselect("Country (any author)", [f"{v} ({k})" for k, v in COUNTRIES.items()])
    countries = [lbl.split("(")[-1].strip(")") for lbl in country_labels]
    corresponding_only = st.checkbox(
        "Corresponding author only",
        value=False,
        disabled=not bool(countries),
        help="Adds authorships.is_corresponding:true (note: OpenAlex evaluates authorship filters at the work level).",
    )


    topics_tax_df = fetch_all_topics_taxonomy(api_key=api_key, mailto=mailto)
    subfields_df = (
        topics_tax_df[["subfield_id", "subfield", "field_id", "field", "domain_id", "domain", "subfield_label"]]
        .drop_duplicates("subfield_id")
        .rename(columns={"subfield_label": "label"})
        .sort_values(["domain", "field", "subfield"], kind="stable")
        .reset_index(drop=True)
        if not topics_tax_df.empty
        else pd.DataFrame()
    )

    domain_ids, field_ids, subfield_ids = [], [], []
    if not subfields_df.empty:
        domains_df = subfields_df[["domain_id", "domain"]].drop_duplicates().sort_values("domain")
        domain_choices = st.multiselect("Domain(s)", domains_df["domain"].tolist())
        if domain_choices:
            domain_ids = domains_df.loc[domains_df["domain"].isin(domain_choices), "domain_id"].tolist()
        filt_tax = subfields_df[subfields_df["domain"].isin(domain_choices)] if domain_choices else subfields_df
        fields_df = filt_tax[["field_id", "field", "domain"]].drop_duplicates().sort_values(["domain", "field"])
        fields_df["flabel"] = fields_df["field"] + " — " + fields_df["domain"]
        field_choices = st.multiselect("Field(s)", fields_df["flabel"].tolist())
        if field_choices:
            field_ids = fields_df.loc[fields_df["flabel"].isin(field_choices), "field_id"].tolist()
            filt_tax = filt_tax[filt_tax["field_id"].isin(field_ids)]
        subfield_choices = st.multiselect("Subfield(s)", filt_tax["label"].tolist())
        if subfield_choices:
            subfield_ids = filt_tax.loc[filt_tax["label"].isin(subfield_choices), "subfield_id"].tolist()



    # --- Sidebar: Taxonomy Scope Toggle + Expander ---
    strict_primary_tax = st.checkbox(
        "Strict Primary Topic match (recommended)",
        value=True,
        help="When checked, filters strictly on each paper's #1 Primary Topic hierarchy.",
    )
    with st.expander("ℹ️ How Taxonomy Filtering Works"):
        st.markdown(
            "**Strict Primary Topic match (ON — Default):** Filters papers strictly by their #1 Primary Topic's "
            "Domain, Field, or Subfield (`primary_topic.*`). Prevents out-of-field spillover when drilling down "
            "into Subfields or Primary Topics.\n\n"
            "**Cross-Disciplinary Overlap (OFF):** Matches papers where *any* of their top 3 assigned topics "
            "belongs to the selected taxonomy (`topics.*`). Useful if you want to filter by a methodology "
            "(e.g., *Artificial Intelligence*) and group by `Field` to see which external disciplines are adopting it."
        )



    j_query = st.text_input("Search journal", value="")
    if st.button("Find journals") and j_query.strip():
        st.session_state.source_candidates = find_sources_by_name(j_query, api_key=api_key, mailto=mailto)
    if st.session_state.source_candidates:
        j_opts = {source_id_short(s["id"]): f"{s.get('display_name')} ({s.get('issn_l') or 'no ISSN'})" for s in st.session_state.source_candidates if s.get("id")}
        picked_j = st.multiselect("Select journals to add", list(j_opts.keys()), format_func=lambda k: j_opts[k])
        if st.button("Add journals") and picked_j:
            for k in picked_j:
                st.session_state.selected_journals[k] = j_opts[k]
            st.session_state.source_candidates = []
            st.rerun()
    if st.session_state.selected_journals and st.button(f"Clear journals ({len(st.session_state.selected_journals)})"):
        st.session_state.selected_journals = {}
        st.rerun()
    selected_source_ids = list(st.session_state.selected_journals.keys())

    p_query = st.text_input("Search publisher", value="")
    picked_p: List[str] = []
    if p_query.strip():
        p_hits = find_publishers_by_name(
            p_query, api_key=api_key, mailto=mailto
        )
        p_opts = {
            source_id_short(p["id"]): p.get("display_name")
            for p in p_hits if p.get("id")
        }
        picked_p = st.multiselect(
            "Select publishers",
            list(p_opts.keys()),
            format_func=lambda k: p_opts[k],
        )
        if picked_p and st.button("Pin to basket"):
            for k in picked_p:
                st.session_state.selected_publishers_basket[k] = p_opts[k]
            st.rerun()

    if st.session_state.selected_publishers_basket:
        st.caption(
            "Pinned: "
            + ", ".join(
                st.session_state.selected_publishers_basket.values()
            )
        )
        if st.button("Clear pinned publishers"):
            st.session_state.selected_publishers_basket = {}
            st.rerun()

    publisher_ids = list(
        dict.fromkeys(
            list(st.session_state.selected_publishers_basket.keys())
            + picked_p
        )
    )


    t_query = st.text_input("Search Primary Topic", value="")
    if t_query.strip():
        t_hits = search_topics(t_query, api_key=api_key, mailto=mailto)
        t_opts = {source_id_short(t["id"]): f"{t.get('display_name')} ({source_id_short(t['id'])})" for t in t_hits if t.get("id")}
        picked_t = st.multiselect("Add topics", list(t_opts.keys()), format_func=lambda k: t_opts[k])
        if picked_t and st.button("Add selected topics"):
            for k in picked_t:
                st.session_state.topic_basket[k] = t_opts[k]
            st.rerun()
    if st.session_state.topic_basket and st.button(f"Clear topics ({len(st.session_state.topic_basket)})"):
        st.session_state.topic_basket = {}
        st.rerun()
    primary_topic_ids = list(st.session_state.topic_basket.keys())

    include_xpac = st.checkbox("Include xpac", value=True)
    require_doi = st.checkbox("Require DOI", value=False)
    require_abstract = st.checkbox("Require abstract", value=False)
    sleep_s = st.slider("Sleep between calls (s)", 0.0, 0.5, 0.1, 0.05)
    go = st.button("⚡ Fetch Aggregated Data", type="primary", use_container_width=True)

if go:
    prog, stat = st.progress(0.0), st.empty()
    try:
        agg_res = fetch_aggregated_portfolio(
            group_label=group_label, year_from=int(year_from_val), year_to=int(year_to_val),
            keyword_query=keyword_query, api_key=api_key, mailto=mailto, sleep_s=float(sleep_s),
            include_fwci=include_fwci, source_ids=selected_source_ids or None, publisher_ids=publisher_ids or None,
            domain_ids=domain_ids or None, field_ids=field_ids or None, subfield_ids=subfield_ids or None,
            primary_topic_ids=primary_topic_ids or None, work_types=work_types or None, countries=countries or None, corresponding_only=corresponding_only,
            require_abstract=require_abstract, require_doi=require_doi, include_xpac=include_xpac,
            strict_primary_taxonomy=strict_primary_tax,
            progress_cb=prog.progress, status_cb=stat.write,
        )
        agg_res = attach_taxonomy_hierarchy(agg_res, group_label, topics_tax_df)
        st.session_state.agg_df = agg_res
        st.session_state.agg_group_label = group_label
        stat.success(f"Done! {agg_res['Papers'].sum():,} paper-year counts across {agg_res['Group'].nunique()} {group_label}s.")
    except Exception as e:
        st.error(f"Fetch failed: {e}")


agg_df = st.session_state.agg_df
active_group = st.session_state.agg_group_label
if agg_df is None or agg_df.empty:
    st.info("Configure filters in the sidebar and click **⚡ Fetch Aggregated Data**.")
    st.stop()

tab_growth, tab_impact, tab_bcg, tab_data = st.tabs(["🌱 Growth Treemap", "💥 Impact Treemap", "🎯 'BCG-Style' Matrix", "📄 Aggregated Table"])
ys_avail = sorted(agg_df["PublicationYear"].unique().tolist())
y_min, y_max = int(min(ys_avail)), int(max(ys_avail))
default_end = y_max - 1 if (y_max - y_min) >= 2 else y_max

with tab_growth:
    st.subheader(f"Treemap by {active_group} (Growth)")
    c1, c2, c3, c4 = st.columns(4)
    g_start = c1.number_input("Start year", y_min, y_max, y_min, 1, key="g_start")
    g_end = c2.number_input("End year", y_min, y_max, default_end, 1, key="g_end")
    g_metric = c3.selectbox("Color metric", ["CAGR", "SlopePerYear"], key="g_metric")
    g_min = c4.number_input("Min papers", 1, value=20, step=5, key="g_min")

    p_opts = get_treemap_path_options(agg_df, active_group)
    sc1, sc2 = st.columns([2, 1])
    g_path_label = sc1.selectbox("Treemap hierarchy", list(p_opts.keys()), index=min(1, len(p_opts) - 1), key="g_path")
    g_smooth = sc2.slider("CAGR smoothing", 0.0, 5.0, 1.0, 0.5, key="g_smooth")

    gtbl = compute_agg_growth_table(agg_df, int(g_start), int(g_end), float(g_smooth), int(g_min))
    if not gtbl.empty:
        g_color_kwargs = render_color_scale_controls(
            gtbl[g_metric], key_prefix="growth_tree", midpoint=0.0, default_mode="Percentile clipping"
        )
        fig_g = px.treemap(
            gtbl,
            path=p_opts[g_path_label],
            values="N_total",
            color=g_metric,
            color_continuous_scale="RdBu_r",
            hover_data={"N_total": True, "N_start": True, "N_end": True, "Delta": True, "CAGR": ":.2%", "SlopePerYear": ":.2f"},
            **g_color_kwargs,
        )
        fig_g.update_layout(margin=dict(t=30, l=5, r=5, b=5), height=650)

        #fig_g.update_layout(coloraxis_cmid=0, margin=dict(t=30, l=5, r=5, b=5), height=650)
        
        
        st.plotly_chart(fig_g, use_container_width=True)
        st.download_button(
            "⬇ Download Interactive Growth Treemap (HTML)",
            data=fig_g.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"),
            file_name=f"growth_treemap_{active_group}_{g_start}-{g_end}.html",
            mime="text/html",
        )
        st.dataframe(gtbl, use_container_width=True)

with tab_impact:
    st.subheader(f"Treemap by {active_group} (Impact)")
    c1, c2, c3, c4 = st.columns(4)
    i_start = c1.number_input("Start year", y_min, y_max, y_min, 1, key="i_start")
    i_end = c2.number_input("End year", y_min, y_max, default_end, 1, key="i_end")
    i_mode = c3.selectbox("Impact metric", ["Normal Impact (Mean Citations)", "Global FWCI"], key="i_mode")
    i_min = c4.number_input("Min papers", 1, value=20, step=5, key="i_min")

    p_opts_i = get_treemap_path_options(agg_df, active_group)
    i_path_label = st.selectbox("Treemap hierarchy", list(p_opts_i.keys()), index=min(1, len(p_opts_i) - 1), key="i_path")

    itbl = compute_agg_impact_table(agg_df, int(i_start), int(i_end), i_mode, int(i_min))
    if not itbl.empty:
        i_mid = 1.0 if i_mode == "Global FWCI" else float(itbl["Impact"].median())
        i_color_kwargs = render_color_scale_controls(
            itbl["Impact"], key_prefix="impact_tree", midpoint=i_mid, default_mode="Percentile clipping"
        )
        fig_i = px.treemap(
            itbl,
            path=p_opts_i[i_path_label],
            values="N",
            color="Impact",
            color_continuous_scale="RdBu_r",
            hover_data={"N": True, "TotalCitations": True, "MeanCitations": True, "MeanFWCI": True},
            **i_color_kwargs,
        )
        fig_i.update_layout(margin=dict(t=30, l=5, r=5, b=5), height=650)

        st.plotly_chart(fig_i, use_container_width=True)
        st.download_button(
            "⬇ Download Interactive Impact Treemap (HTML)",
            data=fig_i.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"),
            file_name=f"impact_treemap_{active_group}_{i_start}-{i_end}.html",
            mime="text/html",
        )
        st.dataframe(itbl, use_container_width=True)

with tab_bcg:
    st.subheader(f"Strategic Portfolio Matrix ({active_group})")
    r1c1, r1c2, r1c3 = st.columns(3)
    b_impact = r1c1.selectbox("Impact Y-axis", ["Normal Impact (Mean Citations)", "Global FWCI", "Dataset-Relative Impact"], key="b_impact")
    b_growth = r1c2.selectbox("Growth X-axis", ["CAGR", "ShareSlope", "CountSlope"], key="b_growth")
    b_smooth = r1c3.slider("CAGR smoothing", 0.0, 5.0, 1.0, 0.5, key="b_smooth")
    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    b_start = r2c1.number_input("Start year", y_min, y_max, y_min, 1, key="b_start")
    b_end = r2c2.number_input("End year", y_min, y_max, default_end, 1, key="b_end")
    b_min = r2c3.number_input("Min papers", 1, value=25, step=5, key="b_min")
    b_topn = r2c4.number_input("Max bubbles", 5, 150, 35, 5, key="b_topn")
    fig_b, b_tbl = build_agg_bcg_chart(agg_df, active_group, b_impact, b_growth, int(b_start), int(b_end), float(b_smooth), int(b_min), int(b_topn))
    if fig_b is not None and not b_tbl.empty:

        with st.expander(
            "ℹ️ Guide: BCG Matrix & Grouping",
            expanded=False,
        ):
            st.markdown(
                """
**Quadrants:**
* **STARS (Top-Right):** Growing + High Impact.
* **IMPACT PILLARS (Top-Left):** Declining + High Impact.
* **EMERGING (Bottom-Right):** Growing + Lower Impact.
* **MATURE / NICHE (Bottom-Left):** Declining + Lower Impact.

**Y-Axis Impact Modes:**
* **Normal Impact:** Raw mean citations/paper (midline = median).
* **Global FWCI:** World field/year/type normalized (`1.0` = world avg).
* **Dataset-Relative:** Normalized to your query's cohort (`1.0` = cohort avg).

**Grouping (`Group by` in sidebar):**
Select `PrimaryTopic`, `Subfield`, `Field`, `Domain`, `JournalOrVenue`, or `Publisher` before clicking **Fetch Aggregated Data**.
                """
            )


        st.plotly_chart(fig_b, use_container_width=True)
        st.download_button(
            "⬇ Download Interactive BCG Matrix (HTML)",
            data=fig_b.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"),
            file_name=f"bcg_matrix_{active_group}_{b_start}-{b_end}.html",
            mime="text/html",
        )
        st.dataframe(b_tbl, use_container_width=True)

with tab_data:
    st.dataframe(agg_df.sort_values(["PublicationYear", "Papers"], ascending=[False, False]), use_container_width=True)
    st.download_button("⬇ Download Aggregated CSV", agg_df.to_csv(index=False).encode("utf-8"), f"openalex_agg_{active_group}_{y_min}-{y_max}.csv", "text/csv")
