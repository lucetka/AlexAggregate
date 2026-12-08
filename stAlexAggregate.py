#stAlexAggregate_corrected_new.py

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



def attach_openalex_drilldown_urls(
    tbl: pd.DataFrame,
    active_group: str,
    start_year: int,
    end_year: int,
    base_filters: List[str],
    keyword_query: str = "",
) -> pd.DataFrame:
    """Attach clickable OpenAlex web UI URLs for each aggregated row."""
    if tbl is None or tbl.empty or "GroupID" not in tbl.columns:
        return tbl

    from urllib.parse import urlencode

    out = tbl.copy()
    gb_field = GROUP_BY_FIELD_MAP.get(active_group, "")
    clean_base = [f for f in base_filters if not f.startswith("publication_year:")]
    yr_f = f"publication_year:{int(start_year)}-{int(end_year)}"

    urls = []
    for gid in out["GroupID"].fillna("").astype(str):
        if not gid or not gb_field:
            urls.append("")
            continue
        f_list = clean_base + [yr_f, f"{gb_field}:{gid}"]
        q_params: Dict[str, str] = {"filter": ",".join(f_list)}
        if keyword_query.strip():
            q_params["search"] = keyword_query.strip()
        #urls.append(f"https://openalex.org?{urlencode(q_params)}")
        urls.append("https://openalex.org" + f"/works?{urlencode(q_params)}")


    out["OpenAlexURL"] = urls
    return out


def render_color_scale_controls(
    series: pd.Series,
    key_prefix: str,
    midpoint: float | None = None,
    default_mode: str = "Percentile clipping",
    symmetric_around_midpoint: bool = False,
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
        if symmetric_around_midpoint and midpoint is not None:
            half_span = max(abs(cmin - midpoint), abs(cmax - midpoint))
            cmin, cmax = midpoint - half_span, midpoint + half_span
    elif mode == "Manual clipping":
        d_min, d_max = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        if symmetric_around_midpoint and midpoint is not None:
            half_span = max(abs(d_min - midpoint), abs(d_max - midpoint))
            d_min, d_max = midpoint - half_span, midpoint + half_span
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

import plotly.graph_objects as pgo


def build_true_growth_treemap(
    gtbl: pd.DataFrame,
    path_cols: List[str],
    metric: str,
    start_year: int,
    end_year: int,
    smoothing: float,
    color_kwargs: dict,
) -> pgo.Figure:
    """Build a multi-level go.Treemap where every parent node computes true CAGR from summed (A+B) counts."""
    span = max(int(end_year) - int(start_year), 1)
    sm = float(smoothing)

    path_cols = [c for c in path_cols if c in gtbl.columns] or ["Group"]


    ids, labels, parents, values, colors, customdata = [], [], [], [], [], []
    seen = set()

    # Build nodes from top level down to leaf level
    for depth in range(len(path_cols)):
        cols_slice = path_cols[: depth + 1]
        grouped = gtbl.groupby(cols_slice, as_index=False, dropna=False).agg(
            N_total=("N_total", "sum"),
            N_start=("N_start", "sum"),
            N_end=("N_end", "sum"),
            Delta=("Delta", "sum"),
            SlopePerYear=("SlopePerYear", "sum"),
        )
        grouped["CAGR"] = ((grouped["N_end"] + sm) / (grouped["N_start"] + sm)) ** (1.0 / span) - 1.0

        for _, row in grouped.iterrows():
            parts = [str(row[c]) for c in cols_slice]
            node_id = " | ".join(parts)
            if node_id in seen:
                continue
            seen.add(node_id)

            parent_id = " | ".join(parts[:-1]) if depth > 0 else ""
            ids.append(node_id)
            labels.append(parts[-1])
            parents.append(parent_id)
            values.append(int(row["N_total"]))
            colors.append(float(row[metric]))
            customdata.append([
                int(row["N_start"]),
                int(row["N_end"]),
                int(row["Delta"]),
                float(row["CAGR"]),
                float(row["SlopePerYear"]),
            ])

    marker_kwargs: Dict[str, Any] = dict(
        colors=colors,
        colorscale="RdBu_r",
        showscale=True,
        colorbar=dict(
            title=metric,
            tickformat=".0%" if metric == "CAGR" else ".2f",
        ),
    )
    if "range_color" in color_kwargs:
        marker_kwargs["cmin"], marker_kwargs["cmax"] = color_kwargs["range_color"]
    if "color_continuous_midpoint" in color_kwargs:
        marker_kwargs["cmid"] = color_kwargs["color_continuous_midpoint"]

    fig = pgo.Figure(
        pgo.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            marker=marker_kwargs,
            customdata=customdata,
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Total Papers: %{value:,}<br>"
                f"{start_year} → {end_year}: %{{customdata[0]:,}} → %{{customdata[1]:,}} (%{{customdata[2]:+,}})<br>"
                "True CAGR: %{customdata[3]:.2%}<br>"
                "Slope/yr: %{customdata[4]:.2f}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(margin=dict(t=30, l=5, r=5, b=5), height=650)
    return fig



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

####  Server-Side Cohort Breakdown Fetcher

H2H_DIM_FIELD_MAP = {
    "JournalOrVenue": "primary_location.source.id",
    "Publisher": "primary_location.source.publisher_lineage",
    "Country (any author)": "authorships.institutions.country_code",
    "CorrespondingAuthorCountry": "authorships.countries",
    "Subfield": "primary_topic.subfield.id",
    "Field": "primary_topic.field.id",
    "Domain": "primary_topic.domain.id",
    "PrimaryTopic": "primary_topic.id",
    "PublicationYear": "publication_year",
}

H2H_Y_GROUP_MAP = {
    "PrimaryTopic": "primary_topic.id",
    "Subfield": "primary_topic.subfield.id",
    "Field": "primary_topic.field.id",
    "Domain": "primary_topic.domain.id",
    "JournalOrVenue": "primary_location.source.id",
}



H2H_STACK_MAP = {
    "WorkType": "type",
    "True Publisher OA (gold/hybrid/diamond)": "true_publisher_oa",
    "OAStatus (gold/hybrid/green/closed)": "open_access.oa_status",
    "OpenAccess (Any Free Copy)": "open_access.is_oa",
    "PublicationYear": "publication_year",
    "None (Total Volume)": None,
}



def fetch_h2h_cohort_breakdown(
    cohort_filter: str,
    base_filters: List[str],
    year_from: int,
    year_to: int,
    y_group_label: str,
    stack_label: str,
    keyword_query: str = "",
    api_key: str = "",
    mailto: str = "",
    include_xpac: bool = True,
    sleep_s: float = 0.1,
) -> pd.DataFrame:
    """Fetch (Y_Group, Stack) paper counts for one cohort via OpenAlex server-side group_by."""
    session = requests.Session()
    headers = {"User-Agent": "streamlit-openalex-aggregate/v1"}
    y_gb = H2H_Y_GROUP_MAP[y_group_label]
    stack_gb = H2H_STACK_MAP[stack_label]

    yr_filter = f"publication_year:{int(year_from)}-{int(year_to)}"
    common_filters = [f for f in base_filters if not f.startswith("publication_year:")] + [yr_filter, cohort_filter]

    def _call_gb(extra_filters: List[str]) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {
            "filter": ",".join(common_filters + extra_filters),
            "group_by": y_gb,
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

    rows: List[Dict[str, Any]] = []
    if stack_gb is None:
        for g in _call_gb([]):
            name = (g.get("key_display_name") or "").strip()
            if name and name.lower() != "unknown":
                rows.append({"YGroup": name, "Stack": "All", "Papers": int(g.get("count", 0))})
    elif stack_label == "PublicationYear":
        for yr in range(int(year_from), int(year_to) + 1):
            for g in _call_gb([f"publication_year:{yr}"]):
                name = (g.get("key_display_name") or "").strip()
                if name and name.lower() != "unknown":
                    rows.append({"YGroup": name, "Stack": str(yr), "Papers": int(g.get("count", 0))})
            time.sleep(sleep_s)
    else:
        is_true_oa_mode = stack_gb == "true_publisher_oa"
        api_stack_gb = "open_access.oa_status" if is_true_oa_mode else stack_gb

        stack_params: Dict[str, Any] = {
            "filter": ",".join(common_filters),
            "group_by": api_stack_gb,
            "per_page": 10,
        }
        if include_xpac:
            stack_params["include_xpac"] = "true"
        if keyword_query.strip():
            stack_params["search"] = keyword_query.strip()
        if api_key:
            stack_params["api_key"] = api_key
        if mailto:
            stack_params["mailto"] = mailto
        rs = session.get(WORKS_URL, params=stack_params, headers=headers, timeout=60)
        try:
            st.session_state["user_credits"] += int(rs.headers.get("X-RateLimit-Credits-Used", 0))
        except Exception:
            pass
        rs.raise_for_status()
        stack_buckets = [b for b in rs.json().get("group_by", []) if int(b.get("count", 0)) > 0][:6]

        for b in stack_buckets:
            s_id = source_id_short(b.get("key") or "")
            raw_name = (b.get("key_display_name") or s_id).strip().lower()
            if not s_id:
                continue
            if is_true_oa_mode:
                s_name = (
                    "True Publisher OA (gold/hybrid/diamond)"
                    if raw_name in {"gold", "hybrid", "diamond"}
                    else "Other (green/bronze/closed)"
                )
            else:
                s_name = (b.get("key_display_name") or s_id).strip()
            for g in _call_gb([f"{api_stack_gb}:{s_id}"]):
                name = (g.get("key_display_name") or "").strip()
                if name and name.lower() != "unknown":
                    rows.append({"YGroup": name, "Stack": s_name, "Papers": int(g.get("count", 0))})
            time.sleep(sleep_s)


    return pd.DataFrame(rows)


def compute_agg_growth_table(
    agg_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    smoothing: float = 1.0,
    min_total: int = 10,
) -> pd.DataFrame:
    if agg_df is None or agg_df.empty:
        return pd.DataFrame()
    d = agg_df[(agg_df["PublicationYear"] >= int(start_year)) & (agg_df["PublicationYear"] <= int(end_year))].copy()
    if d.empty:
        return pd.DataFrame()

    piv = d.pivot_table(index="Group", columns="PublicationYear", values="Papers", aggfunc="sum", fill_value=0)
    years = list(range(int(start_year), int(end_year) + 1)) if int(end_year) >= int(start_year) else [int(start_year)]
    for y in years:
        if y not in piv.columns:
            piv[y] = 0
    piv = piv[years]

    totals = piv.sum(axis=1)
    keep = totals >= int(min_total)
    piv = piv.loc[keep]
    totals = totals.loc[keep]
    if piv.empty:
        return pd.DataFrame()

    n_start = piv[years[0]].astype(float)
    n_end = piv[years[-1]].astype(float)
    span = max(int(end_year) - int(start_year), 1)
    sm = float(smoothing)
    cagr = ((n_end + sm) / (n_start + sm)) ** (1.0 / span) - 1.0

    x = np.arange(len(years), dtype=float)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    slopes = np.zeros(len(piv), dtype=float) if denom == 0 else ((piv.values - piv.values.mean(axis=1, keepdims=True)) @ (x - xm)) / denom

    out = pd.DataFrame({
        "Group": piv.index,
        "N_total": totals.astype(int).values,
        "N_start": n_start.astype(int).values,
        "N_end": n_end.astype(int).values,
        "Delta": (n_end - n_start).astype(int).values,
        "CAGR": np.round(cagr.values, 4),
        "SlopePerYear": np.round(slopes, 3),
    })

    meta_cols = [c for c in ["GroupID", "Domain", "Field", "Subfield"] if c in d.columns]
    if meta_cols:
        meta = d[["Group"] + meta_cols].drop_duplicates("Group")
        out = out.merge(meta, on="Group", how="left")

    return out.sort_values(["CAGR", "N_total"], ascending=[False, False]).reset_index(drop=True)



def compute_agg_impact_table(
    agg_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    impact_metric: str = "Global FWCI",
    min_total: int = 10,
) -> pd.DataFrame:
    if agg_df is None or agg_df.empty:
        return pd.DataFrame()

    d = agg_df[(agg_df["PublicationYear"] >= int(start_year)) & (agg_df["PublicationYear"] <= int(end_year))].copy()
    if d.empty:
        return pd.DataFrame()

    yr_totals = d.groupby("PublicationYear").agg(CohortPapers=("Papers", "sum"), CohortCitations=("CitationsSum", "sum"))
    yr_totals["CohortMeanCit"] = (yr_totals["CohortCitations"] / yr_totals["CohortPapers"]).replace(0, np.nan)
    d = d.merge(yr_totals[["CohortMeanCit"]], on="PublicationYear", how="left")
    d["RelImpact"] = d["MeanCitations"] / d["CohortMeanCit"]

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

        valid_rel = g.dropna(subset=["RelImpact"])
        if not valid_rel.empty and valid_rel["Papers"].sum() > 0:
            weighted_rel = float((valid_rel["RelImpact"] * valid_rel["Papers"]).sum() / valid_rel["Papers"].sum())
        else:
            weighted_rel = np.nan

        if impact_metric == "Global FWCI":
            val = weighted_fwci
        elif impact_metric == "Dataset-Relative Impact":
            val = weighted_rel
        else:
            val = mean_cit

        if pd.notna(val):
            row_dict = {
                "GroupID": g["GroupID"].iloc[0] if "GroupID" in g.columns else "",
                "Group": grp_name,
                "N": n_papers,
                "TotalCitations": int(cit_sum) if pd.notna(cit_sum) else 0,
                "MeanCitations": round(mean_cit, 2) if pd.notna(mean_cit) else np.nan,
                "DatasetRelImpact": round(weighted_rel, 2) if pd.notna(weighted_rel) else np.nan,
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
            "GroupID": grp["GroupID"].iloc[0] if "GroupID" in grp.columns else "",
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
        y_col, y_label, y_mid = "MeanCitations", "Cumulative Citations / Paper (All-Time to Date)", float(res["MeanCitations"].median())

    res = res.dropna(subset=[y_col]).sort_values("Papers", ascending=False).head(int(top_n))
    if res.empty:
        return None, res
    if impact_mode == "Cumulative Citations / Paper (All-Time to Date)":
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

for k, v in [
    ("agg_df", None),
    ("agg_group_label", "PrimaryTopic"),
    ("selected_journals", {}),
    ("source_candidates", []),
    ("selected_publishers_basket", {}),
    ("topic_basket", {}),
    ("report_items", []),
    ("query_metadata", {}),
]:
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

        # Capture human-readable query metadata for the Report tab
        active_meta: Dict[str, str] = {
            "Grouped by": group_label,
            "Publication years": f"{int(year_from_val)}–{int(year_to_val)}",
            "Total paper-year counts": f"{int(agg_res['Papers'].sum()):,} across {agg_res['Group'].nunique():,} groups",
        }
        if keyword_query.strip():
            active_meta["Keyword query"] = keyword_query.strip()
        if work_types:
            active_meta["Work types"] = ", ".join(work_types)
        if country_labels:
            c_str = ", ".join(country_labels)
            if corresponding_only:
                c_str += " (Corresponding author only)"
            active_meta["Countries"] = c_str
        if domain_ids and not subfields_df.empty:
            active_meta["Domains"] = ", ".join(domain_choices)
        if field_ids and not subfields_df.empty:
            active_meta["Fields"] = ", ".join(f.split(" — ")[0] for f in field_choices)
        if subfield_ids and not subfields_df.empty:
            active_meta["Subfields"] = ", ".join(s.split(" — ")[0] for s in subfield_choices)
        if domain_ids or field_ids or subfield_ids:
            active_meta["Taxonomy scope"] = (
                "Strict Primary Topic (#1 only)" if strict_primary_tax else "Cross-Disciplinary Overlap (any top 3)"
            )
        if st.session_state.selected_journals:
            active_meta["Journals"] = ", ".join(st.session_state.selected_journals.values())
        if publisher_ids:
            pinned_map = dict(st.session_state.selected_publishers_basket)
            active_meta["Publishers"] = ", ".join(pinned_map.get(pid, pid) for pid in publisher_ids)
        if st.session_state.topic_basket:
            active_meta["Primary Topics"] = ", ".join(st.session_state.topic_basket.values())

        flags = []
        if include_xpac:
            flags.append("Include xpac")
        if require_doi:
            flags.append("Require DOI")
        if require_abstract:
            flags.append("Require abstract")
        if flags:
            active_meta["Coverage flags"] = ", ".join(flags)

        st.session_state.query_metadata = active_meta
        
        stat.success(f"Done! {agg_res['Papers'].sum():,} paper-year counts across {agg_res['Group'].nunique()} {group_label}s.")
    except Exception as e:
        st.error(f"Fetch failed: {e}")


agg_df = st.session_state.agg_df
active_group = st.session_state.agg_group_label
if agg_df is None or agg_df.empty:
    st.info("Configure filters in the sidebar and click **⚡ Fetch Aggregated Data**.")
    st.stop()


tab_growth, tab_impact, tab_bcg, tab_h2h, tab_cohort_h2h, tab_data, tab_report = st.tabs([
    "🌱 Growth Treemap",
    "💥 Impact Treemap",
    "🎯 'BCG-Style' Matrix",
    "⚔️ Head-to-Head",
    "⚖️ Head-to-Head Cohort",
    "📄 Aggregated Table",
    "📋 Report",
])


# defining filters so thath every tab can pass them:
active_base_filters = build_base_filters(
    source_ids=selected_source_ids or None,
    domain_ids=domain_ids or None,
    field_ids=field_ids or None,
    subfield_ids=subfield_ids or None,
    primary_topic_ids=primary_topic_ids or None,
    work_types=work_types or None,
    countries=countries or None,
    corresponding_only=corresponding_only,
    publisher_ids=publisher_ids or None,
    require_abstract=require_abstract,
    require_doi=require_doi,
    strict_primary_taxonomy=strict_primary_tax,
)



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
            gtbl[g_metric],
            key_prefix="growth_tree",
            midpoint=0.0,
            default_mode="Percentile clipping",
            symmetric_around_midpoint=True,
        )

        fig_g = build_true_growth_treemap(
            gtbl=gtbl,
            path_cols=p_opts[g_path_label],
            metric=g_metric,
            start_year=int(g_start),
            end_year=int(g_end),
            smoothing=float(g_smooth),
            color_kwargs=g_color_kwargs,
        )


        ###################
        fig_g.update_layout(margin=dict(t=30, l=5, r=5, b=5), height=650)

        #fig_g.update_layout(coloraxis_cmid=0, margin=dict(t=30, l=5, r=5, b=5), height=650)
        
        
        st.plotly_chart(fig_g, use_container_width=True)
        st.download_button(
            "⬇ Download Interactive Growth Treemap (HTML)",
            data=fig_g.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"),
            file_name=f"growth_treemap_{active_group}_{g_start}-{g_end}.html",
            mime="text/html",
        )
        
        #st.dataframe(gtbl, use_container_width=True)

        gtbl_links = attach_openalex_drilldown_urls(gtbl, active_group, int(g_start), int(g_end), active_base_filters, keyword_query)
        st.dataframe(
            gtbl_links,
            use_container_width=True,
            column_config={"OpenAlexURL": st.column_config.LinkColumn("OpenAlex Papers", display_text="Open in OpenAlex ↗")},
        )


        if st.button("➕ Add to report", key="add_growth_to_report"):
            st.session_state.report_items.append({
                "chart_type": "growth_treemap",
                "title": f"Growth Treemap: {active_group} ({g_metric}, {int(g_start)}–{int(g_end)})",
                "figure": fig_g.to_dict(),
                "table": gtbl.copy(),
                "parameters": {
                    "Group by": active_group,
                    "Hierarchy": g_path_label,
                    "Metric": g_metric,
                    "Years": f"{int(g_start)}–{int(g_end)}",
                    "Min papers": int(g_min),
                    "CAGR smoothing": float(g_smooth),
                },
            })
            st.success("Growth treemap added to the report.")


with tab_impact:
    st.subheader(f"Treemap by {active_group} (Impact)")
    c1, c2, c3, c4 = st.columns(4)
    i_start = c1.number_input("Start year", y_min, y_max, y_min, 1, key="i_start")
    i_end = c2.number_input("End year", y_min, y_max, default_end, 1, key="i_end")
    has_fwci_i = "MeanFWCI" in agg_df.columns and agg_df["MeanFWCI"].notna().any()
    i_mode_opts = (
        ["Global FWCI", "Dataset-Relative Impact", "Cumulative Citations / Paper (All-Time to Date)"]
        if has_fwci_i
        else ["Dataset-Relative Impact", "Cumulative Citations / Paper (All-Time to Date)", "Global FWCI"]
    )
    i_mode = c3.selectbox("Impact metric", i_mode_opts, index=0, key="i_mode")
    i_min = c4.number_input("Min papers", 1, value=20, step=5, key="i_min")

    if i_mode == "Cumulative Citations / Paper (All-Time to Date)":
        st.caption("⚠️ **Note:** Cumulative citations to date naturally favor older publication years over recent ones because older papers have had more time to accumulate citations.")

    p_opts_i = get_treemap_path_options(agg_df, active_group)
    i_path_label = st.selectbox("Treemap hierarchy", list(p_opts_i.keys()), index=min(1, len(p_opts_i) - 1), key="i_path")

    itbl = compute_agg_impact_table(agg_df, int(i_start), int(i_end), i_mode, int(i_min))
    if not itbl.empty:
        i_mid = 1.0 if i_mode in ("Global FWCI", "Dataset-Relative Impact") else float(itbl["Impact"].median())
        i_color_kwargs = render_color_scale_controls(
            itbl["Impact"], key_prefix="impact_tree", midpoint=i_mid, default_mode="Percentile clipping"
        )
        fig_i = px.treemap(
            itbl,
            path=p_opts_i[i_path_label],
            values="N",
            color="Impact",
            color_continuous_scale="RdBu_r",
            hover_data={"N": True, "TotalCitations": True, "MeanCitations": True, "DatasetRelImpact": True, "MeanFWCI": True},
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
        itbl_links = attach_openalex_drilldown_urls(itbl, active_group, int(i_start), int(i_end), active_base_filters, keyword_query)
        st.dataframe(
            itbl_links,
            use_container_width=True,
            column_config={"OpenAlexURL": st.column_config.LinkColumn("OpenAlex Papers", display_text="Open in OpenAlex ↗")},
        )
        if st.button("➕ Add to report", key="add_impact_to_report"):
            st.session_state.report_items.append({
                "chart_type": "impact_treemap",
                "title": f"Impact Treemap: {active_group} ({i_mode}, {int(i_start)}–{int(i_end)})",
                "figure": fig_i.to_dict(),
                "table": itbl_links.copy(),
                "parameters": {
                    "Group by": active_group,
                    "Hierarchy": i_path_label,
                    "Impact metric": i_mode,
                    "Years": f"{int(i_start)}–{int(i_end)}",
                    "Min papers": int(i_min),
                },
            })
            st.success("Impact treemap added to the report.")



with tab_bcg:
    st.subheader(f"Strategic Portfolio Matrix ({active_group})")
    st.info(
        f"💡 **Currently plotting: `{active_group}`.** If you would like to compare other entities in this plot "
        "(for example, plot **Journals**, **Publishers**, **Subfields**, or **Fields**), you need to re-fetch results "
        "with the desired grouping selected in the sidebar at the top under **`Group results by (server-side)`** "
        "(e.g., to see journals in the BCG matrix, choose `JournalOrVenue` in **`Group results by`** and click **⚡ Fetch Aggregated Data**) — dynamic regrouping without re-fetching is not possible."
    )
    r1c1, r1c2, r1c3 = st.columns(3)
    has_fwci_b = "MeanFWCI" in agg_df.columns and agg_df["MeanFWCI"].notna().any()
    b_impact_opts = (
        ["Global FWCI", "Dataset-Relative Impact", "Cumulative Citations / Paper (All-Time to Date)"]
        if has_fwci_b
        else ["Dataset-Relative Impact", "Cumulative Citations / Paper (All-Time to Date)", "Global FWCI"]
    )
    b_impact = r1c1.selectbox("Impact Y-axis", b_impact_opts, index=0, key="b_impact")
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
            "ℹ️ Guide: How to interpret the BCG Matrix, Impact Modes & Grouping",
            expanded=False,
        ):
            st.markdown(
                """
### 1. The Four Quadrants
* **STARS (Top-Right — Growing + High Impact):** Rapidly expanding areas or venues attracting above-benchmark citations.
* **IMPACT PILLARS / Cash Cows (Top-Left — Declining + High Impact):** Mature or consolidating areas with high citation influence.
* **EMERGING / QUESTION MARKS (Bottom-Right — Growing + Lower Impact):** Fast-growing areas whose citation impact is below the benchmark (or still accumulating).
* **MATURE / NICHE (Bottom-Left — Declining + Lower Impact):** Slower-growing or declining areas with below-benchmark citation impact.

---

### 2. Y-Axis: Impact Metrics (`1.0` = Benchmark Average for FWCI & Dataset-Relative)
* **Global FWCI (World Benchmark — Recommended for multi-year windows):**
  * Each paper's citations are normalized against the worldwide average for the **same Subfield + Publication Year + Document Type** (`1.0` = world average).
  * Automatically corrects for citation-age differences across publication years and discipline citation densities.
* **Dataset-Relative Impact (Internal Cohort Benchmark):**
  * Divides each group's annual mean citations by your **fetched cohort's mean citations in that same publication year** (`1.0` = cohort average).
  * Useful for differentiating titles inside an elite portfolio where almost everything exceeds the global `1.0` FWCI line.
* **Cumulative Citations / Paper (All-Time to Date):**
  * Raw total citations divided by total papers (`midline` = median of plotted bubbles).
  * ⚠️ **Caveat:** Naturally favors older publication years over recent ones (e.g., 2025–2026) because older papers have had more time to accumulate citations.

---

### 3. Editorial Note: Relative Citation Impact is NOT Journal Impact Factor (JIF)
When `Global FWCI` is selected, the vertical axis measures **field- and year-normalized relative citation performance**, not Clarivate's Journal Impact Factor:
* **FWCI is field-normalized:** A journal can achieve a high mean FWCI by outperforming expectations within lower-citation-density fields, even if its JIF is lower than a journal in a high-citation field.
* **Different windows & denominators:** JIF uses a specific 2-year citation window and citable-item denominator, whereas Mean FWCI reflects OpenAlex's paper-level normalized impact across your selected years.
* **Recent years:** Excluding the current incomplete calendar year produces much more stable growth and impact estimates.
                """
            )

        st.plotly_chart(fig_b, use_container_width=True)
        st.download_button(
            "⬇ Download Interactive BCG Matrix (HTML)",
            data=fig_b.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8"),
            file_name=f"bcg_matrix_{active_group}_{b_start}-{b_end}.html",
            mime="text/html",
        )
        b_tbl_links = attach_openalex_drilldown_urls(b_tbl, active_group, int(b_start), int(b_end), active_base_filters, keyword_query)
        st.dataframe(
            b_tbl_links,
            use_container_width=True,
            column_config={"OpenAlexURL": st.column_config.LinkColumn("OpenAlex Papers", display_text="Open in OpenAlex ↗")},
        )

        if st.button("➕ Add to report", key="add_bcg_to_report"):
            st.session_state.report_items.append({
                "chart_type": "bcg_matrix",
                "title": f"Strategic Portfolio Matrix: {active_group} ({int(b_start)}–{int(b_end)} | {b_impact})",
                "figure": fig_b.to_dict(),
                "table": b_tbl_links.copy(),
                "parameters": {
                    "Group by": active_group,
                    "Impact Y-axis": b_impact,
                    "Growth X-axis": b_growth,
                    "Years": f"{int(b_start)}–{int(b_end)}",
                    "Min papers": int(b_min),
                    "Max bubbles": int(b_topn),
                },
            })
            st.success("Strategic Matrix added to the report.")


with tab_h2h:
    from plotly.subplots import make_subplots

    st.subheader(f"⚔️ Head-to-Head Comparison ({active_group})")

    # Rank available groups by total papers so the largest/most relevant appear first
    grp_totals = (
        agg_df.groupby("Group", as_index=False)["Papers"]
        .sum()
        .sort_values("Papers", ascending=False)
    )
    all_groups = grp_totals["Group"].tolist()

    if len(all_groups) < 2:
        st.info("Need at least 2 groups in the aggregated dataset to run a head-to-head comparison.")
    else:
        c_sel, c_yr1, c_yr2 = st.columns([3, 1, 1])
        picked_groups = c_sel.multiselect(
            f"Select 2 to 8 {active_group}s to compare",
            options=all_groups,
            default=all_groups[: min(4, len(all_groups))],
            max_selections=8,
            key="h2h_groups",
        )
        h_start = c_yr1.number_input("Start year", y_min, y_max, y_min, 1, key="h2h_start")
        h_end = c_yr2.number_input("End year", y_min, y_max, default_end, 1, key="h2h_end")

        if len(picked_groups) < 2:
            st.warning("Select at least 2 items above to compare trajectories.")
        else:
            h_years = list(range(int(h_start), int(h_end) + 1)) if int(h_end) >= int(h_start) else [int(h_start)]
            span = max(int(h_end) - int(h_start), 1)

            # Cohort denominator per year (across all fetched groups) for Portfolio Share %
            cohort_yr = (
                agg_df[agg_df["PublicationYear"].isin(h_years)]
                .groupby("PublicationYear")["Papers"]
                .sum()
                .reindex(h_years, fill_value=0)
            )

            sub_df = agg_df[
                (agg_df["Group"].isin(picked_groups)) & (agg_df["PublicationYear"].isin(h_years))
            ].copy()

            has_fwci = sub_df["MeanFWCI"].notna().any()
            n_rows = 2
            subplot_titles = (
                "Annual Paper Volume",
                "Portfolio Share (% of Fetched Cohort)",
                "Mean Citations / Paper",
                "Mean Global FWCI (1.0 = World Avg)" if has_fwci else "Cumulative Citations",
            )

            fig_h2h = make_subplots(
                rows=n_rows,
                cols=2,
                subplot_titles=subplot_titles,
                shared_xaxes=True,
                vertical_spacing=0.14,
                horizontal_spacing=0.08,
            )

            palette = px.colors.qualitative.Bold + px.colors.qualitative.Safe
            summary_rows = []

            for idx, grp_name in enumerate(picked_groups):
                color = palette[idx % len(palette)]
                g_df = (
                    sub_df[sub_df["Group"] == grp_name]
                    .set_index("PublicationYear")
                    .reindex(h_years)
                )

                papers = g_df["Papers"].fillna(0).astype(int)
                shares = np.where(cohort_yr.values > 0, (papers.values / cohort_yr.values) * 100.0, 0.0)
                mean_cit = g_df["MeanCitations"].astype(float)
                mean_fwci = g_df["MeanFWCI"].astype(float)
                cit_sum = g_df["CitationsSum"].fillna(0).astype(float)

                # 1. Volume
                fig_h2h.add_trace(
                    pgo.Scatter(
                        x=h_years, y=papers.values, name=grp_name, legendgroup=grp_name,
                        mode="lines+markers", line=dict(color=color, width=2.5),
                        hovertemplate=f"<b>{grp_name}</b><br>Year: %{{x}}<br>Papers: %{{y:,}}<extra></extra>",
                    ),
                    row=1, col=1,
                )
                # 2. Portfolio Share %
                fig_h2h.add_trace(
                    pgo.Scatter(
                        x=h_years, y=shares, name=grp_name, legendgroup=grp_name, showlegend=False,
                        mode="lines+markers", line=dict(color=color, width=2.5),
                        hovertemplate=f"<b>{grp_name}</b><br>Year: %{{x}}<br>Share: %{{y:.2f}}%<extra></extra>",
                    ),
                    row=1, col=2,
                )
                # 3. Mean Citations
                fig_h2h.add_trace(
                    pgo.Scatter(
                        x=h_years, y=mean_cit.values, name=grp_name, legendgroup=grp_name, showlegend=False,
                        mode="lines+markers", line=dict(color=color, width=2.5),
                        hovertemplate=f"<b>{grp_name}</b><br>Year: %{{x}}<br>Mean Citations: %{{y:.2f}}<extra></extra>",
                    ),
                    row=2, col=1,
                )
                # 4. Mean FWCI (or Total Citations fallback if FWCI wasn't fetched)
                if has_fwci:
                    fig_h2h.add_trace(
                        pgo.Scatter(
                            x=h_years, y=mean_fwci.values, name=grp_name, legendgroup=grp_name, showlegend=False,
                            mode="lines+markers", line=dict(color=color, width=2.5),
                            hovertemplate=f"<b>{grp_name}</b><br>Year: %{{x}}<br>Mean FWCI: %{{y:.2f}}<extra></extra>",
                        ),
                        row=2, col=2,
                    )
                else:
                    fig_h2h.add_trace(
                        pgo.Scatter(
                            x=h_years, y=cit_sum.values, name=grp_name, legendgroup=grp_name, showlegend=False,
                            mode="lines+markers", line=dict(color=color, width=2.5),
                            hovertemplate=f"<b>{grp_name}</b><br>Year: %{{x}}<br>Total Citations: %{{y:,.0f}}<extra></extra>",
                        ),
                        row=2, col=2,
                    )

                # Summary KPIs across the chosen window
                n_tot = int(papers.sum())
                n_0, n_1 = int(papers.iloc[0]), int(papers.iloc[-1])
                cagr_val = ((n_1 + 1.0) / (n_0 + 1.0)) ** (1.0 / span) - 1.0
                tot_cit_val = int(cit_sum.sum())
                w_mean_cit = (tot_cit_val / n_tot) if n_tot > 0 else np.nan
                valid_f = g_df.dropna(subset=["MeanFWCI"])
                w_fwci = (
                    float((valid_f["MeanFWCI"] * valid_f["Papers"]).sum() / valid_f["Papers"].sum())
                    if not valid_f.empty and valid_f["Papers"].sum() > 0
                    else np.nan
                )

                summary_rows.append({
                    "Group": grp_name,
                    "TotalPapers": n_tot,
                    f"Papers ({int(h_start)})": n_0,
                    f"Papers ({int(h_end)})": n_1,
                    "Delta": n_1 - n_0,
                    "CAGR (sm=1)": round(cagr_val, 4),
                    "TotalCitations": tot_cit_val,
                    "MeanCitations": round(w_mean_cit, 2) if pd.notna(w_mean_cit) else np.nan,
                    "MeanFWCI": round(w_fwci, 2) if pd.notna(w_fwci) else np.nan,
                })

            if has_fwci:
                fig_h2h.add_hline(y=1.0, line_dash="dash", line_color="gray", opacity=0.6, row=2, col=2)

            fig_h2h.update_xaxes(dtick=1)
            fig_h2h.update_yaxes(ticksuffix="%", row=1, col=2)
            fig_h2h.update_layout(
                height=720,
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
                margin=dict(t=80, l=20, r=20, b=20),
            )

            st.plotly_chart(fig_h2h, use_container_width=True)

            h2h_summary_df = pd.DataFrame(summary_rows)
            st.dataframe(h2h_summary_df, use_container_width=True)

            if st.button("➕ Add to report", key="add_h2h_to_report"):
                st.session_state.report_items.append({
                    "chart_type": "head_to_head",
                    "title": f"Head-to-Head Comparison: {', '.join(picked_groups[:3])}{'...' if len(picked_groups) > 3 else ''} ({int(h_start)}–{int(h_end)})",
                    "figure": fig_h2h.to_dict(),
                    "table": h2h_summary_df.copy(),
                    "parameters": {
                        "Group by": active_group,
                        "Compared items": ", ".join(picked_groups),
                        "Years": f"{int(h_start)}–{int(h_end)}",
                    },
                })
                st.success("Head-to-Head comparison added to the report.")

with tab_cohort_h2h:
    st.subheader("⚖️ Head-to-Head Cohort Comparison")
    st.caption("Compare two journals, publishers, countries, topics, or time periods side-by-side across topics.")

    r1c1, r1c2, r1c3 = st.columns(3)
    h2h_dim = r1c1.selectbox("1. Dimension to compare", list(H2H_DIM_FIELD_MAP.keys()), index=0, key="ch2h_dim")

    cohort_options: Dict[str, str] = {}
    if h2h_dim == "JournalOrVenue":
        cohort_options.update(st.session_state.selected_journals)
        if active_group == "JournalOrVenue":
            for _, r in agg_df[["GroupID", "Group"]].drop_duplicates().iterrows():
                cohort_options.setdefault(r["GroupID"], r["Group"])
        j_h2h_search = r1c1.text_input("Quick-search journal for A/B", value="", key="ch2h_jsearch")
        if j_h2h_search.strip():
            for s in find_sources_by_name(j_h2h_search, api_key=api_key, mailto=mailto, max_results=15):
                if s.get("id"):
                    cohort_options[source_id_short(s["id"])] = s.get("display_name")
    elif h2h_dim == "Publisher":
        cohort_options.update(st.session_state.selected_publishers_basket)
        if active_group == "Publisher":
            for _, r in agg_df[["GroupID", "Group"]].drop_duplicates().iterrows():
                cohort_options.setdefault(r["GroupID"], r["Group"])
        p_h2h_search = r1c1.text_input("Quick-search publisher for A/B", value="", key="ch2h_psearch")
        if p_h2h_search.strip():
            for p in find_publishers_by_name(p_h2h_search, api_key=api_key, mailto=mailto):
                if p.get("id"):
                    cohort_options[source_id_short(p["id"])] = p.get("display_name")
    elif h2h_dim in ("Country (any author)", "CorrespondingAuthorCountry"):
        cohort_options = dict(COUNTRIES)
    elif h2h_dim == "PublicationYear":
        cohort_options = {str(y): str(y) for y in range(int(year_from_val), int(year_to_val) + 1)}
    elif h2h_dim in ("Domain", "Field", "Subfield", "PrimaryTopic") and not topics_tax_df.empty:
        col_map = {
            "Domain": ("domain_id", "domain"),
            "Field": ("field_id", "field"),
            "Subfield": ("subfield_id", "subfield"),
            "PrimaryTopic": ("topic_id", "topic"),
        }
        id_c, nm_c = col_map[h2h_dim]
        sub_tax = topics_tax_df[[id_c, nm_c]].drop_duplicates(id_c).sort_values(nm_c)
        if active_group == h2h_dim:
            for _, r in agg_df[["GroupID", "Group"]].drop_duplicates().iterrows():
                cohort_options[r["GroupID"]] = r["Group"]
        for _, r in sub_tax.iterrows():
            cohort_options.setdefault(r[id_c], r[nm_c])

    opt_keys = list(cohort_options.keys())
    if len(opt_keys) < 2:
        st.info("Select/search at least 2 items (e.g., pin 2 journals in the sidebar or use the quick-search box above).")
    else:
        cohort_a_id = r1c2.selectbox("Cohort A (Left side)", opt_keys, index=0, format_func=lambda k: cohort_options[k], key="ch2h_a")
        cohort_b_id = r1c3.selectbox("Cohort B (Right side)", opt_keys, index=min(1, len(opt_keys) - 1), format_func=lambda k: cohort_options[k], key="ch2h_b")

        r2c1, r2c2, r2c3, r2c4 = st.columns([1.2, 1.2, 1.4, 1.0])
        h2h_y = r2c1.selectbox("2. Y-axis grouping", list(H2H_Y_GROUP_MAP.keys()), index=0, key="ch2h_y")
        h2h_stack = r2c2.selectbox("3. Bar breakdown (stack)", list(H2H_STACK_MAP.keys()), index=0, key="ch2h_stack")
        scale_options = (
            ["Head-to-Head Row Share (A + B = 100%)", "Share of Each Cohort (%)", "Absolute Paper Counts"]
            if h2h_stack == "None (Total Volume)"
            else [
                "100% Stacked (Each Side = 100%)",
                "Head-to-Head Row Share (A + B = 100%)",
                "Share of Each Cohort (%)",
                "Absolute Paper Counts",
            ]
        )
        h2h_scale = r2c3.selectbox("4. X-axis scale", scale_options, index=0, key="ch2h_scale")
        h2h_max_y = r2c4.number_input("Max Y-axis groups", 5, 60, 25, 5, key="ch2h_maxy")


        if st.button("⚖️ Run Cohort Comparison (~4–10 credits)", type="primary", key="run_ch2h"):
            gb_field_h2h = H2H_DIM_FIELD_MAP[h2h_dim]
            filt_a = f"{gb_field_h2h}:{cohort_a_id}"
            filt_b = f"{gb_field_h2h}:{cohort_b_id}"
            if h2h_dim == "CorrespondingAuthorCountry":
                filt_a = f"authorships.institutions.country_code:{cohort_a_id},authorships.is_corresponding:true"
                filt_b = f"authorships.institutions.country_code:{cohort_b_id},authorships.is_corresponding:true"

            current_base = build_base_filters(
                source_ids=selected_source_ids or None,
                domain_ids=domain_ids or None,
                field_ids=field_ids or None,
                subfield_ids=subfield_ids or None,
                primary_topic_ids=primary_topic_ids or None,
                work_types=work_types or None,
                countries=countries or None,
                corresponding_only=corresponding_only,
                publisher_ids=publisher_ids or None,
                require_abstract=require_abstract,
                require_doi=require_doi,
                strict_primary_taxonomy=strict_primary_tax,
            )
            with st.spinner("Fetching cohort breakdowns from OpenAlex..."):
                df_a = fetch_h2h_cohort_breakdown(
                    filt_a, current_base, int(year_from_val), int(year_to_val),
                    h2h_y, h2h_stack, keyword_query, api_key, mailto, include_xpac, float(sleep_s),
                )
                df_b = fetch_h2h_cohort_breakdown(
                    filt_b, current_base, int(year_from_val), int(year_to_val),
                    h2h_y, h2h_stack, keyword_query, api_key, mailto, include_xpac, float(sleep_s),
                )
                st.session_state["ch2h_result"] = {
                    "df_a": df_a,
                    "df_b": df_b,
                    "label_a": cohort_options[cohort_a_id],
                    "label_b": cohort_options[cohort_b_id],
                    "y_label": h2h_y,
                    "stack_label": h2h_stack,
                }
        ch2h_res = st.session_state.get("ch2h_result")
        if ch2h_res and (not ch2h_res["df_a"].empty or not ch2h_res["df_b"].empty):
            df_a = ch2h_res["df_a"].copy()
            df_b = ch2h_res["df_b"].copy()
            lbl_a = ch2h_res["label_a"]
            lbl_b = ch2h_res["label_b"]
            y_lbl = ch2h_res["y_label"]
            stk_lbl = ch2h_res["stack_label"]

            comb = pd.concat([df_a.assign(Cohort="A"), df_b.assign(Cohort="B")], ignore_index=True)
            top_y = (
                comb.groupby("YGroup")["Papers"]
                .sum()
                .sort_values(ascending=False)
                .head(int(h2h_max_y))
                .index.tolist()
            )
            top_y_rev = top_y[::-1]

            piv_a = df_a.pivot_table(index="YGroup", columns="Stack", values="Papers", aggfunc="sum", fill_value=0).reindex(top_y_rev, fill_value=0)
            piv_b = df_b.pivot_table(index="YGroup", columns="Stack", values="Papers", aggfunc="sum", fill_value=0).reindex(top_y_rev, fill_value=0)
            all_stacks = sorted(set(piv_a.columns).union(piv_b.columns))
            piv_a = piv_a.reindex(columns=all_stacks, fill_value=0)
            piv_b = piv_b.reindex(columns=all_stacks, fill_value=0)

            tot_a_per_row = piv_a.sum(axis=1)
            tot_b_per_row = piv_b.sum(axis=1)
            row_comb = (tot_a_per_row + tot_b_per_row).replace(0, np.nan)
            cohort_a_grand = max(int(df_a["Papers"].sum()), 1)
            cohort_b_grand = max(int(df_b["Papers"].sum()), 1)

            if h2h_scale == "100% Stacked (Each Side = 100%)":
                plot_a = piv_a.div(tot_a_per_row.replace(0, np.nan), axis=0).fillna(0) * 100.0
                plot_b = piv_b.div(tot_b_per_row.replace(0, np.nan), axis=0).fillna(0) * 100.0
                x_suffix = "%"
                x_range = [-100, 100]
            elif h2h_scale == "Head-to-Head Row Share (A + B = 100%)":
                plot_a = piv_a.div(row_comb, axis=0).fillna(0) * 100.0
                plot_b = piv_b.div(row_comb, axis=0).fillna(0) * 100.0
                x_suffix = "%"
                x_range = [-100, 100]
            elif h2h_scale == "Share of Each Cohort (%)":
                plot_a = (piv_a / cohort_a_grand) * 100.0
                plot_b = (piv_b / cohort_b_grand) * 100.0
                x_suffix = "%"
                max_x = max(plot_a.sum(axis=1).max(), plot_b.sum(axis=1).max(), 1.0) * 1.1
                x_range = [-max_x, max_x]
            else:
                plot_a = piv_a.astype(float)
                plot_b = piv_b.astype(float)
                x_suffix = ""
                max_x = max(plot_a.sum(axis=1).max(), plot_b.sum(axis=1).max(), 1.0) * 1.1
                x_range = [-max_x, max_x]


            fig_ch2h = pgo.Figure()
            stack_colors = px.colors.qualitative.Set2 + px.colors.qualitative.Plotly
            br = "\u003cbr\u003e"

            for s_idx, stk in enumerate(all_stacks):
                col_hex = stack_colors[s_idx % len(stack_colors)]
                fig_ch2h.add_trace(
                    pgo.Bar(
                        y=top_y_rev,
                        x=-plot_a[stk].values,
                        name=f"{stk} ({lbl_a})",
                        orientation="h",
                        marker_color=col_hex,
                        customdata=np.column_stack([piv_a[stk].values, plot_a[stk].values]),
                        hovertemplate=(
                            f"<b>{lbl_a}</b> — {stk}{br}"
                            f"%{{y}}{br}"
                            f"Papers: %{{customdata[0]:,}}{br}"
                            f"Value: %{{customdata[1]:.1f}}{x_suffix}<extra></extra>"
                        ),
                    )
                )
                fig_ch2h.add_trace(
                    pgo.Bar(
                        y=top_y_rev,
                        x=plot_b[stk].values,
                        name=f"{stk} ({lbl_b})",
                        orientation="h",
                        marker_color=col_hex,
                        marker_pattern_shape="/" if len(all_stacks) > 1 else "",
                        customdata=np.column_stack([piv_b[stk].values, plot_b[stk].values]),
                        hovertemplate=(
                            f"<b>{lbl_b}</b> — {stk}{br}"
                            f"%{{y}}{br}"
                            f"Papers: %{{customdata[0]:,}}{br}"
                            f"Value: %{{customdata[1]:.1f}}{x_suffix}<extra></extra>"
                        ),
                    )
                )

            fig_ch2h.add_vline(x=0, line_width=1.5, line_color="black")
            fig_ch2h.update_layout(
                barmode="relative",
                title=f"← {lbl_a}  |  {lbl_b} →{br}<sup>Grouped by {y_lbl} | Stacked by {stk_lbl} ({h2h_scale})</sup>",
                xaxis=dict(range=x_range, title=h2h_scale),
                yaxis=dict(title=y_lbl),
                height=max(520, 28 * len(top_y_rev) + 180),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=90, b=40),
            )
            st.plotly_chart(fig_ch2h, use_container_width=True)

            comp_tbl = pd.DataFrame({y_lbl: top_y})
            for stk in all_stacks:
                comp_tbl[f"{lbl_a} | {stk} (N)"] = piv_a.reindex(top_y)[stk].values
                comp_tbl[f"{lbl_b} | {stk} (N)"] = piv_b.reindex(top_y)[stk].values
            comp_tbl[f"{lbl_a} Total"] = tot_a_per_row.reindex(top_y).values
            comp_tbl[f"{lbl_b} Total"] = tot_b_per_row.reindex(top_y).values
            st.dataframe(comp_tbl, use_container_width=True)

            if st.button("➕ Add to report", key="add_ch2h_to_report"):
                st.session_state.report_items.append({
                    "chart_type": "cohort_head_to_head",
                    "title": f"Head-to-Head Cohort: {lbl_a} vs {lbl_b} (by {y_lbl})",
                    "figure": fig_ch2h.to_dict(),
                    "table": comp_tbl.copy(),
                    "parameters": {
                        "Cohort A": lbl_a,
                        "Cohort B": lbl_b,
                        "Y-axis grouping": y_lbl,
                        "Stack breakdown": stk_lbl,
                        "Scale": h2h_scale,
                        "Years": f"{int(year_from_val)}–{int(year_to_val)}",
                    },
                })
                st.success("Cohort comparison added to the report.")


with tab_data:
    st.dataframe(agg_df.sort_values(["PublicationYear", "Papers"], ascending=[False, False]), use_container_width=True)
   
    ####
    sorted_agg = agg_df.sort_values(["PublicationYear", "Papers"], ascending=[False, False])
    st.dataframe(sorted_agg, use_container_width=True)
    st.download_button("⬇ Download Aggregated CSV", sorted_agg.to_csv(index=False).encode("utf-8"), f"openalex_agg_{active_group}_{y_min}-{y_max}.csv", "text/csv")
    if st.button("➕ Add table to report", key="add_data_to_report"):
        st.session_state.report_items.append({
            "chart_type": "aggregated_table",
            "title": f"Aggregated Year-by-Year Data ({active_group}, {y_min}–{y_max})",
            "figure": None,
            "table": sorted_agg.copy(),
            "parameters": {
                "Group by": active_group,
                "Years": f"{y_min}–{y_max}",
                "Total rows": len(sorted_agg),
            },
        })
        st.success("Aggregated table added to the report.")
    #######

with tab_report:
    import html as report_html_escape
    import re as report_re
    import plotly.graph_objects as report_go
    from plotly.io import to_html as report_plotly_to_html

    st.subheader("📋 Report Builder")
    st.text_input(
        "Report title",
        key="report_title",
        placeholder="e.g. Macro Portfolio Landscape: Molecular Biology (2023–2025)",
    )
    st.text_area(
        "Notes / context",
        key="report_notes",
        height=160,
        placeholder="Summarize query filters, portfolio scope, key takeaways, or editorial recommendations.",
    )

    query_meta = st.session_state.get("query_metadata", {})
    include_query_meta = False
    if query_meta:
        include_query_meta = st.checkbox(
            "Include active OpenAlex query filters in report header",
            value=True,
            key="include_query_meta_chk",
        )
        if include_query_meta:
            with st.expander("🔎 Query filter metadata (will appear at top of report)", expanded=True):
                meta_lines = [f"- **{k}:** {v}" for k, v in query_meta.items()]
                st.markdown("\n".join(meta_lines))


    report_items = st.session_state.get("report_items", [])
    st.caption(f"Items in report: {len(report_items)}")

    if not report_items:
        st.info("No items added yet. Click **➕ Add to report** in any tab to build your report.")
    else:
        for item_index, item in enumerate(report_items):
            h_col, btn_col = st.columns([0.85, 0.15])
            h_col.markdown(f"### {item_index + 1}. {item.get('title', 'Chart')}")
            if btn_col.button("🗑️ Remove", key=f"rm_report_item_{item_index}"):
                st.session_state.report_items.pop(item_index)
                st.rerun()

            parameters = item.get("parameters", {})
            if parameters:
                st.caption(" | ".join(f"{name}: {value}" for name, value in parameters.items()))

            figure_data = item.get("figure")
            if figure_data:
                st.plotly_chart(
                    report_go.Figure(figure_data),
                    use_container_width=True,
                    key=f"report_chart_{item_index}",
                )

            table_data = item.get("table")
            if isinstance(table_data, pd.DataFrame) and not table_data.empty:
                with st.expander("View underlying data table", expanded=False):
                    st.dataframe(table_data, use_container_width=True)

        # Build self-contained HTML report
        report_title_value = st.session_state.get("report_title", "").strip() or "Macro Portfolio Report"
        report_notes_value = st.session_state.get("report_notes", "").strip()

        report_parts = [
            "<!doctype html><html><head><meta charset='utf-8'>",
            f"<title>{report_html_escape.escape(report_title_value)}</title>",
            "<style>"
            "body{font-family:Arial,sans-serif;max-width:1500px;margin:32px auto;padding:0 24px;color:#222}"
            "h1{margin-bottom:8px}"
            "h2{margin-top:42px;border-top:1px solid #ddd;padding-top:24px}"
            ".notes{white-space:pre-wrap;background:#f6f7f9;padding:14px 16px;border-radius:8px;margin:16px 0 28px}"
            ".params{color:#555;font-size:14px;margin:8px 0 16px}"
            ".table-wrap{max-height:480px;overflow:auto;margin:18px 0 36px;border:1px solid #ddd}"
            "table{border-collapse:collapse;width:100%;font-size:13px}"
            "th,td{border:1px solid #ddd;padding:6px 8px;text-align:left}"
            "th{background:#f2f3f5;position:sticky;top:0}"
            "</style></head><body>",
            f"<h1>{report_html_escape.escape(report_title_value)}</h1>",
        ]
        if report_notes_value:
            report_parts.append(f"<div class='notes'>{report_html_escape.escape(report_notes_value)}</div>")

        if include_query_meta and query_meta:
            meta_rows_html = "".join(
                f"<div><strong>{report_html_escape.escape(str(k))}:</strong> "
                f"{report_html_escape.escape(str(v))}</div>"
                for k, v in query_meta.items()
            )
            report_parts.append(
                "<div class='notes' style='background:#eef4fb;border-left:4px solid #3b82f6;font-size:13.5px;line-height:1.55;'>"
                "<div style='font-weight:bold;margin-bottom:6px;color:#1e3a8a;'>OpenAlex Query Scope & Filters</div>"
                f"{meta_rows_html}</div>"
            )


        plotly_js_added = False
        for export_index, export_item in enumerate(report_items):
            export_title = export_item.get("title", f"Item {export_index + 1}")
            report_parts.append(f"<h2>{export_index + 1}. {report_html_escape.escape(str(export_title))}</h2>")

            export_params = export_item.get("parameters", {})
            if export_params:
                params_text = " | ".join(f"{k}: {v}" for k, v in export_params.items())
                report_parts.append(f"<div class='params'>{report_html_escape.escape(params_text)}</div>")

            export_figure = export_item.get("figure")
            if export_figure:
                fig_obj = report_go.Figure(export_figure)
                report_parts.append(report_plotly_to_html(
                    fig_obj,
                    full_html=False,
                    include_plotlyjs="cdn" if not plotly_js_added else False,
                ))
                plotly_js_added = True

            export_table = export_item.get("table")
            if isinstance(export_table, pd.DataFrame) and not export_table.empty:
                report_parts.append("<div class='table-wrap'>")
                report_parts.append(export_table.to_html(index=False, border=0, escape=True))
                report_parts.append("</div>")

        report_parts.append("</body></html>")
        complete_report_html = "\n".join(report_parts)

        safe_report_name = report_re.sub(r"[^A-Za-z0-9._-]+", "_", report_title_value).strip("._") or "macro_report"
        c_dl, c_clr = st.columns([3, 1])
        c_dl.download_button(
            "⬇ Download self-contained report (HTML)",
            data=complete_report_html.encode("utf-8"),
            file_name=f"{safe_report_name}.html",
            mime="text/html",
            type="primary",
            key="download_report_html",
        )
        if c_clr.button("Clear all items", key="clear_report"):
            st.session_state.report_items = []
            st.rerun()
