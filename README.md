! Known issue which I need to fix !

Corresponding author tickbox :

This is wrong - it does not count genuine corresponding-author country counts.

The current query combines:

authorships.institutions.country_code:XX
authorships.is_corresponding:true/false

However, they are combined with AND at the work level, not at the author level!

Consider a query 
authorships.institutions.country_code:DE
authorships.is_corresponding:true

And consider a  paper with:

Author	  Country	  Corresponding
Author A	Germany	  No
Author B	USA	      Yes

Both filters are satisfied by the paper, even though its corresponding author is American.

The documentation establishes the work-level AND semantics, but does not explicitly demonstrate this exact cross-authorship case. 

Maybe I need to do it like in AlexSmart

*****
# AlexAggregate
# ⚡ OpenAlex Macro Portfolio Explorer

A Streamlit web application for macro-level bibliometric and research portfolio analysis powered by the [OpenAlex API](https://openalex.org). 

By leveraging OpenAlex's server-side `group_by` aggregation, this tool scans millions of scholarly works across years, publishers, journals, and research taxonomies in just a handful of API credits—eliminating the need to download massive raw datasets locally.

---

## ✨ Key Features

### 1. Low-Credit Server-Side Aggregation
* **Group By Dimensions:** Aggregate works by **Primary Topic**, **Subfield**, **Field**, **Domain**, **Journal / Venue**, or **Publisher** (`publisher_lineage`).
* **Granular Filtering:** Filter by publication year range, Boolean/keyword search queries, work types (`article`, `review`, `preprint`, etc.), author countries (all authors or corresponding authors only), specific journals, publishers, or taxonomy levels.
* **Taxonomy Scope Control:** Toggle between **Strict Primary Topic** matching (`primary_topic.*`, preventing cross-disciplinary spillover) and **Cross-Disciplinary Overlap** (`topics.*`, matching any of a paper's top 3 assigned topics).
* **Live Credit Tracking:** Tracks `X-RateLimit-Credits-Used` in real time during your session.

### 2. Interactive Analytical Views
* **🌱 Growth Treemap:** Multi-level hierarchical treemaps (`Domain → Field → Subfield → PrimaryTopic`) where parent nodes compute **true aggregated CAGR** from summed start/end counts rather than averaging child percentages. Includes outlier-resistant percentile and manual color clipping.
* **💥 Impact Treemap:** Visualize citation performance across entities using **Global FWCI** (Field-Weighted Citation Impact), **Dataset-Relative Impact** (normalized against your fetched cohort), or **Cumulative Citations per Paper**.
* **🎯 BCG-Style Strategic Matrix:** Bubble scatter plot mapping growth (`CAGR`, `ShareSlope`, or `CountSlope`) against impact (`MeanFWCI`, `DatasetRelImpact`, or `MeanCitations`), colored by impact trajectory slope and segmented into four strategic quadrants (*Stars*, *Impact Pillars*, *Emerging / Question Marks*, and *Mature / Niche*).
* **⚔️ Head-to-Head Trajectory Comparison:** Compare 2 to 8 entities side-by-side across four synchronized time-series charts: Annual Paper Volume, Portfolio Share (%), Mean Citations/Paper, and Mean Global FWCI.
* **⚖️ Head-to-Head Cohort Comparison:** Run targeted A vs. B diverging bar comparisons between any two journals, publishers, countries, topics, or years—broken down by topic/field and stacked by **Work Type**, **True Publisher OA** (`gold`/`hybrid`/`diamond`), **OA Status**, or **Publication Year**.
* **📄 Direct OpenAlex Drill-Downs:** Every summary table includes clickable `Open in OpenAlex ↗` links pre-populated with your exact active filters so you can inspect the underlying papers in the OpenAlex web UI.

### 3. Self-Contained HTML Report Builder
* Pin any chart and its underlying data table from any tab into a session report queue.
* Add custom titles, editorial notes, and automatic query-filter metadata headers.
* Export everything as a single, portable, interactive **HTML report** (`report.html`) with embedded Plotly charts and sticky-header data tables.

---

## 🚀 Quickstart

### Prerequisites
* Python 3.10+
* An optional [OpenAlex API key](https://openalex.org) (recommended for higher rate limits and daily credit allowances) or contact email (`mailto`) for the polite pool.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd openalex-macro-portfolio
   ```

2. **Install dependencies:**
   ```bash
   pip install streamlit pandas numpy requests plotly
   ```

3. **Run the application:**
   ```bash
   streamlit run stAlexAggregate_corrected_new.py
   ```

---

## 📊 Understanding the Metrics

| Metric | Definition |
| :--- | :--- |
| **CAGR** | Compound Annual Growth Rate between `start_year` and `end_year`, calculated with configurable additive smoothing (`sm`) to prevent division-by-zero on emerging topics: `((N_end + sm) / (N_start + sm))^(1 / span) - 1`. |
| **Global FWCI** | OpenAlex's Field-Weighted Citation Impact (`1.0` = worldwide average for the same Subfield, Publication Year, and Document Type). |
| **Dataset-Relative Impact** | Each group's annual mean citations divided by the fetched cohort's mean citations in that same publication year (`1.0` = cohort average). Useful when comparing elite portfolios where most entities exceed `1.0` Global FWCI. |
| **True Publisher OA** | Separates publisher-hosted Open Access (`gold`, `hybrid`, `diamond`) from repository/delayed/closed copies (`green`, `bronze`, `closed`) in Cohort Head-to-Head comparisons. |

> **Note on Recent Years:** Citation counts and FWCI for the current or most recent calendar year are naturally incomplete. Excluding the latest incomplete year in the tab year selectors yields more stable growth and impact benchmarks.

---

## 🛠️ Tech Stack
* **[Streamlit](https://streamlit.io):** UI layout, caching (`@st.cache_data`), and session state management.
* **[Plotly](https://plotly.com):** Interactive treemaps, bubble matrices, multi-panel line charts, diverging stacked bar charts, and standalone HTML exports.
* **[Pandas](https://pydata.org) & [NumPy](https://numpy.org):** Cohort pivoting, linear trend slopes, weighted averages, and CAGR calculations.
* **[OpenAlex API](https://openalex.org):** Server-side `group_by` analytics across `/works`, `/topics`, `/sources`, and `/publishers`.


