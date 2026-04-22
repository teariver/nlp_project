import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Recommendation System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

[data-testid="stSidebar"] { background: #0f1117; border-right: 1px solid #1e2530; }
[data-testid="stSidebar"] * { color: #c8d0e0 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e8eaf0 !important; }

.main { background: #080c12; }
.block-container { padding: 2rem 2.5rem; max-width: 1400px; }

.app-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #112240 100%);
    border: 1px solid #1e3a5f; border-radius: 12px;
    padding: 2rem 2.5rem; margin-bottom: 2rem;
    position: relative; overflow: hidden;
}
.app-header::before {
    content: ''; position: absolute; top: -50%; right: -20%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(0,122,255,0.06) 0%, transparent 70%);
    border-radius: 50%;
}
.app-header h1 { font-size: 1.9rem; font-weight: 600; color: #e8f4fd; margin: 0 0 0.3rem 0; letter-spacing: -0.3px; }
.app-header p  { color: #9abbd4; margin: 0; font-size: 0.9rem; font-weight: 300; }
.header-badge  {
    display: inline-block; background: rgba(0,122,255,0.12);
    border: 1px solid rgba(0,122,255,0.3); color: #4da3ff;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    padding: 3px 10px; border-radius: 20px; margin-bottom: 0.8rem; letter-spacing: 0.5px;
}

.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; }
.metric-card {
    flex: 1; background: #0d1420; border: 1px solid #1a2840;
    border-radius: 10px; padding: 1.2rem 1.5rem; position: relative; overflow: hidden;
}
.metric-card::after { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px; }
.metric-card.blue::after  { background: linear-gradient(90deg, #007aff, #0055cc); }
.metric-card.teal::after  { background: linear-gradient(90deg, #00c6a2, #009e88); }
.metric-card.amber::after { background: linear-gradient(90deg, #f5a623, #d4880e); }
.metric-card.green::after { background: linear-gradient(90deg, #30d158, #25a244); }
.metric-label  { font-size: 0.72rem; font-weight: 500; color: #7a9ab8; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.5rem; }
.metric-value  { font-family: 'IBM Plex Mono', monospace; font-size: 1.8rem; font-weight: 500; color: #e8f0fe; line-height: 1; }
.metric-sub    { font-size: 0.78rem; color: #7a9ab8; margin-top: 0.3rem; }

.segment-card {
    background: #0d1420; border: 1px solid #1a2840; border-radius: 12px;
    padding: 1.5rem 2rem; margin-bottom: 1.5rem; border-left: 4px solid #007aff;
}
.segment-card .seg-label { font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; color: #4da3ff; margin-bottom: 0.4rem; }
.segment-card .seg-name  { font-size: 1.4rem; font-weight: 600; color: #e8f4fd; margin-bottom: 0.5rem; }
.segment-card .seg-desc  { font-size: 0.88rem; color: #9abbd0; line-height: 1.6; }

.source-badge { display: inline-block; font-size: 0.72rem; padding: 2px 8px; border-radius: 4px; margin-left: 8px; font-weight: 500; }
.source-badge.existing { background: rgba(0,198,162,0.1); border: 1px solid rgba(0,198,162,0.2); color: #00c6a2; }
.source-badge.inferred { background: rgba(245,166,35,0.1); border: 1px solid rgba(245,166,35,0.2); color: #f5a623; }

.section-title {
    font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 1.2px; color: #7a9ab8; margin-bottom: 1rem;
    padding-bottom: 0.5rem; border-bottom: 1px solid #1a2840;
}

.usage-row {
    display: flex; align-items: center; padding: 0.65rem 1rem;
    border-radius: 8px; margin-bottom: 0.35rem;
    background: #0a1220; border: 1px solid #152035; gap: 1rem;
}
.usage-rank { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; color: #5a7898; width: 22px; flex-shrink: 0; }
.usage-id   { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: #4da3ff; width: 48px; flex-shrink: 0; }
.usage-name { font-size: 0.85rem; color: #a8c8e0; flex: 1; }
.usage-val  { font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; color: #7aaabf; text-align: right; flex-shrink: 0; }

.val-bar-wrap { width: 80px; height: 3px; background: #1a2840; border-radius: 2px; flex-shrink: 0; }
.val-bar      { height: 100%; border-radius: 2px; background: linear-gradient(90deg, #4a80a0, #6aaabf); }

.promo-card {
    background: #0d1420; border: 1px solid #1a2840; border-radius: 10px;
    padding: 1.2rem 1.5rem; margin-bottom: 0.75rem; position: relative; overflow: hidden;
}
.promo-card::before {
    content: ''; position: absolute; top: 0; left: 0;
    width: 3px; height: 100%; background: linear-gradient(180deg, #00c6a2, #0099cc);
}
.promo-header { display: flex; align-items: center; gap: 10px; margin-bottom: 0.5rem; }
.promo-code {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #00c6a2;
    background: rgba(0,198,162,0.08); border: 1px solid rgba(0,198,162,0.15);
    padding: 2px 8px; border-radius: 4px;
}
.promo-name { font-size: 0.95rem; font-weight: 500; color: #e0eef8; flex: 1; }
.promo-sim  { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #7a9ab8; }
.promo-desc { font-size: 0.82rem; color: #8aaabf; line-height: 1.6; }

.promo-card.business-rule { border-left-color: #f5a623; }
.promo-card.business-rule::before { background: linear-gradient(180deg, #f5a623, #d4880e); }
.note-badge { display: inline-block; font-size: 0.68rem; padding: 2px 8px; border-radius: 4px; font-weight: 600; letter-spacing: 0.4px; flex-shrink: 0; }
.note-badge.business-rule { background: rgba(245,166,35,0.1); border: 1px solid rgba(245,166,35,0.25); color: #f5a623; }
.note-badge.similarity-based { background: rgba(0,198,162,0.1); border: 1px solid rgba(0,198,162,0.2); color: #00c6a2; }
.promo-rank { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #6a8aaa; width: 22px; flex-shrink: 0; }

.sim-score {
    display: inline-flex; align-items: center; gap: 6px;
    font-family: 'IBM Plex Mono', monospace; font-size: 1rem; color: #4da3ff;
    background: rgba(0,122,255,0.06); border: 1px solid rgba(0,122,255,0.15);
    padding: 6px 14px; border-radius: 6px; margin-top: 0.5rem;
}

[data-testid="stTextInput"] input {
    background: #0d1420 !important; border: 1px solid #1a2840 !important;
    color: #e8f4fd !important; border-radius: 8px !important;
    font-family: 'IBM Plex Mono', monospace !important; font-size: 1.1rem !important; padding: 0.6rem 1rem !important;
}
[data-testid="stTextInput"] input:focus { border-color: #007aff !important; box-shadow: 0 0 0 3px rgba(0,122,255,0.15) !important; }

.stButton button {
    background: #007aff !important; color: white !important; border: none !important;
    border-radius: 8px !important; font-family: 'IBM Plex Sans', sans-serif !important;
    font-weight: 500 !important; padding: 0.5rem 2rem !important; transition: background 0.2s !important;
}
.stButton button:hover { background: #0055cc !important; }
[data-testid="stFileUploader"] { background: #0d1420; border: 1px dashed #1a2840; border-radius: 10px; padding: 1rem; }
hr { border-color: #1a2840 !important; }
.info-box { background: rgba(0,122,255,0.06); border: 1px solid rgba(0,122,255,0.15); border-radius: 8px; padding: 1rem 1.2rem; font-size: 0.85rem; color: #9abbd8; margin: 1rem 0; }
.warn-box { background: rgba(245,166,35,0.06); border: 1px solid rgba(245,166,35,0.15); border-radius: 8px; padding: 1rem 1.2rem; font-size: 0.85rem; color: #d4a040; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #080c12; }
::-webkit-scrollbar-thumb { background: #1a2840; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "models" not in st.session_state:
    st.session_state.models = {}

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_pkl(uploaded_file):
    """Load pkl với fallback encoding."""
    import tempfile, os
    data = uploaded_file.read()
    for enc in [None, "latin-1", "bytes"]:
        try:
            return pickle.loads(data) if enc is None else pickle.loads(data, encoding=enc)
        except Exception:
            continue
    try:
        import joblib
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp:
            tmp.write(data); tmp_path = tmp.name
        obj = joblib.load(tmp_path); os.unlink(tmp_path)
        return obj
    except Exception as e:
        raise ValueError(f"Không thể load pkl: {e}")


def get_cluster(customer_id, m):
    """
    Xác định cluster của KH:
    1. Có trong bảng phân khúc → lấy trực tiếp
    2. Có lịch sử GD → suy ra bằng cosine similarity với cluster centroid
    3. Không có gì → trả về None
    """
    cc  = m["customer_cluster"]
    row = cc[cc["CUS_ID"] == customer_id]
    if not row.empty:
        return int(row["cluster"].values[0]), "existing", None

    cpv  = m["customer_profile_vectors"]
    seg  = m["segment_vecs"]
    pf   = m["product_feature_cols"]
    if customer_id in cpv.index:
        cus_vec = cpv.loc[customer_id, pf].values.reshape(1, -1)
        sims    = cosine_similarity(cus_vec, seg.values)[0]
        best    = int(np.argmax(sims))
        return int(seg.index[best]), "inferred", float(sims[best])

    return None, None, None


# ── Business Rules config ─────────────────────────────────────────────────────
# Định nghĩa các nhóm ưu tiên và campaign đặc biệt tương ứng.
# Thêm/sửa entries tại đây để mở rộng business rules.
BUSINESS_RULES: dict[int, list[str]] = {
    # cluster_id → danh sách CMPN_CODE được ưu tiên chèn đầu
    1: ["VIP_001", "VIP_002"],
    2: ["PREM_010"],
    5: ["GOLD_005", "GOLD_006"],
}

def apply_business_rules(cluster_id: int, promo_meta) -> list[dict]:
    """
    Trả về danh sách các campaign ưu tiên (business_rule) cho cluster_id.
    similarity = None, note = 'business_rule'.
    """
    codes = BUSINESS_RULES.get(int(cluster_id), [])
    results = []
    for code in codes:
        if "CMPN_CODE" in promo_meta.columns:
            rows = promo_meta[promo_meta["CMPN_CODE"] == code]
            if not rows.empty:
                r = rows.iloc[0]
                results.append({
                    "program_id"  : r.name,
                    "program_code": code,
                    "program_name": r.get("CMPN_NAME", code),
                    "program_des" : r.get("CMPN_DES",  ""),
                    "similarity"  : None,
                    "note"        : "business_rule",
                })
            else:
                results.append({
                    "program_id"  : None,
                    "program_code": code,
                    "program_name": code,
                    "program_des" : "",
                    "similarity"  : None,
                    "note"        : "business_rule",
                })
    return results


def recommend_promotions(customer_id, cluster_id, m, top_n=3):
    """
    Gợi ý chương trình ưu đãi cho KH bằng cosine similarity.
    Trả về list các dict với các key:
      program_id, program_code, program_name, program_des,
      similarity (None nếu business_rule), rank, note.
    """
    cpv        = m["customer_profile_vectors"]
    seg        = m["segment_vecs"]
    pf         = m["product_feature_cols"]
    km_vecs    = m["km_vecs"]
    km_ids     = m["km_ids"]
    promo_meta = m["promo_meta"]

    # ── Bước 2: lấy vector khách hàng (cá nhân hoặc cluster centroid) ──
    if customer_id in cpv.index:
        cus_vec = cpv.loc[customer_id, pf].values.reshape(1, -1)
    elif cluster_id in seg.index:
        cus_vec = seg.loc[cluster_id].values.reshape(1, -1)
    else:
        return []

    # ── Bước 3: cosine similarity với tất cả program vectors ──
    sims    = cosine_similarity(cus_vec, km_vecs.values)[0]
    top_sim = (
        pd.Series(sims, index=km_ids)
        .sort_values(ascending=False)
        .head(top_n)
    )

    # ── Bước 4: Business Rules Override ──
    br_promos = apply_business_rules(cluster_id, promo_meta)
    br_codes  = {p["program_code"] for p in br_promos}

    # ── Bước 5: Lọc similarity ≥ 0.5, loại trùng với business_rule ──
    sim_promos = []
    for cmpn_id, sim in top_sim.items():
        if sim < 0.5:
            continue
        if cmpn_id in promo_meta.index:
            r    = promo_meta.loc[cmpn_id]
            code = r.get("CMPN_CODE", str(cmpn_id))
            if code in br_codes:
                continue
            sim_promos.append({
                "program_id"  : int(cmpn_id),
                "program_code": code,
                "program_name": r.get("CMPN_NAME", str(cmpn_id)),
                "program_des" : r.get("CMPN_DES",  ""),
                "similarity"  : round(float(sim), 4),
                "note"        : "similarity_based",
            })

    # ── Ghép: business_rule ở đầu, similarity_based tiếp theo ──
    combined = br_promos + sim_promos

    # ── Gán rank (1-based) ──
    for rank, item in enumerate(combined, start=1):
        item["rank"] = rank

    return combined


# ─────────────────────────────────────────────
# SIDEBAR — FILE UPLOAD
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📦 Import Model & Data")
    st.markdown('<div class="section-title">PKL Files (6 files)</div>', unsafe_allow_html=True)

    pkl_files = {
        "tfidf_vectorizer"        : st.file_uploader("tfidf_vectorizer.pkl",         type="pkl", key="f1"),
        "customer_profile_vectors": st.file_uploader("customer_profile_vectors.pkl",  type="pkl", key="f2"),
        "segment_vecs"            : st.file_uploader("segment_vecs.pkl",              type="pkl", key="f3"),
        "km_vecs"                 : st.file_uploader("km_vecs.pkl",                   type="pkl", key="f4"),
        "scaler"                  : st.file_uploader("scaler.pkl",                    type="pkl", key="f5"),
        "gmm"                     : st.file_uploader("gmm.pkl",                       type="pkl", key="f6"),
    }

    st.markdown('<div class="section-title" style="margin-top:1.5rem">CSV / Excel Files</div>', unsafe_allow_html=True)
    csv_files = {
        "customer_product" : st.file_uploader("_CUSTOMER_DATA.csv",               type=["csv"],        key="c1"),
        "customer_cluster" : st.file_uploader("RESULT_CUSTOMER_SEGMENTATION.csv", type=["csv"],        key="c2"),
        "product"          : st.file_uploader("DIM_PRODUCT.csv",                  type=["csv"],        key="c3"),
        "dim_segment"      : st.file_uploader("Customer_segmentation.csv",        type=["csv","xlsx"], key="c4"),
    }

    load_btn = st.button("🔄  Load All Files", use_container_width=True)

    if load_btn:
        missing = [k for k, v in {**pkl_files, **csv_files}.items() if v is None]
        if missing:
            st.warning(f"Thiếu {len(missing)} file: {', '.join(missing)}")
        else:
            with st.spinner("Đang load..."):
                try:
                    m = {}

                    # ── PKL ──
                    m["tfidf"]                    = load_pkl(pkl_files["tfidf_vectorizer"])
                    m["customer_profile_vectors"] = load_pkl(pkl_files["customer_profile_vectors"])
                    m["segment_vecs"]             = load_pkl(pkl_files["segment_vecs"])
                    m["scaler"]                   = load_pkl(pkl_files["scaler"])
                    m["gmm"]                      = load_pkl(pkl_files["gmm"])

                    km_raw          = load_pkl(pkl_files["km_vecs"])
                    m["km_vecs"]    = km_raw["km_vecs"]
                    m["km_ids"]     = km_raw["km_vecs"].index.tolist()
                    m["promo_meta"] = km_raw["promo_meta"]

                    # ── CSV / Excel ──
                    cp_raw = pd.read_csv(csv_files["customer_product"])[["CUS_ID","ID_PRODUCT","VALUE"]]
                    m["customer_product"] = (
                        cp_raw.groupby(["CUS_ID","ID_PRODUCT"], as_index=False)["VALUE"].sum()
                    )

                    m["customer_cluster"] = (
                        pd.read_csv(csv_files["customer_cluster"])[["CUS_ID","SEGMENT"]]
                        .rename(columns={"SEGMENT": "cluster"})
                    )

                    m["product"] = pd.read_csv(csv_files["product"])[["PD_DIM","PD_CODE","PD_NAME"]]

                    seg_f  = csv_files["dim_segment"]
                    seg_df = pd.read_csv(seg_f) if seg_f.name.endswith(".csv") else pd.read_excel(seg_f)
                    seg_df.columns = [c.upper() for c in seg_df.columns]
                    m["dim_segment"] = seg_df

                    tfidf_vocab = m["tfidf"].get_feature_names_out().tolist()
                    cpmat_cols  = (
                        m["customer_product"]
                        .pivot_table(index="CUS_ID", columns="ID_PRODUCT", values="VALUE",
                                     aggfunc="sum", fill_value=0)
                        .columns.tolist()
                    )
                    m["product_feature_cols"] = [c for c in tfidf_vocab if c in [str(p).lower() for p in cpmat_cols]]

                    st.session_state.models = m
                    st.success("✅ Load thành công!")
                except Exception as e:
                    st.error(f"❌ Lỗi: {e}")

    # ── Status ──
    st.markdown("---")
    loaded       = len(st.session_state.models) > 0
    status_color = "#00c6a2" if loaded else "#ff453a"
    status_text  = "Models loaded" if loaded else "No models loaded"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.8rem;color:{status_color};">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{status_color};display:inline-block"></span>'
        f'{status_text}</div>',
        unsafe_allow_html=True
    )
    if loaded:
        m_s = st.session_state.models
        st.markdown(f"""
        <div style="margin-top:1rem;font-size:0.78rem;color:#7a9ab8;line-height:2">
        👥 {len(m_s["customer_cluster"]):,} khách hàng<br>
        🏷️ {len(m_s["segment_vecs"])} clusters<br>
        📦 {len(m_s["product_feature_cols"])} danh mục chi tiêu<br>
        🎁 {len(m_s["km_ids"])} chương trình KM
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <div class="header-badge">CONTENT-BASED · TF-IDF · COSINE SIMILARITY</div>
    <h1>💳 Customer Promotion Recommendation</h1>
    <p>Phân khúc khách hàng · Phân tích hành vi chi tiêu · Đề xuất chương trình ưu đãi phù hợp nhất</p>
</div>
""", unsafe_allow_html=True)

if not st.session_state.models:
    st.markdown("""
    <div class="info-box">
        ℹ️ Vui lòng upload và load tất cả các file ở <strong>sidebar bên trái</strong> trước khi tra cứu.
    </div>""", unsafe_allow_html=True)
    st.stop()

m = st.session_state.models

# ── INPUT ROW ──
col_input, col_btn, col_top_promo = st.columns([4, 1, 1])
with col_input:
    cus_id_raw = st.text_input("Nhập Customer ID", placeholder="VD: 1008952", label_visibility="collapsed")
with col_btn:
    search_btn = st.button("🔍  Tìm kiếm", use_container_width=True)
with col_top_promo:
    top_n_promo = st.selectbox("Top N ưu đãi", [1, 2, 3, 5, 10], index=2, label_visibility="collapsed")

st.markdown("")

if search_btn and cus_id_raw.strip():
    try:
        customer_id = int(cus_id_raw.strip())
    except ValueError:
        customer_id = cus_id_raw.strip()

    with st.spinner("Đang phân tích..."):

        # ── Xác định cluster ──
        cluster_id, source, infer_sim = get_cluster(customer_id, m)
        if cluster_id is None:
            st.markdown("""
            <div class="warn-box">
                ⚠️ Không tìm thấy khách hàng này trong hệ thống.
            </div>""", unsafe_allow_html=True)
            st.stop()

        # ── Segment info ──
        seg_df  = m["dim_segment"]
        seg_row = seg_df[seg_df["SEGMENT"] == cluster_id]
        seg_name = seg_row.iloc[0]["SEGMENT_NAME"]        if not seg_row.empty else f"Cluster {cluster_id}"
        seg_desc = seg_row.iloc[0]["SEGMENT_DESCRIPTION"] if not seg_row.empty else ""

        # ── Danh mục chi tiêu KH đã dùng ──
        cp    = m["customer_product"]
        txn   = cp[cp["CUS_ID"] == customer_id].sort_values("VALUE", ascending=False)
        txn_m = txn.merge(m["product"][["PD_CODE","PD_NAME"]], left_on="ID_PRODUCT", right_on="PD_CODE", how="left")

        # ── Metrics ──
        n_txn     = len(txn)
        n_cat     = txn["ID_PRODUCT"].nunique()
        total_val = txn["VALUE"].sum()
        avg_val   = txn["VALUE"].mean() if n_txn > 0 else 0

        # ── Gợi ý KM ──
        promos = recommend_promotions(customer_id, cluster_id, m, top_n=top_n_promo)

    # ═══════════════════════════════
    # RENDER
    # ═══════════════════════════════

    source_badge = (
        '<span class="source-badge existing">✓ Phân khúc sẵn</span>'
        if source == "existing"
        else '<span class="source-badge inferred">⚡ Tự phân cụm</span>'
    )

    # Metric cards
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card blue">
            <div class="metric-label">Customer ID</div>
            <div class="metric-value" style="font-size:1.4rem">{customer_id}</div>
            <div class="metric-sub">{source_badge}</div>
        </div>
        <div class="metric-card teal">
            <div class="metric-label">Cluster</div>
            <div class="metric-value">{cluster_id}</div>
            <div class="metric-sub">{seg_name}</div>
        </div>
        <div class="metric-card amber">
            <div class="metric-label">Danh mục đã dùng</div>
            <div class="metric-value">{n_cat}</div>
            <div class="metric-sub">/ {len(m["product_feature_cols"])} danh mục</div>
        </div>
        <div class="metric-card green">
            <div class="metric-label">Tổng giá trị</div>
            <div class="metric-value" style="font-size:1.3rem">{total_val:,.1f}</div>
            <div class="metric-sub">triệu đồng · TB {avg_val:,.1f} tr/danh mục</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Segment card
    sim_html = (f'<span class="sim-score">cosine sim với cluster: {infer_sim:.4f}</span>'
                if infer_sim is not None else "")
    st.markdown(f"""
    <div class="segment-card">
        <div class="seg-label">Phân khúc khách hàng</div>
        <div class="seg-name">{seg_name}</div>
        <div class="seg-desc">{seg_desc}</div>
        {sim_html}
    </div>
    """, unsafe_allow_html=True)

    # Two columns
    col_left, col_right = st.columns([1, 1], gap="large")

    # ── Cột trái: Danh mục chi tiêu đã dùng ──
    with col_left:
        st.markdown('<div class="section-title">📋 Danh mục chi tiêu đã sử dụng</div>', unsafe_allow_html=True)
        if not txn_m.empty:
            max_val = txn_m["VALUE"].max()
            for rank, (_, row) in enumerate(txn_m.iterrows(), 1):
                name    = row["PD_NAME"] if pd.notna(row.get("PD_NAME")) else "—"
                val     = row["VALUE"]
                bar_pct = int((val / max_val) * 100) if max_val > 0 else 0
                st.markdown(f"""
                <div class="usage-row">
                    <span class="usage-rank">#{rank}</span>
                    <span class="usage-id">{row["ID_PRODUCT"]}</span>
                    <span class="usage-name">{name}</span>
                    <div class="val-bar-wrap">
                        <div class="val-bar" style="width:{bar_pct}%"></div>
                    </div>
                    <span class="usage-val">{val:,.1f} tr</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">Không có dữ liệu chi tiêu.</div>', unsafe_allow_html=True)

    # ── Cột phải: Chương trình ưu đãi gợi ý ──
    with col_right:
        st.markdown(f'<div class="section-title">🎁 Top {top_n_promo} chương trình ưu đãi phù hợp</div>', unsafe_allow_html=True)
        if promos:
            for p in promos:
                des      = (p["program_des"][:120] + "...") if len(p.get("program_des","")) > 120 else p.get("program_des","")
                note     = p.get("note", "similarity_based")
                rank     = p.get("rank", "—")
                sim_val  = p.get("similarity")
                sim_text = f"sim={sim_val:.4f}" if sim_val is not None else "business rule"
                card_cls = "promo-card business-rule" if note == "business_rule" else "promo-card"
                note_cls = "business-rule" if note == "business_rule" else "similarity-based"
                note_lbl = "🏷 Business Rule" if note == "business_rule" else "📐 Similarity"
                st.markdown(f"""
                <div class="{card_cls}">
                    <div class="promo-header">
                        <span class="promo-rank">#{rank}</span>
                        <span class="promo-code">{p["program_code"]}</span>
                        <span class="promo-name">{p["program_name"]}</span>
                        <span class="note-badge {note_cls}">{note_lbl}</span>
                        <span class="promo-sim">{sim_text}</span>
                    </div>
                    <div class="promo-desc">{des}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div class="warn-box">Chưa có gợi ý ưu đãi.</div>', unsafe_allow_html=True)

elif search_btn:
    st.markdown('<div class="warn-box">⚠️ Vui lòng nhập Customer ID.</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;">
        <div style="font-size:3rem;margin-bottom:1rem;opacity:0.3">💳</div>
        <div style="font-size:1rem;color:#7a9ab8;font-weight:500">Nhập Customer ID để tra cứu</div>
        <div style="font-size:0.82rem;color:#5a7898;margin-top:0.5rem">
            Hệ thống phân tích hành vi chi tiêu và đề xuất chương trình ưu đãi phù hợp nhất
        </div>
    </div>
    """, unsafe_allow_html=True)