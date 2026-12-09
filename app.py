"""Streamlit interface for the Smart Agri RAG prototype.

Addresses Section 4 & 10 UI requirements:
- Collects crop, district, agro-ecological zone, irrigation regime, season, and language.
- Supports offline-first operation (cached embeddings + local Ollama or extractive mode).
- Never silently treats default placeholder numbers as farmer-supplied facts;
  field measurements for CatBoost are explicitly opt-in and nullable.
- Detects and warns about conflicts between sidebar selections and question text.
- Separates agronomic guidance, CatBoost planning estimates (with calibrated
  synthetic intervals), missing-input notices, and retrieved source citations.
"""

import streamlit as st

from config import OFFLINE_MODE, SUPPORTED_CROPS, SUPPORTED_LANGUAGES
from rag_pipeline import answer_question, detect_context_conflicts, get_backend_status
from yield_model_service import model_available

st.set_page_config(
    page_title="Smart Agri RAG",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌱 Smart Agri RAG Advisory System")
st.caption(
    "Retrieval-augmented agricultural decision support combining approved Sri Lanka DOA "
    "documents with schema-validated CatBoost yield estimation (research prototype)."
)

# ---------------------------------------------------------------------------
# Sidebar — offline & LLM backend + farmer context
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("🔌 Runtime & Offline Mode")
    status = get_backend_status()
    offline_only = st.toggle(
        "Strict Offline Mode (block external APIs)",
        value=OFFLINE_MODE or not status["gemini_configured"],
        help="Uses cached embeddings + local Ollama (if running) or grounded extractive summaries.",
    )

    backend_options = {
        "Auto (recommended)": "auto",
        "Local Ollama LLM": "ollama",
        "Offline Extractive Summary (no LLM)": "extractive",
    }
    if not offline_only:
        backend_options["Google Gemini API"] = "gemini"

    backend_label = st.selectbox("Response generator", list(backend_options.keys()))
    llm_mode = backend_options[backend_label]

    selected_ollama_model = None
    if llm_mode in ("auto", "ollama"):
        if status["ollama_running"] and status["ollama_models"]:
            selected_ollama_model = st.selectbox(
                "Local Ollama model",
                status["ollama_models"],
            )
        elif llm_mode == "ollama":
            st.warning(
                "Ollama server was not detected at "
                f"`{status['ollama_base_url']}` or no models are pulled. "
                "Run `ollama pull qwen2.5:7b` or use Extractive Summary."
            )

    st.caption(
        f"Embeddings cache: {'✅ Ready offline' if status['embeddings_cached'] else '⚠️ Not cached'} | "
        f"Ollama: {'✅ Running' if status['ollama_running'] else '⚪ Off'}"
    )

    st.markdown("---")
    st.header("🌾 Farmer Context")

    crop_choice = st.selectbox("Crop filter", ["All / General", *SUPPORTED_CROPS])
    selected_crop = "" if crop_choice == "All / General" else crop_choice
    language = st.selectbox("Language", SUPPORTED_LANGUAGES, index=0)
    district = st.text_input("District (optional)", value="", placeholder="e.g. Anuradhapura")
    zone = st.selectbox(
        "Agro-ecological zone (optional)",
        ["Unspecified", "Dry Zone", "Intermediate Zone", "Wet Zone"],
    )
    season = st.selectbox("Season (optional)", ["Unspecified", "Maha", "Yala", "Off-season"])
    irrigation = st.selectbox(
        "Irrigation regime (optional)",
        ["Unspecified", "Irrigated", "Rainfed"],
    )

    st.markdown("---")
    st.subheader("📊 Yield Model Inputs (Optional)")
    if not model_available():
        st.warning(
            "CatBoost model or schema/encoding artifacts are missing. "
            "Run `python train_model.py` to enable yield estimation. "
            "Continuing in RAG-only mode."
        )
        supply_measurements = False
    else:
        supply_measurements = st.checkbox(
            "I have measured field values for CatBoost yield estimation",
            value=False,
            help="Leave unchecked unless you have actual field measurements; defaults are not assumed as facts.",
        )

    yield_payload = None
    if supply_measurements:
        if not selected_crop:
            st.info("Select a specific crop above to run CatBoost yield prediction.")
        area = st.number_input("Cultivated area (ha)", min_value=0.01, value=None, placeholder="e.g. 2.0")
        soil_ph = st.number_input("Soil pH", min_value=3.5, max_value=9.5, value=None, placeholder="e.g. 6.2")
        nitrogen = st.number_input("Nitrogen (kg/ha)", min_value=0.0, value=None, placeholder="e.g. 80")
        phosphorus = st.number_input("Phosphorus (kg/ha)", min_value=0.0, value=None, placeholder="e.g. 40")
        potassium = st.number_input("Potassium (kg/ha)", min_value=0.0, value=None, placeholder="e.g. 40")
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=None, placeholder="e.g. 28.0")
        humidity = st.number_input("Relative humidity (%)", min_value=5.0, max_value=100.0, value=None, placeholder="e.g. 70")
        rainfall = st.number_input("Expected seasonal rainfall (mm)", min_value=0.0, value=None, placeholder="e.g. 850")

        yield_payload = {
            "crop": selected_crop,
            "area_ha": area,
            "nitrogen_kg_ha": nitrogen,
            "phosphorus_kg_ha": phosphorus,
            "potassium_kg_ha": potassium,
            "soil_ph": soil_ph,
            "temperature_c": temperature,
            "humidity_pct": humidity,
            "rainfall_mm": rainfall,
        }

    st.markdown("---")
    st.caption(
        "⚠️ Research prototype — not a validated production system. "
        "Confirm high-risk decisions with a local agricultural extension officer."
    )

# ---------------------------------------------------------------------------
# Main — question input & conflict preview
# ---------------------------------------------------------------------------

st.subheader("Ask an agricultural question")
question = st.text_area(
    label="Question",
    value="",
    placeholder="e.g. How should soil test results be used for site-specific fertilizer recommendation?",
    height=110,
    label_visibility="collapsed",
)

live_filters = {
    "crop": selected_crop,
    "language": language,
    "district": district.strip(),
    "zone": "" if zone == "Unspecified" else zone,
    "season": "" if season == "Unspecified" else season,
    "irrigation": "" if irrigation == "Unspecified" else irrigation,
}

if question.strip():
    conflicts = detect_context_conflicts(question, live_filters)
    for c in conflicts:
        st.warning(f"⚠️ Context conflict: {c} Please align the sidebar crop filter or clear it.")

submit = st.button("🔍 Get advisory", type="primary")

# ---------------------------------------------------------------------------
# Execution & display
# ---------------------------------------------------------------------------

if submit:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Retrieving evidence and preparing advisory..."):
        result = answer_question(
            question=question,
            filters=live_filters,
            yield_payload=yield_payload,
            llm_mode=llm_mode,
            ollama_model=selected_ollama_model,
            offline_only=offline_only,
        )

    st.markdown("---")
    st.subheader("📋 Advisory")
    if result.get("llm_backend"):
        st.caption(f"Generator backend: `{result['llm_backend']}`")
    st.markdown(result["answer"])

    yp = result.get("yield_prediction") or {}
    if yp.get("predicted_yield_t_ha") is not None:
        st.markdown("---")
        st.subheader("📈 CatBoost Yield Planning Estimate")
        col1, col2 = st.columns(2)
        col1.metric(
            label=f"Point Estimate ({yp.get('crop', '')})",
            value=f"{yp['predicted_yield_t_ha']} t/ha",
        )
        interval = yp.get("prediction_interval")
        if interval:
            col2.metric(
                label=f"Calibrated {int(interval['target_coverage']*100)}% Synthetic Interval",
                value=f"{interval['lower_t_ha']} – {interval['upper_t_ha']} t/ha",
            )
        st.caption(yp.get("note", ""))
    elif yp.get("error"):
        st.warning(f"Yield prediction skipped: {yp['error']}")

    chunks = result.get("retrieved_chunks", [])
    st.markdown("---")
    if chunks:
        st.subheader(f"📚 Retrieved Evidence ({len(chunks)} passages)")
        for idx, chunk in enumerate(chunks, start=1):
            meta = chunk["metadata"]
            cid = chunk.get("chunk_id", meta.get("chunk_id", f"chunk_{idx}"))
            title = meta.get("title", meta.get("source_file", "Unknown"))
            page = meta.get("page", "?")
            sim = chunk.get("similarity", 0)
            rerank = chunk.get("rerank_score", 0)
            fb = meta.get("_retrieval_fallback", "")
            fb_label = f" ⚠️ [fallback: {fb}]" if fb else ""
            with st.expander(f"[{idx}] {title} — p. {page} — sim {sim} / rerank {rerank}{fb_label}"):
                st.caption(
                    f"Chunk ID: `{cid}` | Crop: {meta.get('crop')} | "
                    f"Publisher: {meta.get('publisher')} | Date: {meta.get('publication_date')} | "
                    f"Language: {meta.get('language')} | Status: {meta.get('status')}"
                )
                st.write(chunk["text"])
                if meta.get("source_url"):
                    st.markdown(f"[Official source]({meta['source_url']})")
    else:
        st.info("No passages met the relevance threshold.")
