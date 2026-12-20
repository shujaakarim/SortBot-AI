"""SortBot AI — Intelligent Waste Classification and Sorting System."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from utils.prediction import (
    CONFIDENCE_THRESHOLD,
    load_class_names,
    load_sortbot_model,
    predict_waste,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sortbot_model.keras"
CONFIG_PATH = BASE_DIR / "config" / "class_names.json"
LOGO_PATH = BASE_DIR / "assets" / "fuuast_logo.png"

st.set_page_config(
    page_title="SortBot AI — Waste Classification",
    page_icon="♻️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f9f5;
    }
    #MainMenu {
        visibility: hidden;
    }
    .stDeployButton {
        display: none;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 3.75rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff;
        border: 1px solid #d7ead9 !important;
        border-top: 4px solid #1b7a3d !important;
        border-radius: 12px !important;
        padding: 0.75rem 1rem !important;
        box-shadow: 0 2px 10px rgba(27, 122, 61, 0.05);
    }
    .placeholder-card {
        background-color: #ffffff;
        border: 1px dashed #b7dfc2;
        border-radius: 10px;
        padding: 2rem 1.5rem;
        text-align: center;
        color: #5c7063;
        font-size: 0.95rem;
    }
    .brand-title {
        color: #145c2e;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.1rem;
        line-height: 1.2;
    }
    .brand-subtitle {
        color: #2e7d4f;
        font-size: 1.05rem;
        font-weight: 500;
        margin-bottom: 0.65rem;
    }
    .academic-meta {
        color: #35473b;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .result-card {
        background-color: #ffffff;
        border: 1px solid #cde5d1;
        border-left: 6px solid #1b7a3d;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(27, 122, 61, 0.05);
    }
    .result-card-uncertain {
        border-left-color: #d97706;
        border-color: #f3d9a4;
    }
    .result-label {
        color: #5c7063;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.1rem;
    }
    .result-value {
        color: #145c2e;
        font-size: 1.45rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    .bin-badge {
        display: inline-block;
        background-color: #e8f5ec;
        color: #145c2e;
        border: 1px solid #b7dfc2;
        border-radius: 8px;
        padding: 0.4rem 0.85rem;
        font-weight: 600;
        font-size: 1rem;
    }
    .bin-badge-uncertain {
        background-color: #fef3c7;
        color: #92400e;
        border-color: #fcd34d;
    }
    .bin-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.9rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .bin-box {
        background-color: #ffffff;
        border: 1px solid #d7ead9;
        border-radius: 12px;
        padding: 0.75rem;
        text-align: center;
        color: #425749;
        font-size: 0.9rem;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(27, 122, 61, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .bin-box img {
        width: 100%;
        height: 125px;
        object-fit: cover;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    .bin-box-active {
        background-color: #e8f5ec;
        border: 2px solid #1b7a3d;
        color: #145c2e;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(27, 122, 61, 0.16);
    }
    @keyframes dropIntoBin {
        0% { transform: translateY(-10px); opacity: 0.25; }
        100% { transform: translateY(0); opacity: 1; }
    }
    .sorted-item-pill {
        display: inline-block;
        margin-top: 0.35rem;
        padding: 0.2rem 0.65rem;
        background-color: #1b7a3d;
        color: #ffffff;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        animation: dropIntoBin 0.4s ease-out;
    }
    .app-footer {
        margin-top: 3rem;
        padding: 1.25rem 1rem;
        background-color: #ffffff;
        border: 1px solid #d7ead9;
        border-radius: 10px;
        text-align: center;
        color: #425749;
        font-size: 0.86rem;
        line-height: 1.65;
    }
    @media (max-width: 900px) {
        .bin-grid {
            grid-template-columns: repeat(2, 1fr);
            gap: 0.75rem;
        }
    }
    @media (max-width: 640px) {
        .block-container {
            padding-top: 3.25rem;
            padding-left: 1rem;
            padding-right: 1rem;
            padding-bottom: 4rem;
        }
        .brand-title {
            font-size: 1.55rem;
        }
        .brand-subtitle {
            font-size: 0.95rem;
        }
        .result-value {
            font-size: 1.25rem;
        }
        .bin-box {
            padding: 0.6rem;
            font-size: 0.82rem;
        }
        .bin-box img {
            height: 105px;
        }
        .app-footer {
            margin-top: 2rem;
            margin-bottom: 2.5rem;
            font-size: 0.8rem;
        }
    }
    div.stButton > button {
        background-color: #ffffff;
        color: #145c2e;
        border: 1px solid #1b7a3d;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #e8f5ec;
        color: #145c2e;
        border-color: #145c2e;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_and_classes():
    """Load and cache the trained MobileNetV2 model and class names."""
    model = load_sortbot_model(MODEL_PATH)
    class_names = load_class_names(CONFIG_PATH)
    return model, class_names


def render_header() -> None:
    """Render university branding and project details inside a bordered container."""
    with st.container(border=True):
        col_logo, col_info = st.columns([1, 4], vertical_alignment="center")

        with col_logo:
            if LOGO_PATH.exists():
                st.image(str(LOGO_PATH), width=130)
            else:
                st.info("FUUAST Logo (`assets/fuuast_logo.png`)")

        with col_info:
            st.markdown('<div class="brand-title">SortBot AI</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="brand-subtitle">Intelligent Waste Classification and Sorting System</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="academic-meta">
                    <strong>Developed by:</strong> Shujaat Karim &nbsp;|&nbsp;
                    <strong>Delivered to:</strong> Dr. Fakhra Kashif<br>
                    Federal Urdu University of Arts, Science &amp; Technology (FUUAST), Islamabad<br>
                    Department of Computer Science &bull; Machine Learning Semester Project
                </div>
                """,
                unsafe_allow_html=True,
            )


@st.cache_data
def load_category_image_b64(filename: str) -> str:
    """Load a category asset image as a base64 data URI."""
    img_path = BASE_DIR / "assets" / filename
    if not img_path.exists():
        return ""
    return b64encode(img_path.read_bytes()).decode("ascii")


def render_category_bins(predicted_category: str = "", is_uncertain: bool = True) -> None:
    """Display the four recycling categories with real images and highlight the matched bin."""
    bins = [
        ("Cardboard", "cat_cardboard.png", "Cardboard Recycling Bin"),
        ("Glass", "cat_glass.png", "Glass Recycling Bin"),
        ("Metal", "cat_metal.png", "Metal Recycling Bin"),
        ("Plastic", "cat_plastic.png", "Plastic Recycling Bin"),
    ]
    cards_html = []
    for name, img_file, bin_label in bins:
        is_match = (not is_uncertain) and (
            name.lower() == predicted_category.strip().lower()
        )
        box_cls = "bin-box bin-box-active" if is_match else "bin-box"
        b64 = load_category_image_b64(img_file)
        img_tag = (
            f'<img src="data:image/png;base64,{b64}" alt="{name}">' if b64 else ""
        )
        pill = '<div class="sorted-item-pill">Sorted Here</div>' if is_match else ""
        cards_html.append(
            f'<div class="{box_cls}">'
            f"{img_tag}"
            f"<div>{bin_label}</div>"
            f"{pill}"
            f"</div>"
        )
    st.markdown(
        f'<div class="bin-grid">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render a clean, professional academic footer."""
    st.markdown(
        """
        <div class="app-footer">
            <strong>SortBot AI</strong> &mdash; Intelligent Waste Classification and Sorting System<br>
            Developed by Shujaat Karim &bull; Department of Computer Science, FUUAST Islamabad &bull; Delivered to Dr. Fakhra Kashif
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_header()

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "active_result" not in st.session_state:
        st.session_state.active_result = None
    if "history" not in st.session_state:
        st.session_state.history = []

    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        st.error(
            "Trained model or class configuration not found. "
            "Please run `notebooks/SortBot_AI_Training.ipynb` so "
            "`models/sortbot_model.keras` and `config/class_names.json` exist."
        )
        render_footer()
        return

    model, class_names = get_model_and_classes()

    col_left, col_right = st.columns([1, 1.15], gap="large")

    with col_left:
        st.markdown("### Classify a Waste Item")
        st.write("Upload an image of Cardboard, Glass, Metal, or Plastic waste.")

        col_up, col_clear = st.columns([4, 1], vertical_alignment="center")
        with col_up:
            uploaded_file = st.file_uploader(
                "Choose a waste image (JPG, PNG, or WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"waste_uploader_{st.session_state.uploader_key}",
            )
        with col_clear:
            if st.button("Clear", use_container_width=True):
                st.session_state.active_result = None
                st.session_state.history = []
                st.session_state.uploader_key += 1
                st.rerun()

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            current_id = (uploaded_file.name, len(raw_bytes))
            prev = st.session_state.active_result

            if prev is None or prev["id"] != current_id:
                with st.spinner("Classifying waste image..."):
                    image = Image.open(BytesIO(raw_bytes))
                    category, confidence, recommended_bin, all_probs = predict_waste(
                        model, image, class_names
                    )
                entry = {
                    "id": current_id,
                    "name": uploaded_file.name,
                    "image_bytes": raw_bytes,
                    "category": category,
                    "confidence": confidence,
                    "bin": recommended_bin,
                    "all_probs": all_probs,
                }
                st.session_state.active_result = entry
                st.session_state.history.insert(0, entry)
                st.session_state.history = st.session_state.history[:5]

        active = st.session_state.active_result
        if active is not None:
            st.image(
                Image.open(BytesIO(active["image_bytes"])),
                caption=f"Uploaded: {active['name']}",
                use_container_width=True,
            )
        else:
            st.markdown(
                '<div class="placeholder-card">Image preview will appear here after upload.</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown("### Classification Result")
        if active is not None:
            category = active["category"]
            confidence = active["confidence"]
            recommended_bin = active["bin"]
            all_probs = active["all_probs"]
            is_uncertain = confidence < CONFIDENCE_THRESHOLD

            card_cls = "result-card result-card-uncertain" if is_uncertain else "result-card"
            badge_cls = "bin-badge bin-badge-uncertain" if is_uncertain else "bin-badge"
            bin_text = "Manual Check Recommended" if is_uncertain else recommended_bin

            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="result-label">Predicted Category</div>
                    <div class="result-value">{category}</div>
                    <div class="result-label">Prediction Confidence</div>
                    <div class="result-value">{confidence:.2f}%</div>
                    <div class="result-label">Recommended Recycling Bin</div>
                    <div class="{badge_cls}">{bin_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if is_uncertain:
                st.warning(
                    "Confidence is below 60%. This item may not be Cardboard, Glass, Metal, or Plastic "
                    "(or the photo is unclear) — please check it manually."
                )

            st.caption(
                "Note: Confidence scores do not guarantee correctness, and recycling acceptance "
                "varies depending on local recycling facilities."
            )

            with st.expander("View Class Probabilities"):
                for cls_name, prob in sorted(
                    all_probs.items(), key=lambda x: x[1], reverse=True
                ):
                    st.write(f"**{cls_name}:** {prob:.2f}%")
                    st.progress(min(max(prob / 100.0, 0.0), 1.0))
        else:
            st.markdown(
                '<div class="placeholder-card">Upload a waste image on the left to see the predicted category, confidence score, and recommended recycling bin.</div>',
                unsafe_allow_html=True,
            )

    if active is not None:
        st.markdown("#### Recycling Bin Placement")
        render_category_bins(active["category"], active["confidence"] < CONFIDENCE_THRESHOLD)
    else:
        st.markdown("#### Supported Recycling Categories")
        render_category_bins()

    if len(st.session_state.history) > 1:
        st.markdown("#### Previous Results (This Session)")
        for item in st.session_state.history[1:]:
            with st.container(border=True):
                c_thumb, c_meta = st.columns([1, 5], vertical_alignment="center")
                with c_thumb:
                    st.image(Image.open(BytesIO(item["image_bytes"])), width=90)
                with c_meta:
                    if item["confidence"] >= CONFIDENCE_THRESHOLD:
                        st.markdown(
                            f"**{item['name']}** — **{item['category']}** "
                            f"({item['confidence']:.2f}%) → `{item['bin']}`"
                        )
                    else:
                        st.markdown(
                            f"**{item['name']}** — **{item['category']}** "
                            f"({item['confidence']:.2f}% — Uncertain / Manual Check Recommended)"
                        )

    render_footer()


if __name__ == "__main__":
    main()
