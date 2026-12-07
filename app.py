# -*- coding: utf-8 -*-
"""Aplikasi Streamlit Analisis Sentimen Ulasan Pasien — RS Hermina Daan Mogot.

Mengintegrasikan model IndoBERT terpilih dari `hermina_handover_bundle.zip`
dan modul inferensi `hermina_handover_bundle/src/inference.py`.
"""

from __future__ import annotations

from datetime import datetime
import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from bundle_loader import (
    BASE_DIR,
    LABEL_ORDER,
    ensure_bundle_ready,
    load_bundle_metadata,
    load_dataset_sample,
    load_hermina_predictor,
    load_research_tables,
    predict_review,
)

# ---------------------------------------------------------------------------
# Konstanta Tampilan & Pemetaan Label Bahasa Indonesia
# ---------------------------------------------------------------------------
DISPLAY_ORDER: list[str] = ["Positif", "Netral", "Negatif"]
CHART_ORDER: list[str] = ["Negatif", "Netral", "Positif"]

RAW_TO_DISPLAY: dict[str, str] = {
    "Negative": "Negatif",
    "Neutral": "Netral",
    "Positive": "Positif",
}

SENTIMENT_META: dict[str, dict[str, str]] = {
    "Negative": {
        "display": "Negatif",
        "color": "#DC2626",
        "bg": "#FEF2F2",
        "border": "#FECACA",
        "badge_bg": "#FEE2E2",
        "meaning": "Ulasan mengandung nada ketidakpuasan, keluhan, atau pengalaman kurang baik.",
    },
    "Neutral": {
        "display": "Netral",
        "color": "#D97706",
        "bg": "#FFFBEB",
        "border": "#FDE68A",
        "badge_bg": "#FEF3C7",
        "meaning": "Ulasan bernada datar, informatif, atau memuat pujian sekaligus masukan.",
    },
    "Positive": {
        "display": "Positif",
        "color": "#059669",
        "bg": "#ECFDF5",
        "border": "#A7F3D0",
        "badge_bg": "#D1FAE5",
        "meaning": "Ulasan menunjukkan kepuasan, apresiasi, atau pengalaman layanan yang baik.",
    },
}

COLOR_BY_DISPLAY: dict[str, str] = {
    "Negatif": "#DC2626",
    "Netral": "#D97706",
    "Positif": "#059669",
}

SAMPLE_REVIEWS: list[dict[str, str]] = [
    {
        "title": "Contoh Positif",
        "text": (
            "Pelayanan di RS Hermina Daan Mogot sangat memuaskan. Dokter dan suster di poli "
            "ramah, cekatan, serta menjelaskan kondisi pasien dengan sangat jelas. Ruangan bersih dan nyaman."
        ),
    },
    {
        "title": "Contoh Netral",
        "text": (
            "Perlu di perbaiki perihal telp courtesy karena ini penting apabila ada darurat "
            "pihak RS harus cepat tanggap."
        ),
    },
    {
        "title": "Contoh Negatif",
        "text": (
            "Pelayanan pasien BPJS sangat lambat, sistem antrean membingungkan dan harus menunggu "
            "obat lebih dari 2 jam. Petugas loket pendaftaran kurang ramah saat ditanya."
        ),
    },
    {
        "title": "Contoh Campuran",
        "text": "Pelayanan perawat ramah, tetapi antrean pendaftaran lama.",
    },
]

DEFAULT_BATCH_TEXT = "\n".join(
    [
        "Suster dan dokter di poli anak sangat ramah, cepat ditangani, dan ruangannya bersih sekali.",
        "Antri obat di farmasi hampir 2 jam, pelayanan pendaftaran lambat dan kurang ramah.",
        "Perlu di perbaiki perihal telp courtesy karena ini penting apabila ada darurat pihak RS harus cepat tanggap.",
        "Terima kasih dokter dan bidan RS Hermina Daan Mogot yang sudah membantu persalinan istri saya dengan lancar.",
        "Ruang tunggu penuh dan parkir susah, petugas kasir kurang informatif saat menjelaskan tagihan.",
        "Saya blm tau ni paskes kelas 1 kamar nya dekat mana ya, pakes kelas 1 ko di taro nya di kelas 2 bingung saya.",
    ]
)


# ---------------------------------------------------------------------------
# CSS Dashboard Analitik (Ringkas, Konsisten, Responsif)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Kontainer utama agar rapi di desktop dan tidak melebar horizontal */
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        [data-testid="stAppViewContainer"] {
            overflow-x: hidden;
        }

        /* Sidebar ringkas & proporsional */
        @media (min-width: 992px) {
            section[data-testid="stSidebar"] {
                width: 276px !important;
                min-width: 264px !important;
                max-width: 286px !important;
            }
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
            padding-bottom: 1.5rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .sidebar-brand {
            padding-bottom: 0.65rem;
            margin-bottom: 0.7rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .sidebar-brand-title {
            font-size: 1rem;
            font-weight: 700;
            color: #065F46;
            margin: 0 0 0.12rem 0;
        }
        .sidebar-brand-sub {
            font-size: 0.78rem;
            color: #475569;
            margin: 0;
            line-height: 1.38;
        }
        .sidebar-status {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-radius: 9px;
            padding: 0.55rem 0.72rem;
            font-size: 0.8rem;
            line-height: 1.45;
            color: #065F46;
            margin-bottom: 0.7rem;
        }
        .sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #64748B;
            margin: 0.65rem 0 0.38rem 0;
        }
        .legend-row {
            display: flex;
            align-items: flex-start;
            gap: 0.48rem;
            padding: 0.4rem 0.55rem;
            margin-bottom: 0.32rem;
            border-radius: 8px;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
            font-size: 0.78rem;
            line-height: 1.35;
        }
        .legend-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            flex-shrink: 0;
            margin-top: 0.25rem;
        }
        .sidebar-session-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.5rem 0.68rem;
            font-size: 0.8rem;
            color: #334155;
            margin-bottom: 0.55rem;
        }
        .model-meta-list {
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
            font-size: 0.78rem;
            line-height: 1.4;
            color: #334155;
        }
        .model-meta-item {
            padding-bottom: 0.38rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .model-meta-item:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .model-meta-key {
            font-size: 0.71rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.1rem;
        }
        .model-meta-val {
            color: #0F172A;
            overflow-wrap: anywhere;
            word-break: break-word;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.75rem;
        }
        .sidebar-note {
            font-size: 0.75rem;
            line-height: 1.45;
            color: #64748B;
            margin-top: 0.65rem;
        }

        /* Header Dashboard Analitik */
        .app-header {
            background: #FFFFFF;
            border: 1px solid #D9E6E1;
            border-left: 5px solid #0B7A5C;
            border-radius: 12px;
            padding: 1rem 1.35rem;
            margin-bottom: 1rem;
        }
        .app-kicker {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #0B7A5C;
            margin-bottom: 0.25rem;
        }
        .app-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
            margin: 0 0 0.3rem 0;
        }
        .app-desc {
            font-size: 0.92rem;
            color: #475569;
            line-height: 1.48;
            margin: 0;
        }

        /* Header Tiap Halaman / Tab */
        .section-intro {
            margin-bottom: 0.9rem;
        }
        .section-intro h2 {
            font-size: 1.22rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.2rem 0;
        }
        .section-intro p {
            font-size: 0.9rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
        }
        .chart-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.15rem 0 0.45rem 0;
            line-height: 1.35;
        }

        /* Kartu Statistik / KPI Sejajar */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.88rem 1rem;
            height: 100%;
            min-height: 98px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            line-height: 1.3;
        }
        .kpi-val {
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin: 0.22rem 0;
            word-break: break-word;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            line-height: 1.35;
        }

        /* Kartu Hasil Prediksi Tunggal */
        .verdict-card {
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            border: 1px solid #E2E8F0;
            margin-bottom: 0.85rem;
        }
        .verdict-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .verdict-eyebrow {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #475569;
        }
        .verdict-badge {
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
        }
        .verdict-label {
            font-size: 1.85rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0.1rem 0 0.3rem 0;
        }
        .verdict-confidence {
            font-size: 0.94rem;
            color: #1E293B;
            margin-bottom: 0.45rem;
        }
        .verdict-meaning {
            font-size: 0.87rem;
            color: #334155;
            line-height: 1.45;
        }

        /* Kartu Probabilitas 3 Kelas */
        .prob-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            margin-bottom: 0.4rem;
        }
        .prob-title {
            font-size: 0.8rem;
            font-weight: 700;
            color: #334155;
            margin-bottom: 0.18rem;
        }
        .prob-value {
            font-size: 1.32rem;
            font-weight: 700;
            line-height: 1.15;
        }
        .prob-raw {
            font-size: 0.75rem;
            color: #64748B;
            margin-top: 0.14rem;
        }

        /* Kotak Panduan & Temuan */
        .guide-box {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.86rem;
            color: #334155;
            line-height: 1.5;
            margin-top: 0.35rem;
            margin-bottom: 0.6rem;
        }
        .guide-box b {
            color: #0F172A;
        }
        .secondary-meta {
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.25rem;
            margin-bottom: 0.6rem;
        }

        /* Kondisi Awal (Empty State) */
        .empty-state {
            background: #FFFFFF;
            border: 1.5px dashed #CBD5E1;
            border-radius: 12px;
            padding: 1.65rem 1.35rem;
            color: #475569;
        }
        .empty-state h4 {
            margin: 0 0 0.45rem 0;
            color: #0F172A;
            font-size: 1.02rem;
        }
        .empty-state p {
            margin: 0 0 0.55rem 0;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .empty-state ul {
            margin: 0;
            padding-left: 1.15rem;
            font-size: 0.86rem;
            line-height: 1.55;
        }

        /* Konsistensi Tombol & Tab */
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.95rem;
            padding: 0.55rem 0.95rem;
        }
        .stButton > button {
            min-height: 2.55rem;
            border-radius: 8px;
            font-weight: 600;
        }

        /* Responsif untuk layar kecil / tablet */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 2.85rem;
                padding-left: 0.85rem;
                padding-right: 0.85rem;
            }
            .app-title {
                font-size: 1.28rem;
            }
            .verdict-label {
                font-size: 1.55rem;
            }
            .kpi-card {
                min-height: auto;
                margin-bottom: 0.45rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Resource Caching (Model dimuat sekali untuk performa optimal)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model IndoBERT dari arsip handover...")
def init_model_resources() -> tuple[Path, str, Any]:
    bundle_dir, source_note = ensure_bundle_ready(BASE_DIR)
    predictor = load_hermina_predictor(bundle_dir)
    return bundle_dir, source_note, predictor


@st.cache_data(show_spinner=False)
def init_research_artifacts(bundle_dir_str: str) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    bundle_dir = Path(bundle_dir_str)
    return load_bundle_metadata(bundle_dir), load_research_tables(bundle_dir)


# ---------------------------------------------------------------------------
# Komponen Visualisasi Plotly (Warna & Label Bahasa Indonesia Konsisten)
# ---------------------------------------------------------------------------
def _base_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
        margin=dict(l=20, r=24, t=48, b=28),
    )
    return fig


def make_probability_bar_chart(probabilities: dict[str, float]) -> go.Figure:
    labels_id = [RAW_TO_DISPLAY[lbl] for lbl in LABEL_ORDER]
    values = [probabilities[lbl] * 100.0 for lbl in LABEL_ORDER]
    colors = [COLOR_BY_DISPLAY[lbl_id] for lbl_id in labels_id]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels_id,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.2f}%" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
        )
    )
    fig = _base_layout(fig, height=225)
    fig.update_layout(
        title=dict(text="Probabilitas Setiap Kelas Sentimen (%)", font=dict(size=14)),
        xaxis=dict(range=[0, 118], ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", title=""),
        yaxis=dict(categoryorder="array", categoryarray=labels_id[::-1], title=""),
        showlegend=False,
        margin=dict(l=20, r=32, t=44, b=20),
    )
    return fig


def make_sentiment_distribution_charts(
    display_labels: pd.Series,
    bar_title: str | None = None,
    donut_title: str | None = None,
    height: int = 340,
) -> tuple[go.Figure, go.Figure]:
    chart_height = max(height, 330)
    counts = display_labels.value_counts().reindex(CHART_ORDER, fill_value=0)
    total = int(counts.sum())
    pct = (counts / total * 100.0) if total > 0 else counts * 0.0

    df_dist = pd.DataFrame(
        {
            "Sentimen": CHART_ORDER,
            "Jumlah": counts.values,
            "Persentase": pct.values,
        }
    )

    # Bar chart
    bar_fig = go.Figure(
        go.Bar(
            x=df_dist["Sentimen"],
            y=df_dist["Jumlah"],
            marker=dict(color=[COLOR_BY_DISPLAY[s] for s in df_dist["Sentimen"]]),
            text=[f"{int(j):,} ({p:.1f}%)" for j, p in zip(df_dist["Jumlah"], df_dist["Persentase"])],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Jumlah: %{y:,} ulasan<extra></extra>",
        )
    )
    bar_fig = _base_layout(bar_fig, height=chart_height)
    max_y = max(int(df_dist["Jumlah"].max()), 1)
    bar_layout: dict[str, Any] = dict(
        yaxis=dict(range=[0, max_y * 1.24], showgrid=True, gridcolor="#E2E8F0", title="Jumlah Ulasan"),
        xaxis=dict(title="Kelas Sentimen"),
        margin=dict(l=20, r=24, t=54 if bar_title else 22, b=36),
        showlegend=False,
    )
    if bar_title:
        bar_layout["title"] = dict(text=bar_title, x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=14))
    bar_fig.update_layout(**bar_layout)

    # Donut chart: judul dirender terpisah di luar SVG (atau dengan margin lega) + rotasi agar slice kecil tidak di atas
    donut_fig = go.Figure(
        go.Pie(
            labels=df_dist["Sentimen"],
            values=df_dist["Jumlah"],
            hole=0.56,
            sort=False,
            direction="clockwise",
            rotation=45,
            domain=dict(x=[0.08, 0.92], y=[0.16, 0.92] if not donut_title else [0.16, 0.82]),
            marker=dict(
                colors=[COLOR_BY_DISPLAY[s] for s in df_dist["Sentimen"]],
                line=dict(color="#FFFFFF", width=2),
            ),
            textinfo="label+percent",
            textposition="outside",
            textfont=dict(size=11.5),
            automargin=True,
            hovertemplate="<b>%{label}</b><br>Jumlah: %{value:,} ulasan (%{percent})<extra></extra>",
        )
    )
    donut_fig = _base_layout(donut_fig, height=chart_height)
    center_y = 0.54 if not donut_title else 0.49
    donut_layout: dict[str, Any] = dict(
        legend=dict(orientation="h", yanchor="top", y=0.05, xanchor="center", x=0.5),
        margin=dict(l=24, r=24, t=68 if donut_title else 24, b=24),
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#64748B'>ulasan</span>",
                x=0.5,
                y=center_y,
                font=dict(size=16, color="#0F172A"),
                showarrow=False,
            )
        ],
    )
    if donut_title:
        donut_layout["title"] = dict(text=donut_title, x=0.0, xanchor="left", y=0.97, yanchor="top", font=dict(size=14))
    donut_fig.update_layout(**donut_layout)
    return bar_fig, donut_fig


def make_confidence_distribution_chart(df: pd.DataFrame, label_col: str, conf_col: str) -> go.Figure:
    fig = px.histogram(
        df,
        x=conf_col,
        color=label_col,
        nbins=15,
        category_orders={label_col: CHART_ORDER},
        color_discrete_map=COLOR_BY_DISPLAY,
        barmode="overlay",
        opacity=0.78,
        labels={conf_col: "Skor Keyakinan (Confidence)", label_col: "Sentimen"},
    )
    fig = _base_layout(fig, height=320)
    fig.update_layout(
        title=dict(text="Sebaran Tingkat Keyakinan (Confidence) Hasil Batch", font=dict(size=14)),
        xaxis=dict(range=[0, 1.03], tickformat=".0%", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="Jumlah Ulasan", showgrid=True, gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title=""),
        margin=dict(l=20, r=24, t=64, b=28),
    )
    return fig


def make_confusion_matrix_chart(test_df: pd.DataFrame) -> go.Figure:
    mapped_true = test_df["true_label_name"].map(RAW_TO_DISPLAY)
    mapped_pred = test_df["predicted_label_name"].map(RAW_TO_DISPLAY)
    cm = pd.crosstab(mapped_true, mapped_pred).reindex(index=CHART_ORDER, columns=CHART_ORDER, fill_value=0)
    z = cm.values
    row_totals = z.sum(axis=1, keepdims=True)
    text_matrix = [
        [
            f"<b>{z[i][j]}</b><br>({(z[i][j] / row_totals[i][0] * 100):.1f}%)"
            if row_totals[i][0] > 0
            else "0"
            for j in range(len(CHART_ORDER))
        ]
        for i in range(len(CHART_ORDER))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=CHART_ORDER,
            y=CHART_ORDER,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=[[0.0, "#F8FAFC"], [0.35, "#A7F3D0"], [1.0, "#065F46"]],
            showscale=False,
            hovertemplate="Label Dataset: <b>%{y}</b><br>Prediksi Model: <b>%{x}</b><br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig = _base_layout(fig, height=360)
    fig.update_layout(
        title=dict(text="Matriks Kesesuaian Prediksi (Test Set, n=577)", font=dict(size=14)),
        xaxis=dict(title="Prediksi Model", side="bottom"),
        yaxis=dict(title="Label Dataset Uji", autorange="reversed"),
    )
    return fig


# ---------------------------------------------------------------------------
# Helper UI & State
# ---------------------------------------------------------------------------
def _confidence_tier(score: float) -> tuple[str, str]:
    if score >= 0.85:
        return "Tinggi", "#059669"
    if score >= 0.60:
        return "Sedang", "#D97706"
    return "Rendah — disarankan tinjauan manual", "#DC2626"


def _render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#0F172A") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-val" style="color:{accent};">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_intro(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-intro">
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _record_session_history(result: dict[str, Any]) -> None:
    history: list[dict[str, Any]] = st.session_state.setdefault("session_history", [])
    if history and history[0]["text_raw"] == result["text_raw"]:
        return
    entry = {
        "waktu": datetime.now().strftime("%H:%M:%S"),
        "ulasan": result["text_raw"],
        "text_raw": result["text_raw"],
        "sentimen": RAW_TO_DISPLAY[result["label"]],
        "confidence": result["confidence"],
        "prob_negative": result["probabilities"]["Negative"],
        "prob_neutral": result["probabilities"]["Neutral"],
        "prob_positive": result["probabilities"]["Positive"],
        "latency_ms": result["latency_ms"],
    }
    history.insert(0, entry)


def _apply_sample_callback(sample_text: str) -> None:
    st.session_state["review_input"] = sample_text
    st.session_state["pending_sample_run"] = True


def _clear_single_callback() -> None:
    st.session_state["review_input"] = ""
    st.session_state["last_single_result"] = None
    st.session_state["pending_sample_run"] = False


def _clear_history_callback() -> None:
    st.session_state["session_history"] = []


# ---------------------------------------------------------------------------
# Sidebar Ringkas (Metadata Teknis di dalam Expander "Detail Model")
# ---------------------------------------------------------------------------
def render_sidebar(
    bundle_dir: Path,
    source_note: str,
    predictor: Any,
    metadata: dict[str, Any],
) -> None:
    sel = metadata.get("selection", {})
    inf_cfg = metadata.get("inference_config", {})
    cls_rep = metadata.get("classification_report", {})

    exp_id = sel.get("selected_experiment_id", "indobert_aug_seed2026")
    checkpoint = inf_cfg.get("checkpoint", "indobenchmark/indobert-base-p1")
    max_len = inf_cfg.get("max_length", 192)
    test_acc = cls_rep.get("accuracy", 0.0)
    test_f1 = cls_rep.get("macro avg", {}).get("f1-score", 0.0)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">RS Hermina Daan Mogot</div>
                <p class="sidebar-brand-sub">Dashboard Analisis Sentimen Ulasan Pasien</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-status">
                <b>Status Model:</b> Aktif &amp; Siap Digunakan<br>
                <b>Model:</b> IndoBERT (3 Kelas Sentimen)
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Arti Kategori Sentimen</div>', unsafe_allow_html=True)
        for raw_lbl in ["Positive", "Neutral", "Negative"]:
            meta = SENTIMENT_META[raw_lbl]
            st.markdown(
                f"""
                <div class="legend-row">
                    <span class="legend-dot" style="background:{meta['color']};"></span>
                    <div>
                        <b style="color:{meta['color']};">{meta['display']}</b><br>
                        <span style="color:#475569;">{html.escape(meta['meaning'])}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        history = st.session_state.get("session_history", [])
        st.markdown('<div class="sidebar-section-label">Aktivitas Sesi Ini</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="sidebar-session-box">Ulasan tunggal dianalisis: <b>{len(history)}</b></div>',
            unsafe_allow_html=True,
        )
        if history:
            st.button(
                "Hapus Riwayat Sesi",
                on_click=_clear_history_callback,
                use_container_width=True,
            )

        rel_model_dir = f"{bundle_dir.name}/saved_model/selected_model"
        with st.expander("Detail Model"):
            meta_rows = [
                ("ID Model Terpilih", str(exp_id)),
                ("Arsitektur", str(checkpoint)),
                ("Sumber Artefak", str(source_note)),
                ("Direktori Model", rel_model_dir),
                ("Modul Inferensi", f"{bundle_dir.name}/src/inference.py"),
                ("Perangkat / Maks Token", f"{str(predictor.device).upper()} / {max_len} token"),
                ("Evaluasi Uji (n=577)", f"Akurasi {test_acc:.2%} · Macro F1 {test_f1:.4f}"),
            ]
            items_html = "".join(
                f"""
                <div class="model-meta-item">
                    <div class="model-meta-key">{html.escape(k)}</div>
                    <div class="model-meta-val">{html.escape(v)}</div>
                </div>
                """
                for k, v in meta_rows
            )
            st.markdown(f'<div class="model-meta-list">{items_html}</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="sidebar-note">
                <b>Catatan:</b> Nilai <i>confidence</i> menunjukkan tingkat keyakinan model terhadap prediksi,
                bukan jaminan kebenaran absolut.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Halaman 1: Analisis Ulasan Tunggal
# ---------------------------------------------------------------------------
def render_single_review_tab(bundle_dir: Path, predictor: Any) -> None:
    st.session_state.setdefault("review_input", "")
    st.session_state.setdefault("last_single_result", None)
    st.session_state.setdefault("pending_sample_run", False)
    st.session_state.setdefault("session_history", [])

    _render_section_intro(
        "Analisis Ulasan Tunggal",
        "Masukkan satu teks ulasan pasien untuk mengetahui kecenderungan sentimennya (Positif, Netral, atau Negatif) beserta tingkat keyakinan model.",
    )

    col_input, col_output = st.columns([1.0, 1.0], gap="large")

    with col_input:
        with st.container(border=True):
            st.markdown("#### 1. Input Ulasan Pasien")
            review_text = st.text_area(
                "Teks ulasan pasien",
                key="review_input",
                height=175,
                placeholder=(
                    "Contoh: Pelayanan perawat ramah dan penjelasan dokter jelas, "
                    "tetapi antrean di bagian pendaftaran cukup lama..."
                ),
                help="Singkatan umum Bahasa Indonesia (seperti gak, ga, yg, dgn, rs) otomatis dinormalisasi sebelum dianalisis.",
            )

            char_count = len(review_text.strip())
            word_count = len(review_text.strip().split()) if char_count > 0 else 0
            st.caption(
                f"Terdeteksi **{word_count} kata** ({char_count} karakter). "
                "Teks akan diproses maksimal 192 token oleh model IndoBERT."
            )

            btn_primary, btn_clear = st.columns([2.0, 1.0])
            with btn_primary:
                analyze_clicked = st.button(
                    "Analisis Sentimen",
                    type="primary",
                    use_container_width=True,
                )
            with btn_clear:
                st.button(
                    "Bersihkan",
                    on_click=_clear_single_callback,
                    use_container_width=True,
                )

            st.markdown("---")
            st.markdown("**Atau coba dengan contoh ulasan cepat:**")
            row1_c1, row1_c2 = st.columns(2, gap="small")
            with row1_c1:
                st.button(
                    SAMPLE_REVIEWS[0]["title"],
                    key="sample_btn_0",
                    on_click=_apply_sample_callback,
                    args=(SAMPLE_REVIEWS[0]["text"],),
                    use_container_width=True,
                )
            with row1_c2:
                st.button(
                    SAMPLE_REVIEWS[1]["title"],
                    key="sample_btn_1",
                    on_click=_apply_sample_callback,
                    args=(SAMPLE_REVIEWS[1]["text"],),
                    use_container_width=True,
                )

            row2_c1, row2_c2 = st.columns(2, gap="small")
            with row2_c1:
                st.button(
                    SAMPLE_REVIEWS[2]["title"],
                    key="sample_btn_2",
                    on_click=_apply_sample_callback,
                    args=(SAMPLE_REVIEWS[2]["text"],),
                    use_container_width=True,
                )
            with row2_c2:
                st.button(
                    SAMPLE_REVIEWS[3]["title"],
                    key="sample_btn_3",
                    on_click=_apply_sample_callback,
                    args=(SAMPLE_REVIEWS[3]["text"],),
                    use_container_width=True,
                )

        # Eksekusi inferensi & pembedaan status validasi / proses / gagal
        should_run = analyze_clicked or st.session_state.get("pending_sample_run", False)
        if should_run:
            st.session_state["pending_sample_run"] = False
            if not review_text.strip():
                st.warning("Teks ulasan masih kosong. Silakan isi ulasan atau pilih salah satu contoh di atas.")
            else:
                try:
                    with st.spinner("Sedang menganalisis ulasan dengan model IndoBERT..."):
                        res = predict_review(review_text, predictor, bundle_dir)
                    st.session_state["last_single_result"] = res
                    _record_session_history(res)
                except ValueError as err:
                    st.error(f"Input tidak dapat diproses: {err}")
                except Exception as err:
                    st.error(f"Analisis gagal dijalankan: {err}")

    with col_output:
        with st.container(border=True):
            st.markdown("#### 2. Hasil Analisis Sentimen")
            result = st.session_state.get("last_single_result")

            if result is None:
                st.markdown(
                    """
                    <div class="empty-state">
                        <h4>Menunggu Ulasan untuk Dianalisis</h4>
                        <p>
                            Hasil analisis akan muncul di sini setelah Anda memasukkan teks ulasan
                            dan menekan tombol <b>Analisis Sentimen</b>.
                        </p>
                        <ul>
                            <li>Kategori sentimen utama: <b>Positif</b>, <b>Netral</b>, atau <b>Negatif</b>.</li>
                            <li>Tingkat keyakinan (<i>confidence</i>) serta probabilitas ketiga kelas.</li>
                            <li>Penjelasan singkat cara membaca hasil prediksi.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                pred_raw = result["label"]
                meta = SENTIMENT_META[pred_raw]
                conf_tier, conf_color = _confidence_tier(result["confidence"])

                st.success("Analisis selesai.", icon="✅")

                st.markdown(
                    f"""
                    <div class="verdict-card" style="background:{meta['bg']};border-color:{meta['border']};
                                border-left: 6px solid {meta['color']};">
                        <div class="verdict-top">
                            <span class="verdict-eyebrow">Sentimen Utama</span>
                            <span class="verdict-badge" style="background:{meta['badge_bg']};color:{meta['color']};">
                                Kelas Terpilih
                            </span>
                        </div>
                        <div class="verdict-label" style="color:{meta['color']};">
                            {html.escape(meta['display'])}
                        </div>
                        <div class="verdict-confidence">
                            <b>Tingkat Keyakinan (Confidence):</b>
                            <span style="color:{conf_color};font-weight:700;">{result['confidence']:.2%}</span>
                            <span>({html.escape(conf_tier)})</span>
                        </div>
                        <div class="verdict-meaning">
                            {html.escape(meta['meaning'])}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Kartu Probabilitas Masing-Masing Kelas (Urut: Positif, Netral, Negatif)
                p_cols = st.columns(3, gap="small")
                display_pairs = [("Positive", "Positif"), ("Neutral", "Netral"), ("Negative", "Negatif")]
                for idx, (raw_key, disp_name) in enumerate(display_pairs):
                    p_val = result["probabilities"][raw_key]
                    l_meta = SENTIMENT_META[raw_key]
                    is_winner = raw_key == pred_raw
                    border_style = f"2px solid {l_meta['color']}" if is_winner else "1px solid #E2E8F0"
                    bg_style = l_meta["bg"] if is_winner else "#FFFFFF"
                    with p_cols[idx]:
                        st.markdown(
                            f"""
                            <div class="prob-card" style="border:{border_style};background:{bg_style};">
                                <div class="prob-title">{disp_name}{' (Utama)' if is_winner else ''}</div>
                                <div class="prob-value" style="color:{l_meta['color']};">{p_val:.2%}</div>
                                <div class="prob-raw">Skor: {p_val:.4f}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                st.plotly_chart(
                    make_probability_bar_chart(result["probabilities"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

                st.markdown(
                    """
                    <div class="guide-box">
                        <b>Cara membaca hasil:</b> Model menghitung probabilitas untuk ketiga kelas sehingga
                        jumlah ketiganya adalah <b>100%</b>, lalu memilih kelas dengan probabilitas tertinggi sebagai
                        sentimen utama. Nilai <b>confidence</b> merupakan tingkat keyakinan model terhadap pilihan
                        tersebut, <b>bukan jaminan bahwa prediksi pasti benar</b>—terutama untuk kalimat bermakna
                        ganda atau ulasan bernuansa campuran.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="secondary-meta">
                        Info teknis: Model <code>{html.escape(result['model_version'])}</code> ·
                        Waktu pemrosesan <b>{result['latency_ms']:.1f} ms</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Lihat Detail Teknis Pra-pemrosesan & Output Mentah"):
                    st.markdown("**Teks setelah normalisasi (`normalize_text`):**")
                    st.code(result["text_normalized"], language="text")
                    st.markdown("**Output mentah `predict_sentiment()` (`src/inference.py`):**")
                    st.json(
                        {
                            "label": result["label"],
                            "label_id": result["label_id"],
                            "confidence": round(result["confidence"], 6),
                            "probabilities": {
                                k: round(v, 6) for k, v in result["probabilities"].items()
                            },
                            "model_version": result["model_version"],
                        }
                    )

    # Riwayat Sesi Pengguna (Terpisah dari statistik dataset penelitian)
    history = st.session_state.get("session_history", [])
    if history:
        st.divider()
        st.markdown("#### Riwayat Analisis Sesi Ini")
        st.caption("Bagian ini hanya merangkum ulasan yang baru Anda uji pada sesi browser ini.")
        hist_df = pd.DataFrame(history)
        c_chart, c_table = st.columns([1.0, 1.3], gap="large")
        with c_chart:
            st.markdown(
                f'<div class="chart-title">Sebaran Sentimen Sesi ({len(hist_df)} Ulasan)</div>',
                unsafe_allow_html=True,
            )
            _, donut_fig = make_sentiment_distribution_charts(
                hist_df["sentimen"],
                height=330,
            )
            st.plotly_chart(donut_fig, use_container_width=True, config={"displayModeBar": False})

        with c_table:
            display_df = hist_df[
                ["waktu", "sentimen", "confidence", "prob_positive", "prob_neutral", "prob_negative", "ulasan"]
            ].copy()
            display_df.columns = [
                "Waktu",
                "Sentimen",
                "Confidence",
                "Prob. Positif",
                "Prob. Netral",
                "Prob. Negatif",
                "Ulasan",
            ]
            st.dataframe(
                display_df,
                use_container_width=True,
                height=255,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
                    "Prob. Positif": st.column_config.NumberColumn(format="%.4f"),
                    "Prob. Netral": st.column_config.NumberColumn(format="%.4f"),
                    "Prob. Negatif": st.column_config.NumberColumn(format="%.4f"),
                },
            )
            st.download_button(
                "Unduh Riwayat Sesi (CSV)",
                data=display_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="riwayat_sentimen_sesi_hermina.csv",
                mime="text/csv",
            )


# ---------------------------------------------------------------------------
# Halaman 2: Analisis Batch
# ---------------------------------------------------------------------------
def _run_batch_inference(
    texts: list[str],
    predictor: Any,
    bundle_dir: Path,
    extra_stars: list[Any] | None = None,
) -> tuple[pd.DataFrame, int]:
    rows: list[dict[str, Any]] = []
    skipped = 0
    progress = st.progress(0, text="Memulai analisis batch dengan model IndoBERT...")
    total = len(texts)

    for idx, raw_text in enumerate(texts):
        cleaned_input = str(raw_text).strip() if pd.notna(raw_text) else ""
        if not cleaned_input:
            skipped += 1
        else:
            try:
                res = predict_review(cleaned_input, predictor, bundle_dir)
                row = {
                    "no": len(rows) + 1,
                    "ulasan": res["text_raw"],
                    "ulasan_normalisasi": res["text_normalized"],
                    "sentimen": RAW_TO_DISPLAY[res["label"]],
                    "confidence": res["confidence"],
                    "prob_positive": res["probabilities"]["Positive"],
                    "prob_neutral": res["probabilities"]["Neutral"],
                    "prob_negative": res["probabilities"]["Negative"],
                    "latency_ms": res["latency_ms"],
                }
                if extra_stars is not None:
                    row["stars_csv"] = extra_stars[idx]
                rows.append(row)
            except ValueError:
                skipped += 1
        progress.progress((idx + 1) / max(total, 1), text=f"Menganalisis ulasan {idx + 1} dari {total}...")

    progress.empty()
    return pd.DataFrame(rows), skipped


def render_batch_tab(bundle_dir: Path, predictor: Any) -> None:
    _render_section_intro(
        "Analisis Batch Ulasan",
        "Klasifikasikan banyak ulasan sekaligus dari teks multi-baris atau file CSV, lalu lihat ringkasan distribusi dan unduh hasilnya.",
    )

    with st.container(border=True):
        st.markdown("#### 1. Sumber Data & Input Ulasan")
        mode = st.radio(
            "Pilih sumber data yang akan dianalisis:",
            [
                "Tempel Banyak Ulasan (Per Baris)",
                "Unggah File CSV",
                "Sampel Uji dari Dataset (Review_Hermina.csv)",
            ],
            horizontal=True,
        )

        texts_to_analyze: list[str] = []
        extra_stars: list[Any] | None = None
        validation_msg: str | None = None

        if mode == "Tempel Banyak Ulasan (Per Baris)":
            st.caption("Format: masukkan **satu ulasan per baris**. Baris kosong otomatis dilewati.")
            raw_multiline = st.text_area(
                "Daftar ulasan (satu ulasan per baris)",
                value=DEFAULT_BATCH_TEXT,
                height=170,
            )
            texts_to_analyze = [line.strip() for line in raw_multiline.splitlines() if line.strip()]
            if not texts_to_analyze:
                validation_msg = "Belum ada baris ulasan yang terdeteksi. Ketik atau tempel minimal satu baris teks."

        elif mode == "Unggah File CSV":
            st.markdown(
                """
                <div class="guide-box" style="margin-top:0;margin-bottom:0.75rem;">
                    <b>Ketentuan Kolom File CSV:</b><br>
                    • File wajib berformat <code>.csv</code> dengan minimal <b>1 kolom berisi teks ulasan</b>
                    (aplikasi otomatis mengenali nama kolom umum seperti <code>text</code>, <code>ulasan</code>,
                    <code>review</code>, <code>text_raw</code>, atau <code>komentar</code>, dan Anda juga dapat memilihnya manual).<br>
                    • Baris yang teksnya kosong akan dilewati otomatis. Demi kenyamanan waktu proses di CPU, maksimal
                    <b>200 ulasan pertama</b> diproses dalam satu kali analisis batch.
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader("Pilih file CSV ulasan", type=["csv"])
            if uploaded is None:
                validation_msg = "Silakan unggah file `.csv` terlebih dahulu."
            else:
                try:
                    upload_df = pd.read_csv(uploaded)
                except UnicodeDecodeError:
                    uploaded.seek(0)
                    upload_df = pd.read_csv(uploaded, encoding="latin-1")
                except Exception as err:
                    upload_df = pd.DataFrame()
                    validation_msg = f"File CSV tidak dapat dibaca: {err}"

                if upload_df.empty and validation_msg is None:
                    validation_msg = "File CSV tidak memiliki baris data."
                elif not upload_df.empty:
                    candidate_cols = list(upload_df.columns)
                    default_idx = 0
                    for pref in ["text", "ulasan", "review", "text_raw", "komentar", "comment"]:
                        for i, col_name in enumerate(candidate_cols):
                            if str(col_name).strip().lower() == pref:
                                default_idx = i
                                break

                    c1, c2 = st.columns([1.2, 1.0])
                    with c1:
                        text_col = st.selectbox("Pilih kolom yang berisi teks ulasan:", candidate_cols, index=default_idx)
                    non_empty_df = upload_df.dropna(subset=[text_col]).copy()
                    non_empty_df = non_empty_df[non_empty_df[text_col].astype(str).str.strip().str.len() > 0]

                    if non_empty_df.empty:
                        validation_msg = f"Kolom '{text_col}' tidak memiliki teks ulasan yang valid (semua kosong)."
                    else:
                        max_rows = min(200, len(non_empty_df))
                        with c2:
                            n_rows = st.slider(
                                "Jumlah baris yang akan diproses:",
                                min_value=1,
                                max_value=max(1, max_rows),
                                value=min(25, max(1, max_rows)),
                            )
                        selected_df = non_empty_df.head(n_rows)
                        texts_to_analyze = selected_df[text_col].astype(str).tolist()
                        if "stars" in selected_df.columns:
                            extra_stars = selected_df["stars"].tolist()
                        st.caption(
                            f"Ditemukan **{len(non_empty_df):,}** baris teks valid pada kolom `{text_col}` "
                            f"(dipilih **{len(texts_to_analyze)}** ulasan untuk batch ini)."
                        )

        else:
            st.caption(
                "Mengambil sampel acak dari file `Review_Hermina.csv` untuk uji cepat (tidak memengaruhi metrik penelitian)."
            )
            c1, c2 = st.columns([1.3, 1.0])
            with c1:
                sample_n = st.slider("Jumlah sampel ulasan:", min_value=10, max_value=100, value=25, step=5)
            with c2:
                sample_seed = st.number_input("Seed acak", min_value=1, max_value=9999, value=42, step=1)
            sample_df = load_dataset_sample(BASE_DIR, n=sample_n, random_state=int(sample_seed))
            if sample_df.empty:
                validation_msg = "File `Review_Hermina.csv` tidak ditemukan di direktori aplikasi."
            else:
                texts_to_analyze = sample_df["text"].tolist()
                if "stars" in sample_df.columns:
                    extra_stars = sample_df["stars"].tolist()

        # Status deteksi & tombol aksi utama
        if validation_msg:
            st.warning(validation_msg)
        else:
            st.info(f"Siap diproses: **{len(texts_to_analyze)} ulasan** terdeteksi.", icon="📋")

        run_batch = st.button(
            "Jalankan Analisis Batch",
            type="primary",
            disabled=len(texts_to_analyze) == 0,
        )

        if run_batch and texts_to_analyze:
            try:
                batch_df, skipped = _run_batch_inference(texts_to_analyze, predictor, bundle_dir, extra_stars)
                st.session_state["batch_results_df"] = batch_df
                st.session_state["batch_skipped"] = skipped
                if batch_df.empty:
                    st.error("Seluruh baris ulasan kosong setelah pembersihan teks sehingga tidak ada hasil yang dapat ditampilkan.")
            except Exception as err:
                st.error(f"Terjadi kegagalan saat menjalankan analisis batch: {err}")

    # Bagian Hasil Batch Pengguna (terpisah dari Dataset & Evaluasi)
    batch_df: pd.DataFrame | None = st.session_state.get("batch_results_df")
    if batch_df is None or batch_df.empty:
        st.markdown(
            """
            <div class="empty-state" style="margin-top:0.5rem;">
                <h4>Belum Ada Hasil Batch</h4>
                <p>Siapkan ulasan pada kotak di atas, lalu tekan tombol <b>Jalankan Analisis Batch</b> untuk melihat ringkasan sentimen, grafik distribusi, dan tabel hasil.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown("---")
    st.markdown("#### 2. Ringkasan Hasil Batch Anda")
    st.caption(
        "Statistik di bawah ini dihitung hanya dari kumpulan ulasan yang baru Anda proses pada batch ini "
        "(terpisah dari statistik dataset penelitian pada tab Dataset & Evaluasi)."
    )

    skipped_count = st.session_state.get("batch_skipped", 0)
    if skipped_count > 0:
        st.info(f"{skipped_count} baris dilewati karena teks kosong setelah normalisasi.")

    total = len(batch_df)
    counts = batch_df["sentimen"].value_counts().reindex(DISPLAY_ORDER, fill_value=0)
    avg_conf = float(batch_df["confidence"].mean())
    avg_lat = float(batch_df["latency_ms"].mean())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi_card("Total Dianalisis", f"{total:,}", f"Rata-rata confidence {avg_conf:.1%}")
    with k2:
        _render_kpi_card(
            "Positif",
            f"{int(counts['Positif']):,}",
            f"{counts['Positif'] / total:.1%} dari batch",
            accent=COLOR_BY_DISPLAY["Positif"],
        )
    with k3:
        _render_kpi_card(
            "Netral",
            f"{int(counts['Netral']):,}",
            f"{counts['Netral'] / total:.1%} dari batch",
            accent=COLOR_BY_DISPLAY["Netral"],
        )
    with k4:
        _render_kpi_card(
            "Negatif",
            f"{int(counts['Negatif']):,}",
            f"{counts['Negatif'] / total:.1%} dari batch",
            accent=COLOR_BY_DISPLAY["Negatif"],
        )

    st.markdown("")
    v1, v2 = st.columns([1.05, 1.0], gap="large")
    bar_fig, donut_fig = make_sentiment_distribution_charts(
        batch_df["sentimen"],
        height=340,
    )
    with v1:
        st.markdown('<div class="chart-title">Distribusi Sentimen (Hasil Batch)</div>', unsafe_allow_html=True)
        st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})
    with v2:
        st.markdown('<div class="chart-title">Proporsi Sentimen (Hasil Batch)</div>', unsafe_allow_html=True)
        st.plotly_chart(donut_fig, use_container_width=True, config={"displayModeBar": False})

    with st.expander("Lihat Grafik Sebaran Confidence Hasil Batch"):
        st.plotly_chart(
            make_confidence_distribution_chart(batch_df, "sentimen", "confidence"),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        st.caption(f"Rata-rata waktu pemrosesan: {avg_lat:.1f} ms/ulasan.")

    st.markdown("#### 3. Tabel Hasil Prediksi Batch")
    f1, f2 = st.columns([1.4, 1.0])
    with f1:
        selected_classes = st.multiselect(
            "Filter kategori sentimen:",
            options=DISPLAY_ORDER,
            default=DISPLAY_ORDER,
        )
    with f2:
        min_conf = st.slider("Confidence minimum:", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    filtered_df = batch_df[
        batch_df["sentimen"].isin(selected_classes) & (batch_df["confidence"] >= min_conf)
    ].copy()

    cols_to_show = [
        "no",
        "sentimen",
        "confidence",
        "prob_positive",
        "prob_neutral",
        "prob_negative",
        "ulasan",
    ]
    if "stars_csv" in filtered_df.columns:
        cols_to_show.append("stars_csv")

    rename_cols = {
        "no": "#",
        "sentimen": "Sentimen",
        "confidence": "Confidence",
        "prob_positive": "Prob. Positif",
        "prob_neutral": "Prob. Netral",
        "prob_negative": "Prob. Negatif",
        "ulasan": "Teks Ulasan",
        "stars_csv": "Rating Sumber (CSV)",
    }
    table_view = filtered_df[cols_to_show].rename(columns=rename_cols)

    st.dataframe(
        table_view,
        use_container_width=True,
        hide_index=True,
        height=340,
        column_config={
            "#": st.column_config.NumberColumn(width="small"),
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "Prob. Positif": st.column_config.NumberColumn(format="%.4f"),
            "Prob. Netral": st.column_config.NumberColumn(format="%.4f"),
            "Prob. Negatif": st.column_config.NumberColumn(format="%.4f"),
            "Teks Ulasan": st.column_config.TextColumn(width="large"),
        },
    )

    st.download_button(
        "Unduh Hasil CSV",
        data=table_view.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_analisis_batch_hermina.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Halaman 3: Dataset & Evaluasi Model
# ---------------------------------------------------------------------------
def render_research_dashboard_tab(
    bundle_dir: Path,
    metadata: dict[str, Any],
    tables: dict[str, pd.DataFrame],
) -> None:
    _render_section_intro(
        "Dataset & Evaluasi Model Penelitian",
        "Ringkasan data ulasan RS Hermina Daan Mogot, pembagian data latih/uji, kinerja model aktif IndoBERT, dan perbandingan eksperimen antar model.",
    )

    split_df = tables["split_manifest"]
    test_df = tables["test_predictions"]
    summary_df = tables["metrics_summary"]
    per_seed_df = tables["metrics_per_seed"]
    audit_df = tables["data_audit"]
    hist_df = tables["training_history"]
    tok_df = tables["token_importance"]
    manifest = metadata.get("run_manifest", {})
    cls_rep = metadata.get("classification_report", {})
    sel_meta = metadata.get("selection", {})

    # -----------------------------------------------------------------------
    # 1. Ringkasan Dataset
    # -----------------------------------------------------------------------
    st.markdown("### 1. Ringkasan Dataset")
    initial_rows = int(manifest.get("initial_rows", 5000))
    clean_rows = int(len(split_df)) if not split_df.empty else int(manifest.get("clean_rows", 3843))
    removed_rows = initial_rows - clean_rows

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        _render_kpi_card("Ulasan Awal", f"{initial_rows:,}", "Dataset Google Maps mentah")
    with r2:
        _render_kpi_card("Data Bersih", f"{clean_rows:,}", f"{clean_rows / initial_rows:.1%} lolos pembersihan", accent="#0B7A5C")
    with r3:
        _render_kpi_card("Data Dihapus", f"{removed_rows:,}", "Teks kosong & duplikat")
    with r4:
        _render_kpi_card("Kategori Sentimen", "3 Kelas", "Positif, Netral, Negatif")

    st.markdown(
        """
        <div class="guide-box">
            <b>Ringkasan temuan dataset:</b> Dari <b>5.000</b> ulasan mentah, sebanyak <b>1.078</b> baris tidak memiliki teks ulasan,
            <b>62</b> baris merupakan duplikat persis, dan <b>16</b> baris merupakan duplikat berkonflik sehingga tersisa <b>3.843</b> ulasan bersih.
            Pada tahap penyusunan dataset penelitian, label sentimen ditentukan menggunakan rating bintang sebagai pendekatan awal
            (bintang 1–2 = Negatif, bintang 3 = Netral, bintang 4–5 = Positif), namun model hanya dilatih memprediksi <b>kategori sentimen</b> dari teks, bukan angka rating.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not audit_df.empty:
        with st.expander("Lihat Rincian Audit Pembersihan Data (data_audit.csv)"):
            audit_view = audit_df.rename(columns={"audit_item": "Tahap Audit", "row_count": "Jumlah Baris"})
            st.dataframe(audit_view, use_container_width=True, hide_index=True)

    # -----------------------------------------------------------------------
    # 2. Distribusi Sentimen
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 2. Distribusi Sentimen Dataset")

    if not split_df.empty:
        split_df = split_df.copy()
        split_df["sentimen_id"] = split_df["sentiment"].map(RAW_TO_DISPLAY)
        counts = split_df["sentimen_id"].value_counts().reindex(DISPLAY_ORDER, fill_value=0)
        total_clean = int(len(split_df))

        s1, s2, s3 = st.columns(3)
        with s1:
            _render_kpi_card(
                "Positif",
                f"{int(counts['Positif']):,}",
                f"{counts['Positif'] / total_clean:.2%} dari data bersih",
                accent=COLOR_BY_DISPLAY["Positif"],
            )
        with s2:
            _render_kpi_card(
                "Netral",
                f"{int(counts['Netral']):,}",
                f"{counts['Netral'] / total_clean:.2%} (kelas minoritas)",
                accent=COLOR_BY_DISPLAY["Netral"],
            )
        with s3:
            _render_kpi_card(
                "Negatif",
                f"{int(counts['Negatif']):,}",
                f"{counts['Negatif'] / total_clean:.2%} dari data bersih",
                accent=COLOR_BY_DISPLAY["Negatif"],
            )

        st.markdown("")
        d1, d2 = st.columns([1.05, 1.0], gap="large")
        bar_all, donut_all = make_sentiment_distribution_charts(
            split_df["sentimen_id"],
            height=345,
        )
        with d1:
            st.markdown('<div class="chart-title">Jumlah Ulasan per Sentimen (n=3.843)</div>', unsafe_allow_html=True)
            st.plotly_chart(bar_all, use_container_width=True, config={"displayModeBar": False})
        with d2:
            st.markdown('<div class="chart-title">Proporsi Sentimen Dataset (n=3.843)</div>', unsafe_allow_html=True)
            st.plotly_chart(donut_all, use_container_width=True, config={"displayModeBar": False})

        st.markdown(
            """
            <div class="guide-box">
                <b>Pengaruh ketidakseimbangan kelas:</b> Sebanyak <b>81,08%</b> ulasan berada pada kelas <b>Positif</b>,
                sementara kelas <b>Netral</b> hanya berjumlah <b>80 ulasan (2,08%)</b>. Ketimpangan ini membuat model memiliki
                jauh lebih banyak contoh untuk mempelajari pola kalimat Positif dan Negatif dibanding pola Netral.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # 3. Pembagian Data
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 3. Pembagian Data (Train, Validation, Test)")

    if not split_df.empty:
        split_order = ["train", "validation", "test"]
        split_labels_map = {
            "train": "Latih / Train (70%)",
            "validation": "Validasi / Validation (15%)",
            "test": "Uji / Test (15%)",
        }
        ct = (
            pd.crosstab(split_df["split"], split_df["sentimen_id"])
            .reindex(index=split_order, columns=CHART_ORDER, fill_value=0)
            .reset_index()
        )
        ct["Bagian Data"] = ct["split"].map(split_labels_map)
        ct["Total"] = ct[CHART_ORDER].sum(axis=1)

        p1, p2, p3 = st.columns(3)
        with p1:
            _render_kpi_card("Data Latih (Train)", f"{int(ct.loc[0, 'Total']):,}", "70% · +140 baris augmentasi terbatas")
        with p2:
            _render_kpi_card("Data Validasi", f"{int(ct.loc[1, 'Total']):,}", "15% · untuk memilih model terbaik")
        with p3:
            _render_kpi_card("Data Uji (Test)", f"{int(ct.loc[2, 'Total']):,}", "15% · murni untuk evaluasi akhir")

        split_fig = go.Figure()
        for lbl in CHART_ORDER:
            split_fig.add_trace(
                go.Bar(
                    name=lbl,
                    x=ct["Bagian Data"],
                    y=ct[lbl],
                    marker_color=COLOR_BY_DISPLAY[lbl],
                    text=ct[lbl],
                    textposition="auto",
                )
            )
        split_fig = _base_layout(split_fig, height=340)
        split_fig.update_layout(
            barmode="group",
            title=dict(text="Jumlah Ulasan per Kelas pada Setiap Pembagian Data", font=dict(size=14)),
            yaxis=dict(title="Jumlah Ulasan", showgrid=True, gridcolor="#E2E8F0"),
            xaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title=""),
            margin=dict(l=20, r=24, t=64, b=28),
        )
        st.plotly_chart(split_fig, use_container_width=True, config={"displayModeBar": False})

        with st.expander("Lihat Tabel Rincian Pembagian Data"):
            st.dataframe(
                ct[["Bagian Data", "Positif", "Netral", "Negatif", "Total"]],
                use_container_width=True,
                hide_index=True,
            )

    # -----------------------------------------------------------------------
    # 4. Evaluasi Model Aktif (1 Model Terpilih pada Test Set)
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 4. Evaluasi Model Aktif (Data Uji, n=577)")
    selected_id = sel_meta.get("selected_experiment_id", "indobert_aug_seed2026")
    selected_val_f1 = sel_meta.get("selected_seed_validation_macro_f1", 0.670433)
    st.caption(
        f"Bagian ini menampilkan kinerja **1 model aktif** yang digunakan oleh aplikasi ini (`{selected_id}`), "
        f"yang dipilih berdasarkan nilai Validation Macro F1 terbaik ({selected_val_f1:.4f}) tanpa menyentuh data uji."
    )

    if cls_rep:
        test_acc = cls_rep.get("accuracy", 0.0)
        macro_f1 = cls_rep.get("macro avg", {}).get("f1-score", 0.0)
        weighted_f1 = cls_rep.get("weighted avg", {}).get("f1-score", 0.0)
        pos_f1 = cls_rep.get("Positive", {}).get("f1-score", 0.0)
        neg_f1 = cls_rep.get("Negative", {}).get("f1-score", 0.0)
        neu_f1 = cls_rep.get("Neutral", {}).get("f1-score", 0.0)

        e1, e2, e3, e4 = st.columns(4)
        with e1:
            _render_kpi_card("Akurasi Uji", f"{test_acc:.2%}", "Persentase prediksi tepat (n=577)", accent="#0B7A5C")
        with e2:
            _render_kpi_card("Macro F1", f"{macro_f1:.4f}", "Rata-rata F1 ketiga kelas (bobot sama)")
        with e3:
            _render_kpi_card("Weighted F1", f"{weighted_f1:.4f}", "Rata-rata F1 sesuai jumlah sampel")
        with e4:
            _render_kpi_card("F1 per Kelas", f"{pos_f1:.2f} / {neg_f1:.2f} / {neu_f1:.2f}", "Positif / Negatif / Netral")

        st.markdown(
            """
            <div class="guide-box">
                <b>Memahami metrik dengan sederhana:</b><br>
                • <b>Accuracy (Akurasi)</b> mengukur berapa persen total ulasan yang ditebak dengan benar. Karena 81% data adalah ulasan Positif, akurasi saja dapat terlihat tinggi meski kelas kecil sulit dikenali.<br>
                • <b>Macro F1</b> menghitung keseimbangan ketepatan (<i>precision</i>) dan kelengkapan (<i>recall</i>) untuk masing-masing kelas lalu merata-ratakannya dengan bobot sama, sehingga lebih jujur menunjukkan kinerja pada kelas minoritas seperti Netral.<br>
                • <b>Ringkasan temuan model aktif:</b> Pada data uji (577 ulasan), model sangat andal mengenali kelas <b>Positif</b> (F1 = 0,9882; 462 dari 468 tepat) dan <b>Negatif</b> (F1 = 0,8889; 84 dari 97 tepat), namun masih terbatas pada kelas <b>Netral</b> (F1 = 0,2667; 4 dari 12 tepat) akibat minimnya data latih kelas tersebut.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not test_df.empty:
        t1, t2 = st.columns([1.0, 1.05], gap="large")
        with t1:
            mapped_true = test_df["true_label_name"].map(RAW_TO_DISPLAY)
            mapped_pred = test_df["predicted_label_name"].map(RAW_TO_DISPLAY)
            true_counts = mapped_true.value_counts().reindex(CHART_ORDER, fill_value=0)
            pred_counts = mapped_pred.value_counts().reindex(CHART_ORDER, fill_value=0)

            cmp_fig = go.Figure(
                data=[
                    go.Bar(
                        name="Label Dataset Uji",
                        x=CHART_ORDER,
                        y=true_counts.values,
                        marker_color="#64748B",
                        text=true_counts.values,
                        textposition="outside",
                    ),
                    go.Bar(
                        name="Prediksi IndoBERT",
                        x=CHART_ORDER,
                        y=pred_counts.values,
                        marker_color="#0B7A5C",
                        text=pred_counts.values,
                        textposition="outside",
                    ),
                ]
            )
            cmp_fig = _base_layout(cmp_fig, height=360)
            cmp_fig.update_layout(
                barmode="group",
                title=dict(text="Label Dataset Uji vs Prediksi Model", font=dict(size=14)),
                yaxis=dict(
                    range=[0, max(int(true_counts.max()), int(pred_counts.max())) * 1.2],
                    title="Jumlah Ulasan",
                    showgrid=True,
                    gridcolor="#E2E8F0",
                ),
                xaxis=dict(title="Sentimen"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                margin=dict(l=20, r=24, t=64, b=28),
            )
            st.plotly_chart(cmp_fig, use_container_width=True, config={"displayModeBar": False})

        with t2:
            st.plotly_chart(
                make_confusion_matrix_chart(test_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    if cls_rep:
        with st.expander("Lihat Tabel Metrik Lengkap per Kelas & Detail Teknis Model Aktif"):
            rep_rows = []
            key_label_map = {
                "Positive": "Positif",
                "Neutral": "Netral",
                "Negative": "Negatif",
                "macro avg": "Rata-rata Macro",
                "weighted avg": "Rata-rata Tertimbang (Weighted)",
            }
            for key in ["Positive", "Neutral", "Negative", "macro avg", "weighted avg"]:
                if key in cls_rep:
                    rep_rows.append(
                        {
                            "Kelas / Ringkasan": key_label_map[key],
                            "Precision": cls_rep[key]["precision"],
                            "Recall": cls_rep[key]["recall"],
                            "F1-Score": cls_rep[key]["f1-score"],
                            "Jumlah Sampel": int(cls_rep[key]["support"]),
                        }
                    )
            st.dataframe(
                pd.DataFrame(rep_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Precision": st.column_config.NumberColumn(format="%.4f"),
                    "Recall": st.column_config.NumberColumn(format="%.4f"),
                    "F1-Score": st.column_config.NumberColumn(format="%.4f"),
                },
            )

            if not hist_df.empty:
                curve_fig = go.Figure()
                curve_fig.add_trace(
                    go.Scatter(
                        x=hist_df["epoch"],
                        y=hist_df["val_accuracy"],
                        mode="lines+markers",
                        name="Akurasi Validasi",
                        line=dict(color="#059669", width=2.5),
                    )
                )
                curve_fig.add_trace(
                    go.Scatter(
                        x=hist_df["epoch"],
                        y=hist_df["val_macro_f1"],
                        mode="lines+markers",
                        name="Macro F1 Validasi",
                        line=dict(color="#2563EB", width=2.5),
                    )
                )
                curve_fig.add_trace(
                    go.Scatter(
                        x=hist_df["epoch"],
                        y=hist_df["train_loss"],
                        mode="lines+markers",
                        name="Loss Pelatihan",
                        line=dict(color="#DC2626", width=2, dash="dash"),
                    )
                )
                curve_fig = _base_layout(curve_fig, height=320)
                curve_fig.update_layout(
                    title=dict(text=f"Riwayat Pelatihan per Epoch ({selected_id})", font=dict(size=14)),
                    xaxis=dict(title="Epoch", dtick=1, showgrid=True, gridcolor="#E2E8F0"),
                    yaxis=dict(title="Nilai", showgrid=True, gridcolor="#E2E8F0"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
                    margin=dict(l=20, r=24, t=64, b=28),
                )
                st.plotly_chart(curve_fig, use_container_width=True, config={"displayModeBar": False})

    # -----------------------------------------------------------------------
    # 5. Perbandingan Model (Rata-rata ± SD dari 3 Seed: 42, 123, 2026)
    # -----------------------------------------------------------------------
    st.divider()
    st.markdown("### 5. Perbandingan Model (Rata-rata 3 Kali Percobaan / Seed)")
    st.caption(
        "Berbeda dengan Bagian 4 (yang menunjukkan 1 model aktif), bagian ini membandingkan rata-rata kinerja "
        "baseline BiLSTM dan IndoBERT pada 3 seed acak (42, 123, 2026) untuk menguji konsistensi hasil."
    )

    if not summary_df.empty:
        comp_df = summary_df.copy()
        comp_df["Skenario"] = (
            comp_df["model"].map({"bilstm": "BiLSTM", "indobert": "IndoBERT"})
            + " — "
            + comp_df["augmentation"].map({"noaug": "Tanpa Augmentasi", "aug": "Dengan Augmentasi"})
        )

        # Kartu ringkasan perbandingan utama
        ib_aug = comp_df[(comp_df["model"] == "indobert") & (comp_df["augmentation"] == "aug")].iloc[0]
        ib_no = comp_df[(comp_df["model"] == "indobert") & (comp_df["augmentation"] == "noaug")].iloc[0]
        bi_aug = comp_df[(comp_df["model"] == "bilstm") & (comp_df["augmentation"] == "aug")].iloc[0]
        bi_no = comp_df[(comp_df["model"] == "bilstm") & (comp_df["augmentation"] == "noaug")].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_kpi_card(
                "IndoBERT (Dengan Aug)",
                f"{ib_aug['accuracy_mean']:.2%}",
                f"Macro F1: {ib_aug['macro_f1_mean']:.4f} ± {ib_aug['macro_f1_sd']:.4f}",
                accent="#0B7A5C",
            )
        with c2:
            _render_kpi_card(
                "IndoBERT (Tanpa Aug)",
                f"{ib_no['accuracy_mean']:.2%}",
                f"Macro F1: {ib_no['macro_f1_mean']:.4f} ± {ib_no['macro_f1_sd']:.4f}",
                accent="#0B7A5C",
            )
        with c3:
            _render_kpi_card(
                "BiLSTM (Dengan Aug)",
                f"{bi_aug['accuracy_mean']:.2%}",
                f"Macro F1: {bi_aug['macro_f1_mean']:.4f} ± {bi_aug['macro_f1_sd']:.4f}",
            )
        with c4:
            _render_kpi_card(
                "BiLSTM (Tanpa Aug)",
                f"{bi_no['accuracy_mean']:.2%}",
                f"Macro F1: {bi_no['macro_f1_mean']:.4f} ± {bi_no['macro_f1_sd']:.4f}",
            )

        st.markdown(
            """
            <div class="guide-box">
                <b>Ringkasan temuan perbandingan model:</b> Rata-rata Akurasi <b>IndoBERT</b> (95,73%–96,07%) dan
                <b>Macro F1</b> (0,6809–0,7248) konsisten lebih tinggi daripada baseline <b>BiLSTM</b> (Akurasi 92,37%–92,49%; Macro F1 0,5851–0,5861).
                Berdasarkan tabel laporan per-seed, BiLSTM memperoleh skor F1 = <b>0,0000</b> pada kelas Netral di semua percobaan,
                sedangkan IndoBERT mampu menangkap sebagian sampel Netral meski berkapasitas lebih besar (124,44 juta vs 1,31 juta parameter).
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Grafik perbandingan penuh lebar agar judul, angka, dan legenda terbaca lega
        perf_fig = go.Figure()
        perf_fig.add_trace(
            go.Bar(
                name="Rata-rata Akurasi Uji (%)",
                x=comp_df["Skenario"],
                y=comp_df["accuracy_mean"] * 100,
                error_y=dict(type="data", array=comp_df["accuracy_sd"] * 100, visible=True),
                marker_color="#0B7A5C",
                text=[f"{v * 100:.2f}%" for v in comp_df["accuracy_mean"]],
                textposition="outside",
            )
        )
        perf_fig.add_trace(
            go.Bar(
                name="Rata-rata Macro F1 (%)",
                x=comp_df["Skenario"],
                y=comp_df["macro_f1_mean"] * 100,
                error_y=dict(type="data", array=comp_df["macro_f1_sd"] * 100, visible=True),
                marker_color="#0284C7",
                text=[f"{v * 100:.2f}%" for v in comp_df["macro_f1_mean"]],
                textposition="outside",
            )
        )
        perf_fig = _base_layout(perf_fig, height=380)
        perf_fig.update_layout(
            barmode="group",
            title=dict(text="Perbandingan Akurasi & Macro F1 Antar Model (Rata-rata ± SD, 3 Seed)", font=dict(size=14)),
            yaxis=dict(range=[0, 118], ticksuffix="%", showgrid=True, gridcolor="#E2E8F0", title="Skor (%)"),
            xaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            margin=dict(l=20, r=24, t=68, b=28),
        )
        st.plotly_chart(perf_fig, use_container_width=True, config={"displayModeBar": False})

        with st.expander("Lihat Tabel Lengkap Perbandingan Model & Detail Per Seed"):
            ieee_table = pd.DataFrame(
                {
                    "Skenario Model": comp_df["Skenario"],
                    "Akurasi Uji (Mean ± SD)": [
                        f"{m:.4f} ± {s:.4f}" for m, s in zip(comp_df["accuracy_mean"], comp_df["accuracy_sd"])
                    ],
                    "Macro F1 Uji (Mean ± SD)": [
                        f"{m:.4f} ± {s:.4f}" for m, s in zip(comp_df["macro_f1_mean"], comp_df["macro_f1_sd"])
                    ],
                    "Val Macro F1 (Mean ± SD)": [
                        f"{m:.4f} ± {s:.4f}" for m, s in zip(comp_df["best_val_macro_f1_mean"], comp_df["best_val_macro_f1_sd"])
                    ],
                    "Parameter (Juta)": [f"{p / 1e6:.2f}M" for p in comp_df["total_parameters_mean"]],
                    "Latensi GPU (ms/sampel)": [
                        f"{m:.2f} ± {s:.2f}"
                        for m, s in zip(comp_df["inference_ms_per_sample_mean"], comp_df["inference_ms_per_sample_sd"])
                    ],
                }
            )
            st.dataframe(ieee_table, use_container_width=True, hide_index=True)

            if not per_seed_df.empty:
                st.markdown("**Hasil Individual Per Seed (`metrics_per_seed.csv`):**")
                seed_view = per_seed_df[
                    ["experiment_id", "model", "augmentation", "seed", "accuracy", "macro_f1", "best_val_macro_f1"]
                ].rename(
                    columns={
                        "experiment_id": "ID Eksperimen",
                        "model": "Model",
                        "augmentation": "Augmentasi",
                        "seed": "Seed",
                        "accuracy": "Akurasi Uji",
                        "macro_f1": "Macro F1 Uji",
                        "best_val_macro_f1": "Val Macro F1 Terbaik",
                    }
                )
                st.dataframe(
                    seed_view,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Akurasi Uji": st.column_config.NumberColumn(format="%.4f"),
                        "Macro F1 Uji": st.column_config.NumberColumn(format="%.4f"),
                        "Val Macro F1 Terbaik": st.column_config.NumberColumn(format="%.4f"),
                    },
                )

    # -----------------------------------------------------------------------
    # Detail Lanjutan: Explainability & Galeri Grafik Asli Penelitian
    # -----------------------------------------------------------------------
    if not tok_df.empty:
        with st.expander("Analisis Kata Berpengaruh (Token Occlusion Importance)"):
            review_ids = tok_df["review_id"].dropna().unique().tolist()
            selected_rid = st.selectbox("Pilih ID ulasan uji:", review_ids)
            sub_tok = tok_df[tok_df["review_id"] == selected_rid].sort_values("importance", ascending=False).head(12)
            if not sub_tok.empty:
                first_row = sub_tok.iloc[0]
                true_id = RAW_TO_DISPLAY.get(str(first_row["true_label"]), str(first_row["true_label"]))
                pred_id = RAW_TO_DISPLAY.get(str(first_row["predicted_label"]), str(first_row["predicted_label"]))
                st.markdown(
                    f"**Label Uji:** `{true_id}` · **Prediksi Model:** `{pred_id}` "
                    f"· **Probabilitas Dasar:** `{first_row['base_probability']:.4f}`"
                )
                st.caption(f"Ulasan: {first_row['text_raw']}")
                tok_fig = go.Figure(
                    go.Bar(
                        x=sub_tok["importance"],
                        y=[f"{t} (#{p})" for t, p in zip(sub_tok["token"], sub_tok["position"])],
                        orientation="h",
                        marker_color=["#059669" if v >= 0 else "#DC2626" for v in sub_tok["importance"]],
                    )
                )
                tok_fig = _base_layout(tok_fig, height=310)
                tok_fig.update_layout(
                    title=dict(text="Dampak Penyamaran Token terhadap Probabilitas Prediksi", font=dict(size=13)),
                    yaxis=dict(autorange="reversed", title=""),
                    xaxis=dict(title="Perubahan Probabilitas (Δ)", showgrid=True, gridcolor="#E2E8F0"),
                )
                st.plotly_chart(tok_fig, use_container_width=True, config={"displayModeBar": False})

    figures_dir = bundle_dir / "figures"
    if figures_dir.exists():
        png_files = sorted(figures_dir.glob("*.png"))
        if png_files:
            with st.expander(f"Galeri Grafik Asli Hasil Penelitian ({len(png_files)} file PNG)"):
                selected_png = st.selectbox(
                    "Pilih file grafik dari folder `figures/`:",
                    options=png_files,
                    format_func=lambda p: p.name,
                )
                st.image(str(selected_png), caption=selected_png.name, use_container_width=True)


# ---------------------------------------------------------------------------
# Entrypoint Utama
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Analisis Sentimen Ulasan — RS Hermina Daan Mogot",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    try:
        bundle_dir, source_note, predictor = init_model_resources()
        metadata, tables = init_research_artifacts(str(bundle_dir))
    except Exception as exc:
        st.error(f"Gagal memuat model IndoBERT dari arsip handover: {exc}")
        st.stop()

    render_sidebar(bundle_dir, source_note, predictor, metadata)

    # Header Dashboard Analitik Ringkas
    st.markdown(
        """
        <div class="app-header">
            <div class="app-kicker">RS Hermina Daan Mogot · Model IndoBERT</div>
            <h1 class="app-title">Dashboard Analisis Sentimen Ulasan Pasien</h1>
            <p class="app-desc">
                Alat bantu untuk mengklasifikasikan ulasan pasien berbahasa Indonesia ke dalam kategori
                <b>Positif</b>, <b>Netral</b>, atau <b>Negatif</b>, lengkap dengan tingkat keyakinan model dan ringkasan distribusi.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_single, tab_batch, tab_research = st.tabs(
        [
            "Analisis Ulasan",
            "Analisis Batch",
            "Dataset & Evaluasi",
        ]
    )

    with tab_single:
        render_single_review_tab(bundle_dir, predictor)

    with tab_batch:
        render_batch_tab(bundle_dir, predictor)

    with tab_research:
        render_research_dashboard_tab(bundle_dir, metadata, tables)


if __name__ == "__main__":
    main()
