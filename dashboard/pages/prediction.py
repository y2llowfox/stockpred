"""Prediction 페이지 — 모델 비교, 예측 이력, 피처 중요도, 예측 신뢰도."""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import TICKERS, PROCESSED_DIR, MODEL_DIR
from dashboard.components.charts import (
    prediction_overlay_chart,
    feature_importance_chart,
)


# ── 캐시 데이터 로더 ────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_predictions(ticker_code: str) -> Optional[pd.DataFrame]:
    """예측 결과 CSV를 로드 (모델별 컬럼: pred_lstm, pred_xgb, pred_ensemble 등)."""
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_predictions.csv",
        MODEL_DIR / f"{ticker_code}_predictions.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            return df
    return None


@st.cache_data(ttl=300)
def _load_price_data(ticker_code: str) -> Optional[pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_features.csv",
        PROCESSED_DIR / f"{ticker_code}.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


@st.cache_data(ttl=300)
def _load_feature_importance(ticker_code: str) -> Optional[dict]:
    """XGBoost 피처 중요도를 로드 (joblib 또는 JSON)."""
    json_path = MODEL_DIR / f"{ticker_code}_xgb_importance.json"
    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)

    joblib_path = MODEL_DIR / f"{ticker_code}_xgb_importance.joblib"
    if joblib_path.exists():
        try:
            import joblib
            return joblib.load(joblib_path)
        except ImportError:
            pass
    return None


@st.cache_data(ttl=300)
def _load_model_metrics(ticker_code: str) -> dict:
    """모델별 평가 지표를 로드."""
    metrics = {}
    for model_name in ["lstm", "xgb", "ensemble"]:
        path = MODEL_DIR / f"{ticker_code}_{model_name}_metrics.json"
        if path.exists():
            with open(path) as f:
                metrics[model_name] = json.load(f)
    # 단일 통합 metrics 파일도 확인
    unified = MODEL_DIR / f"{ticker_code}_metrics.json"
    if unified.exists() and not metrics:
        with open(unified) as f:
            metrics["ensemble"] = json.load(f)
    return metrics


# ── 렌더 ────────────────────────────────────────────────────

def render() -> None:
    """Prediction 페이지를 렌더링한다."""
    ticker_name = st.session_state.get("selected_ticker_name", list(TICKERS.keys())[0])
    ticker_code = st.session_state.get("selected_ticker_code", TICKERS[ticker_name])

    st.header(f"Prediction -- {ticker_name} ({ticker_code})")

    preds = _load_predictions(ticker_code)
    if preds is None:
        st.warning(
            "예측 데이터가 없습니다. 모델 학습 및 예측 파이프라인을 먼저 실행하세요.\n\n"
            "```bash\n"
            "python -m src.models.lstm_model\n"
            "python -m src.models.xgboost_model\n"
            "python -m src.models.ensemble\n"
            "```"
        )
        return

    # ── 1) 모델 비교 ──────────────────────────────────────
    st.subheader("모델별 예측 비교 (LSTM / XGBoost / Ensemble)")

    model_metrics = _load_model_metrics(ticker_code)
    model_pred_cols = [c for c in preds.columns if c.startswith("pred_")]

    if model_pred_cols:
        # 최신 예측값 카드
        metric_cols = st.columns(len(model_pred_cols))
        for i, col_name in enumerate(model_pred_cols):
            label = col_name.replace("pred_", "").upper()
            latest_val = preds[col_name].dropna().iloc[-1] if not preds[col_name].dropna().empty else None
            with metric_cols[i]:
                if latest_val is not None:
                    st.metric(f"{label} 예측가", f"{latest_val:,.0f}원")
                else:
                    st.metric(f"{label} 예측가", "N/A")

        # 모델별 정확도 비교 테이블
        if model_metrics:
            st.markdown("**모델 평가 지표**")
            rows = []
            for model_name, m in model_metrics.items():
                rows.append({
                    "모델": model_name.upper(),
                    "RMSE": m.get("rmse", "N/A"),
                    "MAE": m.get("mae", "N/A"),
                    "방향 정확도(%)": m.get("direction_accuracy", "N/A"),
                    "R2": m.get("r2", "N/A"),
                })
            if rows:
                st.dataframe(pd.DataFrame(rows).set_index("모델"), use_container_width=True)
    else:
        # pred_ 접두사 없는 경우 — predicted / actual 컬럼 사용
        if "predicted" in preds.columns or "Predicted" in preds.columns:
            pred_col = "Predicted" if "Predicted" in preds.columns else "predicted"
            latest_pred = preds[pred_col].dropna().iloc[-1]
            st.metric("앙상블 예측가", f"{latest_pred:,.0f}원")
        if model_metrics:
            for model_name, m in model_metrics.items():
                with st.expander(f"{model_name.upper()} 평가 지표"):
                    for key, val in m.items():
                        if isinstance(val, float):
                            st.write(f"**{key}**: {val:.4f}")
                        else:
                            st.write(f"**{key}**: {val}")

    st.markdown("---")

    # ── 2) 예측 신뢰도 ────────────────────────────────────
    st.subheader("예측 신뢰도")
    if "confidence" in preds.columns:
        latest_conf = preds["confidence"].iloc[-1]
        st.progress(min(max(int(latest_conf * 100), 0), 100))
        st.caption(f"신뢰도: {latest_conf:.1%}")
    elif "pred_std" in preds.columns:
        latest_std = preds["pred_std"].iloc[-1]
        st.info(f"예측 표준편차: {latest_std:,.0f}원 (낮을수록 신뢰도 높음)")
    else:
        st.info("신뢰도 데이터가 포함되지 않았습니다. 앙상블 모델의 예측 분산을 참고하세요.")

    st.markdown("---")

    # ── 3) 예측 이력 테이블 ────────────────────────────────
    st.subheader("예측 이력 (최근 30일)")
    display_preds = preds.tail(30).sort_index(ascending=False)
    st.dataframe(display_preds, use_container_width=True, height=400)

    st.markdown("---")

    # ── 4) 피처 중요도 ────────────────────────────────────
    st.subheader("피처 중요도 (XGBoost)")
    importances = _load_feature_importance(ticker_code)
    if importances:
        # 상위 20개만 표시
        if len(importances) > 20:
            sorted_imp = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True)[:20])
        else:
            sorted_imp = importances
        fig = feature_importance_chart(sorted_imp)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            "피처 중요도 데이터가 없습니다. XGBoost 학습 후 생성됩니다.\n\n"
            "```bash\npython -m src.models.xgboost_model\n```"
        )
