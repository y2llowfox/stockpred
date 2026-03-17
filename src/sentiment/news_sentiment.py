"""Sentiment analysis for Korean financial news using KR-FinBert-SC."""

import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    SENTIMENT_MA_WINDOWS, SENTIMENT_MODEL,
    SENTIMENT_RECENCY_DECAY_HALFLIFE_HOURS, SOURCE_RELIABILITY,
    SENTIMENT_TIMEFRAMES,
)


class NewsSentimentAnalyzer:
    """Analyzes sentiment of Korean financial news articles."""

    # KR-FinBert-SC label order: negative=0, neutral=1, positive=2
    LABEL_SCORES = {0: -1.0, 1: 0.0, 2: 1.0}
    BATCH_SIZE = 16

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def analyze_text(self, text: str) -> float:
        """Compute sentiment score for a single text.

        Returns:
            Float score in [-1, +1] mapped from model's 3 classes.
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1).squeeze()
        score = sum(
            self.LABEL_SCORES[i] * probs[i].item() for i in range(len(probs))
        )
        return score

    def analyze_text_detailed(self, text: str) -> dict:
        """Compute sentiment score + confidence for a single text.

        Returns:
            dict with 'score', 'confidence' (softmax max probability), 'probs'
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1).squeeze()
        score = sum(
            self.LABEL_SCORES[i] * probs[i].item() for i in range(len(probs))
        )
        confidence = float(probs.max().item())
        return {"score": score, "confidence": confidence, "probs": probs.cpu().numpy()}

    def _analyze_batch(self, texts: list[str]) -> list[float]:
        """Compute sentiment scores for a batch of texts."""
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)
        scores = []
        for i in range(probs.size(0)):
            score = sum(
                self.LABEL_SCORES[j] * probs[i][j].item() for j in range(probs.size(1))
            )
            scores.append(score)
        return scores

    def _analyze_batch_detailed(self, texts: list[str]) -> list[dict]:
        """Compute sentiment scores + confidence for a batch."""
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)
        results = []
        for i in range(probs.size(0)):
            score = sum(
                self.LABEL_SCORES[j] * probs[i][j].item() for j in range(probs.size(1))
            )
            confidence = float(probs[i].max().item())
            results.append({"score": score, "confidence": confidence})
        return results

    # ── 기존 호환 메서드 ──────────────────────────────────────

    def analyze_articles(self, articles: list[dict]) -> pd.DataFrame:
        """Analyze sentiment of a list of article dicts.

        Returns:
            DataFrame with columns: date, title, sentiment_score.
        """
        if not articles:
            return pd.DataFrame(columns=["date", "title", "sentiment_score"])

        titles = [a["title"] for a in articles]
        dates = [a["date"] for a in articles]

        all_scores: list[float] = []
        for start in range(0, len(titles), self.BATCH_SIZE):
            batch = titles[start : start + self.BATCH_SIZE]
            all_scores.extend(self._analyze_batch(batch))

        df = pd.DataFrame({
            "date": pd.to_datetime(dates, errors="coerce"),
            "title": titles,
            "sentiment_score": all_scores,
        })
        df = df.dropna(subset=["date"])
        df = df.sort_values("date", ascending=False).reset_index(drop=True)
        return df

    # ── 심층 분석 (Phase 2) ───────────────────────────────────

    def analyze_article_deep(self, article: dict) -> dict:
        """심층 감성 분석 — 제목+본문, 소스 신뢰도, 시간 감쇠 적용.

        Parameters
        ----------
        article : dict with keys: title, body_snippet, source, date, reliability_weight

        Returns
        -------
        dict : score, weighted_score, confidence, decay_factor, final_score
        """
        title = article.get("title", "")
        body = article.get("body_snippet", "")

        # 제목 분석
        title_result = self.analyze_text_detailed(title) if title else {"score": 0.0, "confidence": 0.0}

        # 본문 분석 (있을 경우)
        if body and len(body.strip()) > 20:
            body_result = self.analyze_text_detailed(body)
            # 가중 결합: 0.3 * title + 0.7 * body
            score = 0.3 * title_result["score"] + 0.7 * body_result["score"]
            # title-body 일치도 기반 confidence
            direction_match = 1.0 if (title_result["score"] * body_result["score"]) >= 0 else 0.5
            confidence = body_result["confidence"] * direction_match
        else:
            score = title_result["score"]
            confidence = title_result["confidence"]

        # 소스 신뢰도 가중
        source = article.get("source", "")
        reliability = article.get("reliability_weight", SOURCE_RELIABILITY.get(source, 0.7))
        weighted_score = score * reliability

        # 시간 감쇠: exp(-λ × hours_elapsed), 반감기 적용
        decay_factor = self._compute_decay(article.get("date", ""))
        final_score = weighted_score * decay_factor

        return {
            "score": score,
            "weighted_score": weighted_score,
            "confidence": confidence,
            "decay_factor": decay_factor,
            "final_score": final_score,
            "reliability_weight": reliability,
        }

    def analyze_articles_deep(self, articles: list[dict]) -> pd.DataFrame:
        """전체 기사에 대해 심층 분석 수행.

        Returns
        -------
        DataFrame : date, title, source, sentiment_score, weighted_score,
                     confidence, decay_factor, final_score, reliability_weight, body_snippet
        """
        if not articles:
            return pd.DataFrame(columns=[
                "date", "title", "source", "sentiment_score", "weighted_score",
                "confidence", "decay_factor", "final_score", "reliability_weight",
                "body_snippet",
            ])

        rows = []
        # 제목 일괄 분석 (속도 최적화)
        titles = [a.get("title", "") for a in articles]
        bodies = [a.get("body_snippet", "") for a in articles]

        title_scores = []
        for start in range(0, len(titles), self.BATCH_SIZE):
            batch = titles[start : start + self.BATCH_SIZE]
            title_scores.extend(self._analyze_batch_detailed(batch))

        # 본문이 있는 기사만 별도 배치 분석
        body_indices = [i for i, b in enumerate(bodies) if b and len(b.strip()) > 20]
        body_texts = [bodies[i] for i in body_indices]
        body_scores = {}
        if body_texts:
            body_results = []
            for start in range(0, len(body_texts), self.BATCH_SIZE):
                batch = body_texts[start : start + self.BATCH_SIZE]
                body_results.extend(self._analyze_batch_detailed(batch))
            for idx, result in zip(body_indices, body_results):
                body_scores[idx] = result

        for i, article in enumerate(articles):
            title_result = title_scores[i]
            source = article.get("source", "")
            reliability = article.get(
                "reliability_weight",
                SOURCE_RELIABILITY.get(source, 0.7),
            )

            if i in body_scores:
                body_result = body_scores[i]
                score = 0.3 * title_result["score"] + 0.7 * body_result["score"]
                direction_match = 1.0 if (title_result["score"] * body_result["score"]) >= 0 else 0.5
                confidence = body_result["confidence"] * direction_match
            else:
                score = title_result["score"]
                confidence = title_result["confidence"]

            weighted_score = score * reliability
            decay_factor = self._compute_decay(article.get("date", ""))
            final_score = weighted_score * decay_factor

            rows.append({
                "date": article.get("date", ""),
                "title": article.get("title", ""),
                "source": source,
                "sentiment_score": score,
                "weighted_score": weighted_score,
                "confidence": confidence,
                "decay_factor": decay_factor,
                "final_score": final_score,
                "reliability_weight": reliability,
                "body_snippet": article.get("body_snippet", ""),
            })

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        df = df.sort_values("date", ascending=False).reset_index(drop=True)
        return df

    def _compute_decay(self, date_str) -> float:
        """시간 감쇠 계수: exp(-λ × hours_elapsed), 반감기 기반."""
        if not date_str:
            return 0.5
        try:
            if isinstance(date_str, str):
                dt = pd.to_datetime(date_str)
            else:
                dt = date_str
            hours_elapsed = max(0, (datetime.now() - dt.to_pydatetime().replace(tzinfo=None)).total_seconds() / 3600)
            lam = math.log(2) / SENTIMENT_RECENCY_DECAY_HALFLIFE_HOURS
            return math.exp(-lam * hours_elapsed)
        except Exception:
            return 0.5

    # ── 멀티 타임프레임 집계 ───────────────────────────────────

    def aggregate_multi_timeframe(
        self, df: pd.DataFrame, timeframes: dict | None = None,
    ) -> dict:
        """각 시간프레임별 감성 통계.

        Parameters
        ----------
        df : DataFrame with 'date' and 'sentiment_score' (or 'final_score')
        timeframes : {name: days} dict, defaults to SENTIMENT_TIMEFRAMES

        Returns
        -------
        dict : {timeframe_name: {avg, article_count, positive_ratio, momentum, volatility}}
        """
        if timeframes is None:
            timeframes = SENTIMENT_TIMEFRAMES

        if df.empty:
            return {name: {"avg": 0.0, "article_count": 0, "positive_ratio": 0.0,
                           "momentum": 0.0, "volatility": 0.0}
                    for name in timeframes}

        score_col = "final_score" if "final_score" in df.columns else "sentiment_score"
        now = pd.Timestamp.now()
        result = {}

        for name, days in timeframes.items():
            cutoff = now.normalize() if days == 0 else now - pd.Timedelta(days=days)
            window = df[df["date"] >= cutoff]

            if window.empty:
                result[name] = {"avg": 0.0, "article_count": 0, "positive_ratio": 0.0,
                                "momentum": 0.0, "volatility": 0.0}
                continue

            scores = window[score_col]
            # 모멘텀: 일별 평균 변화율
            daily = window.groupby(window["date"].dt.date)[score_col].mean()
            momentum = float(daily.diff().mean()) if len(daily) > 1 else 0.0

            result[name] = {
                "avg": float(scores.mean()),
                "article_count": len(window),
                "positive_ratio": float((scores > 0).sum() / len(scores)),
                "momentum": momentum,
                "volatility": float(scores.std()) if len(scores) > 1 else 0.0,
            }

        return result

    # ── 기존 호환 ─────────────────────────────────────────────

    def aggregate_daily(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate per-article sentiments into daily statistics."""
        if sentiment_df.empty:
            return pd.DataFrame(
                columns=["date", "avg_sentiment", "positive_ratio",
                         "sentiment_ma3", "sentiment_ma5"]
            )

        df = sentiment_df.copy()
        df["date"] = df["date"].dt.date

        daily = df.groupby("date").agg(
            avg_sentiment=("sentiment_score", "mean"),
            positive_ratio=("sentiment_score", lambda s: (s > 0).sum() / len(s)),
        ).reset_index()

        daily = daily.sort_values("date").reset_index(drop=True)

        for window in SENTIMENT_MA_WINDOWS:
            col_name = f"sentiment_ma{window}"
            daily[col_name] = (
                daily["avg_sentiment"].rolling(window=window, min_periods=1).mean()
            )

        daily = daily.sort_values("date", ascending=False).reset_index(drop=True)
        return daily
