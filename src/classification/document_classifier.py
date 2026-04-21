"""Rule-based document classification over normalized OCR text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from src.ocr.result import OCRDocumentResult
from src.utils.config import load_yaml_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ClassificationResult:
    """Classification outcome with predicted type, scores, and matched signals."""

    document_type: str | None
    scores: dict[str, int]
    matched_features: dict[str, list[str]]


@dataclass(frozen=True, slots=True)
class _KeywordRule:
    """Normalized keyword rule used during per-class keyword scoring."""

    raw_keyword: str
    normalized_keyword: str
    weight: int


@dataclass(frozen=True, slots=True)
class _RegexRule:
    """Precompiled regex rule used during per-class regex scoring."""

    pattern: str
    label: str
    weight: int
    compiled: re.Pattern[str]


@dataclass(frozen=True, slots=True)
class _ClassRules:
    """Compiled classifier rules for one document type."""

    keywords: tuple[_KeywordRule, ...]
    regex_rules: tuple[_RegexRule, ...]


class DocumentClassifier:
    """YAML-driven rule-based classifier for receipt/admin medical documents."""

    _PUNCT_TO_SPACE_TRANSLATION = str.maketrans(
        {
            # Curly/smart quotes and common OCR apostrophe variants.
            "‘": " ",
            "’": " ",
            "‚": " ",
            "‛": " ",
            "“": " ",
            "”": " ",
            "„": " ",
            "‟": " ",
            "‹": " ",
            "›": " ",
            "«": " ",
            "»": " ",
            "`": " ",
            "´": " ",
            "'": " ",
            '"': " ",
            # Punctuation that frequently breaks phrase matching in OCR text.
            ",": " ",
            ";": " ",
            ":": " ",
            "|": " ",
            "•": " ",
            "·": " ",
        }
    )

    _MONEY_PATTERN = re.compile(r"\b\d+\.\d{2}\b")
    _REFERRAL_PATTERN = re.compile(r"\brefer(?:ral|red)?\b")

    _MONEY_HIT_THRESHOLD = 3
    _REFERRAL_LONG_TEXT_WORD_THRESHOLD = 80

    _RECEIPT_MONEY_BONUS = 3
    _REFERRAL_PROSE_BONUS = 3
    _MEDICAL_CERTIFICATE_PAIR_BONUS = 4
    _RECEIPT_INVOICE_GST_BONUS = 4

    def __init__(self, config: dict[str, Any]) -> None:
        """
        Initialize classifier with a parsed YAML config mapping.

        Args:
            config (dict[str, Any]): Classifier config loaded from YAML.

        Raises:
            ValueError: If the configuration is invalid.
        """
        self.config = config
        self._validate_config()

        self.min_score_threshold = int(self.config["min_score_threshold"])
        self._compiled_rules = self._compile_rules()

    def classify(self, ocr_result: OCRDocumentResult) -> ClassificationResult:
        """
        Classify a document using OCR output.

        Args:
            ocr_result (OCRDocumentResult): OCR result containing document text.

        Returns:
            ClassificationResult: Predicted class, class scores, and matched features.
        """
        raw_text = ocr_result.full_text
        text = self._normalize_text(raw_text)

        scores, matched_features = self._initialize_scorecards()

        logger.info("Classifying document...")
        logger.debug(
            "Classifier text normalization | raw_chars=%s | normalized_chars=%s",
            len(raw_text),
            len(text),
        )
        if raw_text[:240] != text[:240]:
            logger.debug(
                "Classifier text preview | raw=%r | normalized=%r",
                raw_text[:240],
                text[:240],
            )

        for doc_type, class_rules in self._compiled_rules.items():
            self._score_keywords(
                text,
                doc_type,
                class_rules,
                scores,
                matched_features,
            )
            self._score_regex(
                text,
                doc_type,
                class_rules,
                scores,
                matched_features,
            )

        logger.debug("Classifier: Scoring by additional heuristics.")
        self._apply_heuristics(text, scores, matched_features)

        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
        logger.info(
            "Classification | Best Score: %s (%s) | Scores: %s | Threshold: %s",
            best_score,
            best_type,
            scores,
            self.min_score_threshold,
        )

        if best_score < self.min_score_threshold:
            logger.warning(
                "Classification below threshold; returning unsupported document type. "
                "Check classification rules."
            )
            return ClassificationResult(
                document_type=None,
                scores=scores,
                matched_features=matched_features,
            )

        return ClassificationResult(
            document_type=best_type,
            scores=scores,
            matched_features=matched_features,
        )

    def _initialize_scorecards(self) -> tuple[dict[str, int], dict[str, list[str]]]:
        """
        Build empty score and feature containers for each configured class.

        Returns:
            tuple[dict[str, int], dict[str, list[str]]]: Initialized score maps.
        """
        doc_types = self._compiled_rules.keys()
        scores = {doc_type: 0 for doc_type in doc_types}
        matched_features = {doc_type: [] for doc_type in doc_types}
        return scores, matched_features

    def _score_keywords(
        self,
        text: str,
        doc_type: str,
        class_rules: _ClassRules,
        scores: dict[str, int],
        matched_features: dict[str, list[str]],
    ) -> None:
        """
        Apply keyword-based scoring for one class.

        Args:
            text (str): Normalized OCR text.
            doc_type (str): Document type currently being scored.
            class_rules (_ClassRules): Compiled rules for the document type.
            scores (dict[str, int]): Mutable score mapping.
            matched_features (dict[str, list[str]]): Mutable matched-feature mapping.
        """
        for keyword_rule in class_rules.keywords:
            if (
                keyword_rule.normalized_keyword
                and keyword_rule.normalized_keyword in text
            ):
                scores[doc_type] += keyword_rule.weight
                matched_features[doc_type].append(f"kw:{keyword_rule.raw_keyword}")
                logger.debug(
                    "Keyword Classification | raw=%s | normalized=%s | weight=%s",
                    keyword_rule.raw_keyword,
                    keyword_rule.normalized_keyword,
                    keyword_rule.weight,
                )

    def _score_regex(
        self,
        text: str,
        doc_type: str,
        class_rules: _ClassRules,
        scores: dict[str, int],
        matched_features: dict[str, list[str]],
    ) -> None:
        """
        Apply regex-based scoring for one class.

        Args:
            text (str): Normalized OCR text.
            doc_type (str): Document type currently being scored.
            class_rules (_ClassRules): Compiled rules for the document type.
            scores (dict[str, int]): Mutable score mapping.
            matched_features (dict[str, list[str]]): Mutable matched-feature mapping.
        """
        for regex_rule in class_rules.regex_rules:
            if regex_rule.compiled.search(text):
                scores[doc_type] += regex_rule.weight
                matched_features[doc_type].append(regex_rule.label)
                logger.debug(
                    "Pattern Classification | pattern=%s | label=%s | weight=%s",
                    regex_rule.pattern,
                    regex_rule.label,
                    regex_rule.weight,
                )

    def _compile_rules(self) -> dict[str, _ClassRules]:
        """
        Pre-normalize keywords and precompile regex to avoid per-request repetition.

        Returns:
            dict[str, _ClassRules]: Compiled rules keyed by document type.

        Raises:
            ValueError: If any regex pattern cannot be compiled.
        """
        compiled: dict[str, _ClassRules] = {}

        for doc_type, rules in self.config["classes"].items():
            keyword_rules: list[_KeywordRule] = []
            regex_rules: list[_RegexRule] = []

            for keyword, weight in rules.get("keywords", {}).items():
                raw_keyword = str(keyword)
                keyword_rules.append(
                    _KeywordRule(
                        raw_keyword=raw_keyword,
                        normalized_keyword=self._normalize_text(raw_keyword),
                        weight=int(weight),
                    )
                )

            for raw_rule in rules.get("regex", []):
                pattern = str(raw_rule["pattern"])
                label = str(raw_rule.get("label", f"regex:{pattern}"))
                weight = int(raw_rule["weight"])
                try:
                    compiled_pattern = re.compile(pattern, flags=re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid regex pattern for class '{doc_type}': {pattern}"
                    ) from exc

                regex_rules.append(
                    _RegexRule(
                        pattern=pattern,
                        label=label,
                        weight=weight,
                        compiled=compiled_pattern,
                    )
                )

            compiled[doc_type] = _ClassRules(
                keywords=tuple(keyword_rules),
                regex_rules=tuple(regex_rules),
            )

        return compiled

    def _apply_heuristics(
        self,
        text: str,
        scores: dict[str, int],
        matched_features: dict[str, list[str]],
    ) -> None:
        """
        Apply lightweight heuristic score boosts to reduce brittle rule misses.

        Args:
            text (str): Normalized OCR text.
            scores (dict[str, int]): Mutable class score mapping.
            matched_features (dict[str, list[str]]): Mutable matched-feature mapping.
        """
        # Receipt-like documents tend to contain multiple currency-formatted amounts.
        money_hits = len(self._MONEY_PATTERN.findall(text))
        if money_hits >= self._MONEY_HIT_THRESHOLD and "receipt" in scores:
            scores["receipt"] += self._RECEIPT_MONEY_BONUS
            matched_features["receipt"].append("heuristic:many_money_values")
            logger.debug("Heuristics | Found currency formatted amounts.")

        # Long narrative text with referral terms is characteristic of referral letters.
        if (
            len(text.split()) > self._REFERRAL_LONG_TEXT_WORD_THRESHOLD
            and self._REFERRAL_PATTERN.search(text)
            and "referral_letter" in scores
        ):
            scores["referral_letter"] += self._REFERRAL_PROSE_BONUS
            matched_features["referral_letter"].append("heuristic:long_referral_prose")
            logger.debug("Heuristics | Found long narrative text.")

        # Strong co-occurrence cue for medical certificate documents.
        if (
            "medical certificate" in text
            and "hospital/clinic" in text
            and "medical_certificate" in scores
        ):
            scores["medical_certificate"] += self._MEDICAL_CERTIFICATE_PAIR_BONUS
            matched_features["medical_certificate"].append("heuristic:strong_mc_pair")
            logger.debug("Heuristics | Found references to MC + hospital/clinic.")

        # Invoice + GST often indicates receipt/invoice-style billing text.
        if "invoice" in text and "gst" in text and "receipt" in scores:
            scores["receipt"] += self._RECEIPT_INVOICE_GST_BONUS
            matched_features["receipt"].append("heuristic:invoice_plus_gst")
            logger.debug("Heuristics | Found invoice + GST cues.")

    def _validate_config(self) -> None:
        """
        Validate classifier configuration structure and required fields.

        Raises:
            ValueError: If config is missing required keys or contains invalid types.
        """
        if "min_score_threshold" not in self.config:
            raise ValueError(
                "Classifier config must contain a top-level 'min_score_threshold' key."
            )

        threshold_value = self.config["min_score_threshold"]
        if not isinstance(threshold_value, int):
            raise ValueError("'min_score_threshold' must be an integer.")

        if threshold_value < 0:
            raise ValueError("'min_score_threshold' must be a non-negative integer.")

        if "classes" not in self.config:
            raise ValueError(
                "Classifier config must contain a top-level 'classes' key."
            )

        if not isinstance(self.config["classes"], dict) or not self.config["classes"]:
            raise ValueError("'classes' must be a non-empty dictionary.")

        for doc_type, rules in self.config["classes"].items():
            if not isinstance(rules, dict):
                raise ValueError(f"Rules for class '{doc_type}' must be a dictionary.")

            keywords = rules.get("keywords", {})
            regex_rules = rules.get("regex", [])

            if keywords and not isinstance(keywords, dict):
                raise ValueError(
                    f"'keywords' for class '{doc_type}' must be a dictionary."
                )

            if regex_rules and not isinstance(regex_rules, list):
                raise ValueError(f"'regex' for class '{doc_type}' must be a list.")

            for rule in regex_rules:
                if not isinstance(rule, dict):
                    raise ValueError(
                        f"Each regex rule for class '{doc_type}' must be a mapping."
                    )
                if "pattern" not in rule or "weight" not in rule:
                    raise ValueError(
                        f"Each regex rule for class '{doc_type}' must contain "
                        "'pattern' and 'weight'."
                    )

    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        Normalize OCR text for robust keyword/regex matching.

        Args:
            text (str): Raw OCR text.

        Returns:
            str: Lowercased text with OCR-noise punctuation normalized.
        """
        text = text.lower()
        text = text.translate(DocumentClassifier._PUNCT_TO_SPACE_TRANSLATION)
        text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()


def build_document_classifier(config_path: str | Path) -> DocumentClassifier:
    """
    Build a document classifier from YAML configuration.

    Args:
        config_path (str | Path): Path to classifier YAML config.

    Returns:
        DocumentClassifier: Configured classifier instance.
    """
    config = load_yaml_config(config_path)
    return DocumentClassifier(config=config)
