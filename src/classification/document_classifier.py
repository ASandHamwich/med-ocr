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


class DocumentClassifier:
    """
    Rule-based document classifier driven by YAML configuration.
    """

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

    def __init__(self, config: dict[str, Any]):
        """
        Initialize a rule-based document classifier.

        Args:
            config (dict[str, Any]): Classifier config mapping loaded from YAML.
            min_score_threshold (int): Minimum score required to return a class.
        """
        self.config = config
        self.min_score_threshold = self.config["min_score_threshold"]
        self._validate_config()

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

        scores: dict[str, int] = {}
        matched_features: dict[str, list[str]] = {}
        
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

        for doc_type, rules in self.config["classes"].items():
            scores[doc_type] = 0
            matched_features[doc_type] = []

            # Keyword scoring
            for keyword, weight in rules.get("keywords", {}).items():
                normalized_keyword = self._normalize_text(keyword)
                if normalized_keyword and normalized_keyword in text:
                    scores[doc_type] += int(weight)
                    matched_features[doc_type].append(f"kw:{keyword}")
                    logger.debug(
                        "Keyword Classification | raw=%s | normalized=%s | weight=%s",
                        keyword,
                        normalized_keyword,
                        weight,
                    )

            # Regex scoring
            for rule in rules.get("regex", []):
                pattern = rule["pattern"]
                weight = int(rule["weight"])
                label = rule.get("label", f"regex:{pattern}")

                if re.search(pattern, text, flags=re.IGNORECASE):
                    scores[doc_type] += weight
                    matched_features[doc_type].append(label)
                    logger.debug(
                        "Pattern Classification | pattern=%s | label=%s | weight=%s",
                        pattern,
                        label,
                        weight,
                    )

        # Optional heuristics
        logger.debug("Classifier: Scoring by additional heuristics.")
        self._apply_heuristics(text, scores, matched_features)

        # Computing scores
        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]
        logger.info(
            "Classification | Best Score: %s (%s) | Scores: %s | Threshold: %s",
            best_score,
            best_type,
            scores,
            self.min_score_threshold,
        )

        # If minimum threshold cannot be met
        if best_score < self.min_score_threshold:
            logger.warning(
                "Classification below threshold; returning unsupported document type. Check your classification rules."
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

    def _apply_heuristics(
        self,
        text: str,
        scores: dict[str, int],
        matched_features: dict[str, list[str]],
    ) -> None:
        """
        Additional lightweight heuristic boosts. 

        Args:
            text (str): Normalized OCR text.
            scores (dict[str, int]): Mutable class score mapping.
            matched_features (dict[str, list[str]]): Mutable matched-feature mapping.

        Returns:
            None
        """

        # Receipt-like documents tend to contain multiple currency-formatted amounts.
        money_hits = len(re.findall(r"\b\d+\.\d{2}\b", text))
        if money_hits >= 3 and "receipt" in scores:
            scores["receipt"] += 3
            matched_features["receipt"].append("heuristic:many_money_values")
            logger.debug("Heuristics | Found currency formatted amounts.")

        # Long narrative text with referral terms is characteristic of referral letters.
        if (
            len(text.split()) > 80
            and re.search(r"\brefer(?:ral|red)?\b", text)
            and "referral_letter" in scores
        ):
            scores["referral_letter"] += 3
            matched_features["referral_letter"].append("heuristic:long_referral_prose")
            logger.debug("Heuristics | Found long narrative text.")

        # Strong co-occurrence cue for medical certificate documents.
        if (
            "medical certificate" in text
            and "hospital/clinic" in text
            and "medical_certificate" in scores
        ):
            scores["medical_certificate"] += 4
            matched_features["medical_certificate"].append("heuristic:strong_mc_pair")
            logger.debug("Heuristics | Found references to MC + hospital/clinic.")

        # Invoice + GST often indicates receipt/invoice-style billing text.
        if "invoice" in text and "gst" in text and "receipt" in scores:
            scores["receipt"] += 4
            matched_features["receipt"].append("heuristic:invoice_plus_gst")
            logger.debug("Heuristics | Found GST in text.")


    def _validate_config(self) -> None:
        """
        Validate classifier configuration structure and required fields.

        Args:
            None

        Returns:
            None

        Raises:
            ValueError: If config is missing required keys or contains invalid types.
        """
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
                if "pattern" not in rule or "weight" not in rule:
                    raise ValueError(
                        f"Each regex rule for class '{doc_type}' must contain "
                        "'pattern' and 'weight'."
                    )

    @staticmethod
    def _normalize_text(text: str) -> str:
        """
        Normalize OCR text for rule matching.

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


def build_document_classifier(
    config_path: str | Path,
) -> DocumentClassifier:
    """
    Build a document classifier from YAML configuration.

    Args:
        config_path (str | Path): Path to classifier YAML config.

    Returns:
        DocumentClassifier: Configured classifier instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config payload is invalid.
    """
    config = load_yaml_config(config_path)
    return DocumentClassifier(config=config)
