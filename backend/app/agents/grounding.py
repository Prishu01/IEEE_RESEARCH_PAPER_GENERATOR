"""
Domain-Independent Grounding & Fact Sheet Engine
────────────────────────────────────────────────
Primary allow-list grounding mechanism shared by WriterAgent and ReviewerAgent:
  1. Extracts a structured FactSheet strictly from user inputs (ResearchPaperInput).
  2. Extracts concrete specifics across any domain (numbers with or without units,
     hyperparameters, metrics, version strings, hyphenated/alphanumeric IDs,
     CamelCase tools/models, unlisted acronyms, and proper-noun tools/datasets).
  3. Supports a [n] citation exception: specifics appearing in a sentence that
     carries citation [n] are allowed if backed by reference [n]'s title,
     abstract, venue, or authors in LiteratureOutput.
"""

from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Optional, Set, Tuple
from pydantic import BaseModel, Field

from app.schemas.paper import (
    LiteratureOutput,
    PaperReference,
    ResearchPaperInput,
)

# Characters normalized during grounding comparison (handles Unicode hyphens/spaces)
GROUNDING_CHAR_TRANS = str.maketrans({
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u202f": " ",
})

def normalize_unicode_text(text: str) -> str:
    """
    Map Unicode hyphen/minus variants (U+2010, U+2011, U+2012, U+2013, U+2212) to "-"
    and narrow/non-breaking spaces to " ". The mapping is 1:1 per character, so
    string offsets are preserved.
    """
    return (text or "").translate(GROUNDING_CHAR_TRANS)


# Evaluation-metric vocabulary that must never be treated as a model/tool identifier
_METRIC_TERM_RE = re.compile(
    r"^(?:F1(?:[-\s]?scores?)?|F[-\s]?measures?|F[-\s]?scores?|F[-\s]?beta|"
    r"R[-\s]?squared|R2|R\^2|adjusted[-\s]R[-\s]?squared|"
    r"top[-\s]?\d{1,2}(?:[-\s]accuracy)?|mAP(?:@[\d.:]+)?|mAP\d{0,2}|"
    r"precision|recall|accuracy|AUC|ROC[-\s]?AUC|AUROC|AUPRC|IoU|mIoU|"
    r"BLEU(?:[-\s]?\d)?|ROUGE(?:[-\s]?[L12])?|RMSE|MAE|MSE|MAPE|PSNR|SSIM)$",
    re.IGNORECASE,
)


def is_metric_term(token: str) -> bool:
    """True for evaluation-metric words such as F1-score, F-measure, R-squared, top-1, mAP."""
    return bool(_METRIC_TERM_RE.match(normalize_unicode_text(token).strip(" .,;:()")))


SENTENCE_SPLIT_RE = re.compile(
    r"(?<!Fig\.)(?<!et al\.)(?<!Prof\.)(?<!Dr\.)(?<!vs\.)(?<!e\.g\.)(?<!i\.e\.)(?<=[.!?])\s+"
)

CITATION_EXPR_RE = re.compile(
    r"\[(\d+)\]\s*[-–\u2010-\u2012\u2212]\s*\[(\d+)\]|\[([0-9,\s\-–\u2010-\u2012\u2212]+)\]"
)

NON_TOOL_CAMELCASE: Set[str] = {
    "arxiv", "github", "gitlab", "ieee", "ieeetran", "latex", "bibtex",
    "javascript", "typescript", "postscript", "chatgpt", "dataframe", "dataframes",
}

SAFE_HYPHEN_SEGMENTS: Set[str] = {
    "bit", "way", "stage", "step", "fold", "class", "layer", "shot", "hop",
}

_SAFE_COMPOUND_SUFFIXES: Set[str] = {
    "based", "driven", "powered", "assisted", "enabled", "oriented", "focused",
    "aware", "compliant", "accelerated", "level", "scale", "like", "free",
    "only", "wise", "type", "related", "specific", "agnostic", "independent",
    "friendly", "tolerant", "intensive", "critical", "ready", "grade",
}

VERSION_STOPWORDS: Set[str] = {
    "fig", "figure", "table", "section", "v1", "v2", "v3", "eq", "equation",
    "at", "of", "by", "in", "is", "are", "was", "were", "for", "with", "from",
    "to", "on", "as", "or", "and", "per", "than", "about", "around", "nearly",
    "over", "under", "approx", "reaches", "reached", "achieves", "achieved",
    "yields", "delivers", "equals", "ratio", "score", "tier", "phase", "step",
    "stage", "release", "version", "build", "layer",
}

OUTCOME_CLAIM_PATTERNS: Tuple[str, ...] = (
    r"\b(?:preliminary|initial|early)\s+(?:qualitative\s+|quantitative\s+)?(?:evaluations?|assessments?|results?|findings?|experiments?|tests?)\s+(?:demonstrate|indicate|suggest|show|confirm|reveal)\b",
    r"\b(?:early|initial)\s+(?:qualitative\s+)?results\b",
    r"\b(?:the\s+study|these\s+results|this\s+work|overall,?\s+the\s+results)\s+demonstrates?\s+the\s+feasibility\b",
    r"\bdemonstrates?\s+the\s+feasibility\b",
)

# Generic domain-neutral acronyms (structural, compute, or common metric abbreviations
# when used conceptually without invented numeric values).
_UNIVERSAL_ACRONYMS: Set[str] = {
    "IEEE", "FIG", "EQ", "API", "APIS", "REST", "JSON", "HTTP", "HTTPS", "URL",
    "URLS", "URI", "DOI", "PDF", "PDFS", "CSV", "XML", "HTML", "CSS", "SQL",
    "GET", "POST", "PUT", "DELETE", "PATCH",
    "AI", "ML", "DL", "NLP", "CV", "IOT", "IIOT", "LLM", "LLMS", "RAG",
    "CNN", "CNNS", "RNN", "RNNS", "LSTM", "LSTMS", "GRU", "GAN", "GANS",
    "CPU", "CPUS", "GPU", "GPUS", "RAM", "ROM", "OS", "UI", "UX", "ID", "IDS",
    "RGB", "DC", "AC", "RMS", "SNR", "PSNR", "SSIM", "RMSE", "MAE", "MSE",
    "MAPE", "AUC", "ROC", "F1", "BLEU", "ROUGE", "FPS", "IOU", "THD", "SOC",
    "ROI", "KPI", "SLA", "ETL", "LMS", "PH", "ECG", "EEG", "EMG", "CT", "MRI",
    "USA", "UK", "EU", "COVID", "2D", "3D", "CO2", "H2O",
    # Roman numerals
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII",
}

# Capitalized generic academic/technical words that must not false-positive when
# capitalized mid-sentence or after a section/preposition cue.
_GENERIC_PROPER_WORDS: Set[str] = {
    # Document & academic structure
    "abstract", "introduction", "related", "work", "methodology", "method",
    "methods", "implementation", "results", "discussion", "conclusion",
    "future", "references", "appendix", "section", "sections", "figure",
    "figures", "table", "tables", "equation", "equations", "algorithm",
    "algorithms", "theorem", "lemma", "phase", "stage", "step", "tier",
    "overview", "background", "motivation", "evaluation", "experiments",
    "experimental", "analysis", "system", "architecture", "framework",
    "pipeline", "workflow", "module", "modules", "component", "components",
    "proposed", "approach", "design", "model", "models", "baseline",
    "baselines", "benchmark", "benchmarks", "dataset", "datasets", "corpus",
    "data", "training", "testing", "validation", "inference", "deployment",
    # Generic technical nouns & concepts across engineering/CS
    "deep", "machine", "learning", "neural", "network", "networks",
    "artificial", "intelligence", "computer", "vision", "natural", "language",
    "processing", "signal", "signals", "image", "images", "video", "audio",
    "text", "document", "documents", "vector", "vectors", "embedding",
    "embeddings", "similarity", "cosine", "retrieval", "augmented",
    "generation", "classification", "regression", "clustering", "detection",
    "segmentation", "tracking", "forecasting", "prediction", "anomaly",
    "anomalies", "optimization", "control", "controller", "feedback",
    "sensor", "sensors", "actuator", "actuators", "gateway", "edge", "cloud",
    "server", "client", "database", "index", "query", "queries", "response",
    "responses", "feature", "features", "extraction", "selection",
    "representation", "attention", "transformer", "transformers",
    "convolutional", "recurrent", "reinforcement", "supervised",
    "unsupervised", "real", "time", "real-time", "high", "low", "multi",
    "cross", "grid", "smart", "power", "voltage", "current", "frequency",
    "energy", "load", "fault", "patient", "patients", "clinical", "medical",
    "financial", "market", "risk", "portfolio", "security", "intrusion",
    "packet", "packets", "traffic", "routing", "student", "students",
    "student-centered", "adaptive", "robot", "robotics", "autonomous",
    "embedded", "firmware", "hardware", "software", "web", "mobile",
    "accuracy", "precision", "recall", "latency", "throughput", "memory",
    "storage", "metric", "metrics", "performance", "error", "loss", "rate",
    # Mathematical / statistical eponyms & common proper-like terms
    "bayesian", "gaussian", "kalman", "markov", "fourier", "euclidean",
    "cartesian", "laplacian", "poisson", "bernoulli", "jacobian", "hessian",
    "monte", "carlo", "shannon", "nyquist", "butterworth", "chebyshev",
    "boltzmann", "lagrangian", "hamiltonian", "pearson", "spearman",
    "wilcoxon", "anova", "hilbert", "wavelet", "softmax", "sigmoid",
    "relu", "adam", "sgd", "attention", "backpropagation",
    # Determiners/pronouns/connectors/months/days/common academic verbs & adverbs
    "the", "and", "for", "with", "from", "into", "onto", "upon", "over",
    "under", "between", "through", "during", "within", "without", "using",
    "based", "this", "that", "these", "those", "each", "every", "both",
    "such", "other", "another", "some", "many", "several", "various",
    "prior", "existing", "modern", "conventional", "traditional", "standard",
    "after", "before", "following", "regarding", "concerning", "given",
    "compared", "unlike", "while", "whereas", "although", "though", "because",
    "since", "when", "where", "how", "what", "which", "whose", "however",
    "moreover", "furthermore", "additionally", "besides", "meanwhile",
    "therefore", "thus", "hence", "consequently", "accordingly", "instead",
    "conversely", "alternatively", "specifically", "notably", "importantly",
    "finally", "overall", "generally", "typically", "usually", "often",
    "currently", "recently", "previously", "originally", "primarily", "mainly",
    "first", "second", "third", "fourth", "fifth", "next", "then", "here",
    "use", "uses", "used", "using", "achieve", "achieves", "achieved",
    "provide", "provides", "provided", "enable", "enables", "enabled",
    "support", "supports", "supported", "contain", "contains", "produce",
    "produces", "produced", "deliver", "delivers", "delivered", "perform",
    "performs", "performed", "apply", "applies", "applied", "compute",
    "computes", "computed", "extract", "extracts", "extracted", "handle",
    "handles", "handled", "ensure", "ensures", "ensured", "generate",
    "generates", "generated", "evaluate", "evaluates", "evaluated",
    "demonstrate", "demonstrates", "demonstrated", "illustrate", "illustrates",
    "summarize", "summarizes", "summarized", "represent", "represents",
    "include", "includes", "included", "require", "requires", "required",
    "collect", "collects", "collected", "monitor", "monitors", "monitored",
    "detect", "detects", "detected", "predict", "predicts", "predicted",
    "classify", "classifies", "classified", "segment", "segments",
    "process", "processes", "processed", "train", "trains", "trained",
    "test", "tests", "tested", "validate", "validates", "validated",
    "measure", "measures", "measured", "reduce", "reduces", "reduced",
    "improve", "improves", "improved", "enhance", "enhances", "enhanced",
    "maintain", "maintains", "maintained", "construct", "constructs",
    "integrate", "integrates", "integrated", "combine", "combines",
    "leverage", "leverages", "employ", "employs", "utilize", "utilizes",
    "track", "tracks", "tracked", "store", "stores", "stored", "retrieve",
    "retrieves", "retrieved", "query", "parse", "parses", "parsed",
    "build", "builds", "built", "run", "runs", "map", "maps", "mapped",
    "present", "presents", "presented", "propose", "proposes",
    "preprocessing", "postprocessing", "automated", "manual", "dynamic",
    "static", "hybrid", "modular", "scalable", "efficient", "robust",
    "flexible", "lightweight", "interactive", "quantitative", "qualitative",
    "official", "private", "public",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "internet", "things", "world", "wide", "research", "study", "studies",
    "paper", "authors", "work", "not", "provided", "none", "null", "true", "false",
}


def norm_for_grounding(text: str) -> str:
    """Normalize hyphens, non-breaking spaces, and whitespace for comparison."""
    return re.sub(r"\s+", " ", text.translate(GROUNDING_CHAR_TRANS)).strip().lower()


def build_user_allowlist(input_data: ResearchPaperInput) -> Tuple[str, str]:
    """Return normalized allow-list strings (spaced and compact) from all user input fields."""
    input_parts = [
        input_data.title or "",
        input_data.problem_statement or "",
        input_data.description or "",
        " ".join(input_data.technologies or []),
        input_data.dataset or "",
        input_data.methodology or "",
        input_data.results or "",
        input_data.target_venue or "",
    ] + _extra_fact_fields(input_data)
    joined = " ".join(input_parts)
    norm = norm_for_grounding(joined)
    return norm, norm.replace(" ", "")


def is_token_grounded(token: str, allowed_norm: str, allowed_compact: str) -> bool:
    """True if normalized token (with hyphens or spaces) appears in an allow-list."""
    norm = norm_for_grounding(token)
    if not norm:
        return True
    if not allowed_norm:
        return False

    # Pure numbers must match at numeric boundaries (prevent "5" matching "50" or "5.2")
    if re.fullmatch(r"\d+(?:\.\d+)?", norm):
        return bool(re.search(rf"(?<![\d.]){re.escape(norm)}(?![\d.])", allowed_norm))

    # Comma-formatted pure integer like "10,000"
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", norm):
        digits = norm.replace(",", "")
        return (
            bool(re.search(rf"(?<![\d.,]){re.escape(norm)}(?![\d.])", allowed_norm))
            or bool(re.search(rf"(?<![\d.,]){re.escape(digits)}(?![\d.])", allowed_norm))
        )

    variants = (norm, norm.replace("-", " "))
    for var in variants:
        if len(var) <= 4 and re.fullmatch(r"[a-z0-9]+", var):
            if re.search(rf"(?<![a-z0-9]){re.escape(var)}(?![a-z0-9])", allowed_norm):
                return True
        elif var[0].isdigit():
            if re.search(rf"(?<![\d.]){re.escape(var)}", allowed_norm):
                return True
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(var)}(?![a-z0-9])", allowed_norm):
                return True

    compact_var = norm.replace(" ", "")
    hyphen_compact = norm.replace("-", "")
    for cvar in (compact_var, hyphen_compact):
        if len(cvar) <= 4 and re.fullmatch(r"[a-z0-9]+", cvar):
            continue
        if cvar[0].isdigit():
            if re.search(rf"(?<![\d.]){re.escape(cvar)}", allowed_compact):
                return True
        elif cvar in allowed_compact:
            return True

    return False


def split_sentences(text: str) -> List[str]:
    """Split text into sentences without breaking on abbreviations like 'Fig.' or 'et al.'."""
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]


def expand_citation_match(m: re.Match, valid_ref_numbers: Set[int]) -> List[int]:
    """Expand a bracketed citation match ([5], [1, 3], [1-3], or [1]-[3]) to valid ints."""
    nums: List[int] = []
    if m.group(1) and m.group(2):
        a, b = int(m.group(1)), int(m.group(2))
        lo, hi = min(a, b), max(a, b)
        if hi - lo <= 30:
            nums.extend(n for n in range(lo, hi + 1) if n in valid_ref_numbers)
    else:
        inner = m.group(3) or ""
        for part in re.split(r"[,\s]+", inner):
            part = part.strip()
            if not part:
                continue
            range_m = re.match(r"^(\d+)[\-–\u2010-\u2012\u2212](\d+)$", part)
            if range_m:
                a, b = int(range_m.group(1)), int(range_m.group(2))
                lo, hi = min(a, b), max(a, b)
                if hi - lo <= 30:
                    nums.extend(n for n in range(lo, hi + 1) if n in valid_ref_numbers)
            elif part.isdigit():
                val = int(part)
                if val in valid_ref_numbers:
                    nums.append(val)
    return nums


def extract_sentence_citation_numbers(
    sentence: str,
    valid_ref_numbers: Optional[Set[int]] = None,
) -> List[int]:
    """Return cited reference integers appearing in a single sentence."""
    nums: List[int] = []
    seen: Set[int] = set()
    for m in CITATION_EXPR_RE.finditer(sentence):
        if valid_ref_numbers is not None:
            cand = expand_citation_match(m, valid_ref_numbers)
        else:
            cand = expand_citation_match(m, set(range(1, 500)))
        for n in cand:
            if n not in seen:
                seen.add(n)
                nums.append(n)
    return nums


def build_sentence_citation_allowlist(
    sentence: str,
    literature: Optional[LiteratureOutput],
) -> Tuple[str, str]:
    """
    Build normalized allow-list text from the title, abstract, venue, and authors
    of all references [n] cited inside `sentence`.
    """
    if literature is None or not literature.papers:
        return "", ""

    ref_by_num: Dict[int, PaperReference] = {p.ref_number: p for p in literature.papers}
    cited_nums = extract_sentence_citation_numbers(sentence, set(ref_by_num.keys()))
    if not cited_nums:
        return "", ""

    parts: List[str] = []
    for n in cited_nums:
        ref = ref_by_num.get(n)
        if not ref:
            continue
        parts.append(ref.title or "")
        if ref.abstract:
            parts.append(ref.abstract)
        if ref.venue:
            parts.append(ref.venue)
        if ref.authors:
            parts.append(" ".join(ref.authors))

    norm = norm_for_grounding(" ".join(parts))
    return norm, norm.replace(" ", "")


def sentence_has_uncited_rw_claim(sentence: str) -> bool:
    """True if a Related Work sentence asserts 'validated'/'demonstrated'/'shown in prior' with no [n] citation."""
    if CITATION_EXPR_RE.search(sentence):
        return False
    return bool(
        re.search(
            r"\b(?:validated|demonstrated)\b|\bshown\s+in\s+prior\b|\bin\s+prior\s+(?:retrieval\s+)?(?:studies|work|research|literature)\b",
            sentence,
            re.IGNORECASE,
        )
    )


def is_hyphenated_model_id(token: str) -> bool:
    """Detect hyphenated model/protocol/dataset IDs like all-MiniLM-L6-v2, MobileNetV3-small, NSL-KDD, MIT-BIH."""
    if is_metric_term(token):
        return False
    norm = norm_for_grounding(token)
    parts = [p for p in norm.split("-") if p]
    if len(parts) < 2:
        return False
    if parts[-1] in _SAFE_COMPOUND_SUFFIXES:
        return False
    if parts[-1] in {"small", "large", "base", "tiny", "mini", "nano", "xl", "xxl"} and any(
        ch.isupper() for ch in token
    ):
        return True
    if norm.startswith((
        "all-", "bge-", "e5-", "text-embedding-", "gpt-", "llama-", "claude-",
        "bert-", "roberta-", "qwen", "mistral-", "yolov", "resnet-", "mobilenet",
    )):
        return True
    if any(p in SAFE_HYPHEN_SEGMENTS for p in parts):
        return False

    orig_parts = [p for p in token.translate(GROUNDING_CHAR_TRANS).split("-") if p]
    # Digits mixed with letters in any part (e.g. CIFAR-10, NS-3, UNSW-NB15, IEEE-14, T5-base)
    has_mixed_alnum = any(re.search(r"[a-z]+\d+|\d+[a-z]+", p) for p in parts)
    if has_mixed_alnum:
        return True
    if any(p.isdigit() for p in parts) and any(any(c.isupper() for c in p) for p in orig_parts):
        return True

    # Two or more uppercase/CamelCase segments such as NSL-KDD, MIT-BIH, OPC-UA, Modbus-TCP
    if all(re.match(r"^[A-Z]", p) for p in orig_parts):
        has_allcaps_or_camel = any(
            (len(p) >= 2 and p.isupper() and p not in _UNIVERSAL_ACRONYMS)
            or bool(re.match(r"^[A-Z][a-z0-9]+[A-Z]", p))
            for p in orig_parts
        )
        all_generic = all(p.lower() in _GENERIC_PROPER_WORDS or p.upper() in _UNIVERSAL_ACRONYMS for p in orig_parts)
        if has_allcaps_or_camel and not all_generic:
            return True

    return False


# ── Fact Sheet Step ───────────────────────────────────────────────────────────

class FactSheet(BaseModel):
    """Structured inventory of user-supplied facts the WriterAgent may state."""
    title: str
    problem_summary: str
    description_summary: str
    technologies: List[str] = Field(default_factory=list)
    dataset: Optional[str] = None
    methodology_points: List[str] = Field(default_factory=list)
    stated_specifics: List[str] = Field(default_factory=list)
    results: Optional[str] = None
    has_results: bool = False
    target_venue: Optional[str] = None
    hardware_components: Optional[str] = None
    key_parameters: Optional[str] = None
    num_experiments: Optional[str] = None
    evaluation_metrics: Optional[str] = None
    tool_versions: Optional[str] = None
    limitations: Optional[str] = None
    future_work: Optional[str] = None


class SpecificItem(NamedTuple):
    text: str
    category: str
    reason: str
    placeholder: str
    start: int
    end: int


def extract_fact_sheet(input_data: ResearchPaperInput) -> FactSheet:
    """
    Extract a structured FactSheet solely from the user's input fields.
    The WriterAgent uses this as its explicit factual boundary plus verified [n] citations.
    """
    techs = [t.strip() for t in (input_data.technologies or []) if t and t.strip()]
    method_raw = (input_data.methodology or "").strip()
    method_points = [
        p.strip()
        for p in re.split(r"(?<=[.!?])\s+|\n+|;\s+", method_raw)
        if p and p.strip()
    ]
    results_clean = input_data.results.strip() if input_data.results else None
    dataset_clean = input_data.dataset.strip() if input_data.dataset else None

    def _opt(name: str) -> Optional[str]:
        val = getattr(input_data, name, None)
        if val is None:
            return None
        s = str(val).strip()
        return s or None

    hw = _opt("hardware_components")
    params = _opt("key_parameters")
    n_exp = _opt("num_experiments")
    eval_m = _opt("evaluation_metrics")
    t_ver = _opt("tool_versions")
    lims = _opt("limitations")
    fut = _opt("future_work")

    combined_user_text = " . ".join(
        p for p in [
            input_data.title,
            ", ".join(techs),
            dataset_clean or "",
            method_raw,
            results_clean or "",
            input_data.problem_statement,
            input_data.description,
            hw or "",
            params or "",
            n_exp or "",
            eval_m or "",
            t_ver or "",
            lims or "",
            fut or "",
        ]
        if p
    )
    extracted = extract_concrete_specifics(combined_user_text)
    seen: Set[str] = set()
    stated: List[str] = []
    for item in extracted:
        key = norm_for_grounding(item.text)
        if key and key not in seen:
            seen.add(key)
            stated.append(item.text)

    return FactSheet(
        title=input_data.title.strip(),
        problem_summary=(input_data.problem_statement or "").strip()[:450],
        description_summary=(input_data.description or "").strip()[:450],
        technologies=techs,
        dataset=dataset_clean,
        methodology_points=method_points,
        stated_specifics=stated,
        results=results_clean,
        has_results=bool(results_clean),
        target_venue=input_data.target_venue.strip() if input_data.target_venue else None,
        hardware_components=hw,
        key_parameters=params,
        num_experiments=n_exp,
        evaluation_metrics=eval_m,
        tool_versions=t_ver,
        limitations=lims,
        future_work=fut,
    )


def format_fact_sheet_for_prompt(fs: FactSheet) -> str:
    """Format FactSheet cleanly for WriterAgent prompts."""
    tech_line = ", ".join(fs.technologies) if fs.technologies else "None specified"
    method_lines = "\n".join(f"    * {m}" for m in fs.methodology_points) if fs.methodology_points else "    * None specified"
    specifics_line = ", ".join(fs.stated_specifics) if fs.stated_specifics else "None — do NOT invent any numbers, parameters, versions, datasets, tools, or metrics"
    results_line = (
        fs.results
        if fs.has_results and fs.results
        else "NOT PROVIDED (blank) — use [TO BE FILLED: ...] placeholders in Abstract and Results and Discussion; NO outcome or comparative claims"
    )
    extras: List[str] = []
    if fs.hardware_components:
        extras.append(f"Hardware / Components: {fs.hardware_components}")
    if fs.key_parameters:
        extras.append(f"Key Parameters / Settings: {fs.key_parameters}")
    if fs.num_experiments:
        extras.append(f"Experiments / Runs: {fs.num_experiments}")
    if fs.evaluation_metrics:
        extras.append(f"Evaluation Metrics: {fs.evaluation_metrics}")
    if fs.tool_versions:
        extras.append(f"Tools / Software Versions: {fs.tool_versions}")
    if fs.limitations:
        extras.append(f"Limitations: {fs.limitations}")
    if fs.future_work:
        extras.append(f"Future Work: {fs.future_work}")
    extras_block = ("\n" + "\n".join(extras)) if extras else ""

    return (
        "=== APPROVED FACT SHEET (WRITE ONLY FROM THESE FACTS + VERIFIED CITATIONS) ===\n"
        f"Title: {fs.title}\n"
        f"Problem Scope: {fs.problem_summary}\n"
        f"System Description: {fs.description_summary}\n"
        f"Approved Technologies (ONLY use these tools/libraries): {tech_line}\n"
        f"Dataset: {fs.dataset or 'Not provided'}\n"
        f"Methodology Facts:\n{method_lines}\n"
        f"Approved Specific Numbers / Entities: {specifics_line}\n"
        f"Results Status: {results_line}{extras_block}\n"
        f"Target Venue: {fs.target_venue or 'Not specified'}"
    )


# ── Domain-Independent Concrete Specifics Extractor ───────────────────────────

# Ordered high-precision patterns: (regex, flags, category, reason, placeholder)
_UNIT_AND_PARAM_PATTERNS: Tuple[Tuple[str, int, str, str, str], ...] = (
    # Chunk sizes & overlaps
    (
        r"\b\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\s+(?:chunks?|segments?|windows?)\b",
        re.IGNORECASE,
        "chunk_param",
        "Ungrounded chunk size/overlap parameter not in user input",
        "[TO BE FILLED: chunk size]",
    ),
    (
        r"\b(?:with\s+)?(?:a\s+)?\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\s+overlap\b",
        re.IGNORECASE,
        "chunk_param",
        "Ungrounded chunk size/overlap parameter not in user input",
        "[TO BE FILLED: chunk overlap] overlap",
    ),
    (
        r"\b\d+[-\u2010-\u2012\u2212\s]+(?:character|char|token|word|byte)s?\b",
        re.IGNORECASE,
        "chunk_param",
        "Ungrounded chunk size/overlap parameter not in user input",
        "[TO BE FILLED: chunk size]",
    ),
    # Top-k with value
    (
        r"\btop[-\u2010-\u2012\u2212\s]*k\s*\(\s*k\s*=\s*\d+\s*\)",
        re.IGNORECASE,
        "topk_param",
        "Ungrounded top-k value not in user input",
        "top-k ([TO BE FILLED: top-k value])",
    ),
    (
        r"\bk\s*=\s*\d+\b",
        re.IGNORECASE,
        "topk_param",
        "Ungrounded top-k value not in user input",
        "[TO BE FILLED: top-k value]",
    ),
    (
        r"\btop[-\u2010-\u2012\u2212]\d+\b",
        re.IGNORECASE,
        "topk_param",
        "Ungrounded top-k value not in user input",
        "top-[TO BE FILLED: top-k value]",
    ),
    # Embedding / vector dimensions
    (
        r"\b\d+[-\u2010-\u2012\u2212\s]*(?:dimensional|dim)\b",
        re.IGNORECASE,
        "dimension_param",
        "Ungrounded embedding dimension not in user input",
        "[TO BE FILLED: embedding dimension]",
    ),
    (
        r"\bdimensions?\s*(?:of|=|:)?\s*\d+\b",
        re.IGNORECASE,
        "dimension_param",
        "Ungrounded embedding dimension not in user input",
        "dimension [TO BE FILLED: embedding dimension]",
    ),
    # Index types
    (
        r"\b(?:IndexFlatL2|IndexFlatIP|IndexIVFFlat|flat\s+index|IVF(?:PQ|Flat)?\s+index|HNSW\s+index|Annoy\s+index)\b",
        re.IGNORECASE,
        "index_type",
        "Ungrounded vector index type not in user input",
        "vector index",
    ),
    # Study / dataset / domain entity counts
    (
        r"\b(?:a\s+sample\s+of\s+)?\d[\d,]*\s+(?:students?|users?|participants?|subjects?|respondents?|volunteers?|patients?|images|samples|classes|instances|documents|records|transactions|packets|sensors|devices|nodes|buses|episodes|trials|features)\b",
        re.IGNORECASE,
        "sample_count",
        "Ungrounded study or dataset count not in user input",
        "[TO BE FILLED: dataset size]",
    ),
    (
        r"\b\d+[-\u2010-\u2012\s]*(?:class(?:es)?|bus(?:es)?|lead|channel|phase|wire|port|pin|fold|layer|head|axis|DoF)\b",
        re.IGNORECASE,
        "domain_count",
        "Ungrounded configuration count not in user input",
        "[TO BE FILLED: parameter value]",
    ),
    # Train/val/test split ratios
    (
        r"\b\d{1,2}/\d{1,2}(?:/\d{1,2})?\s+(?:train/validation/test|train/val/test|train/test|split)\b",
        re.IGNORECASE,
        "split_ratio",
        "Ungrounded dataset split ratio not in user input",
        "[TO BE FILLED: dataset split]",
    ),
    # Learning rates & scientific notation
    (
        r"(?:learning\s+rate(?:\s+of)?|lr)\s*(?:is|=|:)?\s*(?:\d+(?:\.\d+)?\s*[eE][\-–\u2010-\u2012\u2212+]?\d+|0\.\d+)",
        re.IGNORECASE,
        "learning_rate",
        "Ungrounded learning rate not in user input",
        "learning rate [TO BE FILLED: learning rate]",
    ),
    (
        r"(?<![A-Za-z0-9])\d+(?:\.\d+)?[eE][\-–\u2010-\u2012\u2212]\d+\b",
        0,
        "scientific_number",
        "Ungrounded scientific notation value not in user input",
        "[TO BE FILLED: parameter value]",
    ),
    # Epochs & batch size
    (
        r"\b\d+\s+epochs?\b",
        re.IGNORECASE,
        "epochs",
        "Ungrounded epoch count not in user input",
        "[TO BE FILLED: epochs]",
    ),
    (
        r"\bbatch\s+size(?:\s+of)?\s*(?:is|=|:)?\s*\d+\b",
        re.IGNORECASE,
        "batch_size",
        "Ungrounded batch size not in user input",
        "batch size [TO BE FILLED: batch size]",
    ),
    # Named quantitative metrics with numbers (domain-agnostic)
    (
        r"\b(?:accuracy|precision|recall|F1(?:[-\s]*score)?|mAP|AUC|ROC[-\s]?AUC|IoU|BLEU|ROUGE(?:-[L12])?|RMSE|MAE|MSE|MAPE|PUE|SNR|PSNR|SSIM|BER|PDR|Sharpe(?:\s+ratio)?|throughput)\s*(?:of|is|=|:)?\s*\d+(?:\.\d+)?%?",
        re.IGNORECASE,
        "metric_value",
        "Ungrounded evaluation metric value not in user input",
        "[TO BE FILLED: metric value]",
    ),
    # Percentages (with optional qualifiers)
    (
        r"(?:(?:sub[-\u2010-\u2012\u2212\s]*|~|±|around|approximately|up\s+to)\s*)?\d+(?:\.\d+)?\s*%",
        re.IGNORECASE,
        "percentage",
        "Ungrounded percentage not in user input",
        "[TO BE FILLED: metric value]",
    ),
    # Storage & data sizes / bitrates
    (
        r"\b\d+(?:\.\d+)?\s*(?:MB|GB|KB|MiB|GiB|TB|kB|Mbps|Gbps|kbps|B/s|MB/s)\b",
        0,
        "size_metric",
        "Ungrounded size or bitrate metric not in user input",
        "[TO BE FILLED: size value]",
    ),
    # Sub-ms / ms latency
    (
        r"(?:(?:\b(?:sub|under|below)[-\u2010-\u2012\u2212\s]*)|~)?\b\d+(?:\.\d+)?\s*(?:ms|msec|milliseconds?|μs|us|ns)\b",
        re.IGNORECASE,
        "latency_metric",
        "Ungrounded latency metric not in user input",
        "[TO BE FILLED: latency value]",
    ),
    # Engineering, power, frequency, telemetry, biomedical, robotics units (domain-independent)
    (
        r"\b\d+(?:\.\d+)?\s*(?:Hz|kHz|MHz|GHz|FPS|fps|kV|mV|V|kA|mA|A|GW|MW|kW|mW|W|kVA|MVA|VA|kWh|MWh|Wh|mAh|Ah|dBm|dB|mmHg|bpm|DoF|DOF|RPM|rpm|mm|cm|km|kg|mg|sec|seconds?|minutes?|mins?|hours?|hrs?)\b",
        0,
        "domain_unit",
        "Ungrounded engineering or physical quantity not in user input",
        "[TO BE FILLED: parameter value]",
    ),
    (
        r"\b\d+(?:\.\d+)?\s*°[CF]?",
        0,
        "domain_unit",
        "Ungrounded angle or temperature measurement not in user input",
        "[TO BE FILLED: parameter value]",
    ),
    # Hardware version/series with digits
    (
        r"\bRaspberry\s+Pi\s+\d+(?:\s*B\+?)?\b",
        re.IGNORECASE,
        "hardware",
        "Ungrounded hardware specification not in user input",
        "[TO BE FILLED: hardware specification]",
    ),
    (
        r"\bNVIDIA\s+(?:Jetson\s+[A-Za-z0-9]+|(?:RTX|GTX|Tesla)\s+\d+[A-Za-z]*)\b|\b(?:Jetson\s+(?:Nano|Xavier|Orin|TX\d)|(?:RTX|GTX)\s+\d{3,4}(?:\s*Ti)?|Tesla\s+[VTPA]\d+|A100|H100)\b",
        re.IGNORECASE,
        "hardware",
        "Ungrounded hardware specification not in user input",
        "[TO BE FILLED: hardware specification]",
    ),
)

_CONTEXT_ENTITY_CUES = (
    r"(?i:\b(?:using|via|with|on|in|through|under|inside|deployed\s+on|built\s+with|built\s+on|"
    r"powered\s+by|trained\s+on|evaluated\s+on|benchmarked\s+on|simulated\s+in|"
    r"simulated\s+with|simulated\s+on|collected\s+from|stored\s+in|parsed\s+with|"
    r"parsed\s+using|implemented\s+in|implemented\s+with|implemented\s+using)\s+"
    r"(?:the\s+|an?\s+)?)"
    r"([A-Z][A-Za-z0-9_+#.-]{2,}(?:\s+[A-Z0-9][A-Za-z0-9_+#.-]{1,}){0,2})"
)


def _overlaps(s: int, e: int, occupied: List[Tuple[int, int]]) -> bool:
    return any(not (e <= os or s >= oe) for os, oe in occupied)


# Person-name contexts: "Dorale et al.", "proposed by Lakshay [3]", "Sittalwar [4] proposed"
_PERSON_NAME_PATTERNS: Tuple[str, ...] = (
    r"\b([A-Z][a-zA-Z'\-]{1,30})(?=\s+et\s+al\b)",
    r"\bby\s+([A-Z][a-z][a-zA-Z'\-]{1,30})(?=\s*\[\d)",
    r"(?:^|[.;]\s+)([A-Z][a-z][a-zA-Z'\-]{1,30})(?=\s*\[\d+\]\s+(?:proposed|presented|introduced|developed|showed|demonstrated|reported|studied|investigated|used|employed|applied|designed|evaluated)\b)",
)

_UNIT_LABELS: Tuple[Tuple[str, str], ...] = (
    (r"(?:k|M|G)?Hz\b", "frequency value"),
    (r"(?:fps|FPS)\b", "frame rate value"),
    (r"(?:kWh|MWh|Wh|mAh|Ah)\b", "energy capacity value"),
    (r"(?:kVA|MVA|VA)\b", "apparent power value"),
    (r"(?:GW|MW|kW|mW|W)\b", "power value"),
    (r"(?:kV|mV|V)\b", "voltage value"),
    (r"(?:kA|mA|A)\b", "current value"),
    (r"dBm?\b", "signal level value"),
    (r"mmHg\b", "pressure value"),
    (r"bpm\b", "heart rate value"),
    (r"(?:RPM|rpm)\b", "rotational speed value"),
    (r"(?:DoF|DOF)\b", "degrees of freedom"),
    (r"(?:mm|cm|km)\b", "length value"),
    (r"(?:kg|mg)\b", "mass value"),
    (r"(?:sec|seconds?|minutes?|mins?|hours?|hrs?)\b", "duration value"),
    (r"°", "temperature or angle value"),
)


def _unit_quantity_label(token: str) -> str:
    unit_part = re.sub(r"^[\d.,\s]+", "", token)
    for pat, label in _UNIT_LABELS:
        if re.match(pat, unit_part):
            return label
    return "parameter value"


_HARDWARE_NOUNS = (
    "board", "boards", "module", "modules", "microcontroller", "microcontrollers", "mcu",
    "chip", "chips", "sensor", "sensors", "processor", "processors", "gpu", "gpus", "cpu",
    "device", "devices", "kit", "camera", "cameras", "radio", "transceiver", "soc",
    "fpga", "hardware", "accelerometer", "lidar", "scanner", "scanners", "robot", "relay",
    "inverter", "router", "switch", "switches", "gateway",
)
_DATASET_NOUNS = ("dataset", "datasets", "database", "corpus", "benchmark", "benchmarks", "traces", "records")
_MODEL_NOUNS = ("model", "models", "network", "networks", "architecture", "backbone", "classifier", "encoder", "detector")
_TOOL_NOUNS = ("library", "libraries", "framework", "package", "toolkit", "tool", "software", "platform", "api", "simulator", "engine")


def _contextual_entity_label(text: str, start: int, end: int, default: str) -> str:
    """Pick a fitting placeholder label from the two words following (or preceding) an entity."""
    after_words = re.findall(r"[A-Za-z]+", text[end:end + 40].lower())[:2]
    before = text[max(0, start - 30):start].lower()
    for w in after_words:
        if w in _HARDWARE_NOUNS:
            return "hardware specification"
        if w in _DATASET_NOUNS:
            return "dataset name"
        if w in _MODEL_NOUNS:
            return "model name"
        if w in _TOOL_NOUNS:
            return "tool name"
    if re.search(r"\b(?:trained|evaluated|tested|benchmarked)\s+on\s+(?:the\s+)?$", before):
        return "dataset name"
    if re.search(r"\b(?:deployed|running|runs|executed)\s+on\s+(?:an?\s+|the\s+)?$", before):
        return "hardware specification"
    return default


_DISPLAY_MATH_RE = re.compile(
    r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\begin\{equation\*?\}[\s\S]*?\\end\{equation\*?\}"
)
_INLINE_MATH_RE = re.compile(
    r"(?<!\$)\$(?!\$)([^$\n]{1,80}?)(?<!\$)\$(?!\$)|\\\(([^)\n]{1,80}?)\\\)"
)


def mask_math_spans(text: str, *, include_numeric_inline: bool = False) -> str:
    """
    Replace display equations ($$...$$, \\[...\\], \\begin{equation}...\\end{equation})
    and symbolic inline math ($...$, \\(...\\)) with equal-length spaces so LaTeX math tokens
    and algebraic variables are not misread as invented prose tools or values.
    Fabricated inline numeric/percentage metrics (e.g. $98.7%$) remain unmasked
    unless include_numeric_inline=True.
    """
    if not text:
        return text
    chars = list(text)
    for m in _DISPLAY_MATH_RE.finditer(text):
        for idx in range(m.start(), m.end()):
            chars[idx] = " "
    for m in _INLINE_MATH_RE.finditer(text):
        inner = (m.group(1) if m.group(1) is not None else m.group(2) or "").strip()
        if not inner:
            continue
        if not include_numeric_inline:
            if (
                not inner
                or inner[0].isdigit()
                or "%" in inner
                or re.search(r"\d+\.\d+|\d{2,}", inner)
            ):
                continue
        for idx in range(m.start(), m.end()):
            chars[idx] = " "
    return "".join(chars)


def _mask_non_specific_spans(text: str) -> str:
    """Replace placeholders, citations, Fig/Table/Section/Eq refs, math, and markdown structure with equal-length spaces."""
    masked_math = mask_math_spans(text, include_numeric_inline=False)
    chars = list(masked_math)
    mask_patterns = (
        r"\[TO BE FILLED:[^\]]*\]",
        CITATION_EXPR_RE.pattern,
        r"(?:Fig\.|Figure|Figures|Table|Tables|Section|Sections|Eq\.|Equation|Equations|Algorithm|Alg\.|Theorem|Appendix)\s*(?:[IVXLCDM]+|\d+(?:\.\d+)?)\b",
        r"(?<![A-Za-z0-9.])\(\d{1,3}\)(?!\s*(?:%|MB|GB|KB|ms|Hz|V|A|W|kW|MW))",
        r"\b\d+\s*[x×]\s*\d+(?:\s*[x×]\s*\d+)?\b",
        r"(?m)^[ \t]*#{2,4}[ \t]+",
        r"(?m)^[ \t]*\|[\s:\-|]+\|[ \t]*$",
        r"\|",
    )
    for pat in mask_patterns:
        for m in re.finditer(pat, masked_math, re.IGNORECASE):
            for idx in range(m.start(), m.end()):
                chars[idx] = " "
    return "".join(chars)


def _is_generic_proper_phrase(phrase: str) -> bool:
    words = [w.strip(".,;:()") for w in phrase.split() if w.strip(".,;:()")]
    if not words:
        return True
    return all(
        w.lower() in _GENERIC_PROPER_WORDS or w.upper() in _UNIVERSAL_ACRONYMS
        for w in words
    )


def extract_concrete_specifics(
    text: str,
    *,
    allow_title_case: bool = False,
) -> List[SpecificItem]:
    """
    Domain-independently extract concrete specifics from `text`:
      - Numbers with or without units (percentages, latencies, sizes, hyperparameters, physical/domain units)
      - Version strings (e.g., Python 3.10, PyTorch 2.1, ROS 2)
      - Hyphenated model/protocol/dataset identifiers (e.g., all-MiniLM-L6-v2, NSL-KDD, MIT-BIH, NS-3)
      - CamelCase & alphanumeric tools/models/chips (e.g., FastAPI, PyTorch, Simulink, ESP32, STM32F4)
      - Unlisted domain acronyms (e.g., MQTT, PSCAD, ARIMA, DICOM, SDN)
      - Context-anchored or mid-sentence unlisted proper nouns (libraries, frameworks, datasets, tools)
      - Remaining standalone numeric literals
    """
    if not text or not text.strip():
        return []

    # Unicode hyphen/space variants -> ASCII (1:1, offsets preserved)
    text = normalize_unicode_text(text)
    masked = _mask_non_specific_spans(text)
    items: List[SpecificItem] = []
    occupied: List[Tuple[int, int]] = []

    def _add(item: SpecificItem) -> None:
        if not _overlaps(item.start, item.end, occupied):
            occupied.append((item.start, item.end))
            items.append(item)

    # 0. Person names in citation contexts ("Dorale et al.", "proposed by Lakshay [3]")
    for pat in _PERSON_NAME_PATTERNS:
        for m in re.finditer(pat, text):
            tok = m.group(1)
            if tok.lower() in _GENERIC_PROPER_WORDS or tok.upper() in _UNIVERSAL_ACRONYMS:
                continue
            _add(SpecificItem(
                tok,
                "person_name",
                "Author name not matching any user input or listed reference",
                "[TO BE FILLED: author name]",
                m.start(1),
                m.end(1),
            ))

    # 1. Domain units, metrics, parameters, counts, hardware
    for pat, flags, cat, reason, ph in _UNIT_AND_PARAM_PATTERNS:
        for m in re.finditer(pat, masked, flags):
            tok = m.group(0).strip()
            if cat == "topk_param" and "top-1" in tok.lower():
                continue
            actual_ph = ph
            if cat == "percentage":
                win = text[max(0, m.start() - 35):min(len(text), m.end() + 35)].lower()
                if any(k in win for k in ("accuracy", "top-1", "precision", "recall")):
                    actual_ph = "[TO BE FILLED: accuracy value]"
            elif cat == "metric_value":
                name_m = re.match(r"\s*(.*?)(?:\s*(?:of|is|=|:)\s*|\s+)\d", tok, re.IGNORECASE)
                metric_name = name_m.group(1).strip() if name_m else ""
                actual_ph = f"{metric_name} of [TO BE FILLED: metric value]" if metric_name else ph
            elif cat == "domain_unit":
                actual_ph = f"[TO BE FILLED: {_unit_quantity_label(tok)}]"
            _add(SpecificItem(tok, cat, reason, actual_ph, m.start(), m.end()))

    # 2. Version strings (e.g. "Python 3.10", "TensorFlow 2.x", "ROS 2.0")
    for m in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9+#._-]{1,24})\s+(v?\d+\.\d+(?:\.\d+)?|v?\d+\.x)\b",
        masked,
        re.IGNORECASE,
    ):
        tool = m.group(1)
        if tool.lower() in VERSION_STOPWORDS:
            continue
        _add(SpecificItem(
            m.group(0).strip(),
            "version",
            "Ungrounded software or framework version not in user input",
            "[TO BE FILLED: tool name and version]",
            m.start(),
            m.end(),
        ))

    # 3. Hyphenated model/dataset/protocol identifiers
    for m in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9]*(?:[-\u2010-\u2012][A-Za-z0-9]+){1,4})\b",
        masked,
    ):
        tok = m.group(1)
        if is_hyphenated_model_id(tok):
            _add(SpecificItem(
                tok,
                "hyphen_id",
                "Ungrounded model, protocol, or dataset identifier not in user input",
                f"[TO BE FILLED: {_contextual_entity_label(text, m.start(1), m.end(1), 'model or dataset name')}]",
                m.start(1),
                m.end(1),
            ))

    # 4. CamelCase & mixed-case identifiers (e.g. PyMuPDF, FastAPI, MobileNetV3, Simulink, FreeRTOS, XGBoost, MLflow)
    for m in re.finditer(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z]{3,}[A-Za-z0-9]*)\b", masked):
        tok = m.group(1)
        if (
            tok.lower() in NON_TOOL_CAMELCASE
            or tok.upper() in _UNIVERSAL_ACRONYMS
            or (tok.endswith("s") and tok[:-1].isupper())
            or is_metric_term(tok)
        ):
            continue
        ph = (
            "a PDF parser" if "pdf" in tok.lower()
            else f"[TO BE FILLED: {_contextual_entity_label(text, m.start(1), m.end(1), 'tool name')}]"
        )
        _add(SpecificItem(
            tok,
            "camelcase_tool",
            "Unlisted tool, library, or model name not in user input",
            ph,
            m.start(1),
            m.end(1),
        ))

    # Lowercase-leading camelCase packages (e.g. pahoMQTT, scapyHTTP, scikitLearn)
    for m in re.finditer(r"\b([a-z]{2,}[A-Z][A-Za-z0-9]+)\b", masked):
        tok = m.group(1)
        if is_metric_term(tok):
            continue
        _add(SpecificItem(
            tok,
            "camelcase_tool",
            "Unlisted tool or identifier not in user input",
            "[TO BE FILLED: tool name]",
            m.start(1),
            m.end(1),
        ))

    # 5. Alphanumeric chip/model/protocol identifiers (e.g. ESP32, STM32F4, VGG16, DNP3, A100, H100)
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*\d+[A-Za-z0-9]*)\b", masked):
        tok = m.group(1)
        low = tok.lower()
        if low in {"2d", "3d", "co2", "h2o", "n2o", "v1", "v2", "v3", "f1", "l1", "l2"} or is_metric_term(tok):
            continue
        letters = re.findall(r"[A-Za-z]", tok)
        has_upper = any(c.isupper() for c in tok)
        is_chip_code = bool(re.match(r"^[A-Z]\d{3,}$", tok))
        if (has_upper and len(letters) >= 2) or len(letters) >= 3 or is_chip_code:
            _add(SpecificItem(
                tok,
                "alnum_id",
                "Unlisted model, hardware, or protocol identifier not in user input",
                f"[TO BE FILLED: {_contextual_entity_label(text, m.start(1), m.end(1), 'component or model name')}]",
                m.start(1),
                m.end(1),
            ))

    # 6. Domain-specific ALL-CAPS acronyms (e.g. MQTT, PSCAD, ARIMA, DICOM, SDN, SNORT, HDFS)
    for m in re.finditer(r"\b([A-Z]{2,}(?:[0-9]+[A-Z]*)?)\b", masked):
        tok = m.group(1)
        if tok in _UNIVERSAL_ACRONYMS or is_metric_term(tok):
            continue
        _add(SpecificItem(
            tok,
            "acronym",
            "Unlisted protocol, dataset, or tool acronym not in user input",
            f"[TO BE FILLED: {_contextual_entity_label(text, m.start(1), m.end(1), 'tool name')}]",
            m.start(1),
            m.end(1),
        ))

    # 7. Lowercase dot/known unlisted library tokens like scikit-learn handled above;
    #    context-cue proper nouns (e.g., "simulated in Simulink", "trained on ImageNet")
    for m in re.finditer(_CONTEXT_ENTITY_CUES, masked):
        # Extract from exact slice to preserve original casing for phrase check
        raw_grp = masked[m.start(1):m.end(1)].strip(".,;:() ")
        if not raw_grp or not raw_grp[0].isupper():
            continue
        if _is_generic_proper_phrase(raw_grp):
            continue
        # Trim trailing generic English words if the first word(s) are the actual proper noun
        words = raw_grp.split()
        while len(words) > 1 and words[-1].lower() in _GENERIC_PROPER_WORDS:
            words.pop()
        cleaned_tok = " ".join(words)
        if not cleaned_tok or _is_generic_proper_phrase(cleaned_tok) or is_metric_term(cleaned_tok):
            continue
        s_idx = m.start(1)
        e_idx = s_idx + len(cleaned_tok)
        _add(SpecificItem(
            cleaned_tok,
            "named_entity",
            "Unlisted named tool, framework, or dataset not in user input",
            f"[TO BE FILLED: {_contextual_entity_label(text, s_idx, e_idx, 'tool name')}]",
            s_idx,
            e_idx,
        ))

    # 8. Mid-sentence capitalized proper nouns outside generic academic/math vocabulary
    if not allow_title_case:
        sentence_starts: Set[int] = {0}
        for sm in SENTENCE_SPLIT_RE.finditer(masked):
            sentence_starts.add(sm.end())

        for m in re.finditer(r"\b([A-Z][a-zA-Z0-9+#._-]{2,})\b", masked):
            if m.start(1) in sentence_starts:
                continue
            tok = m.group(1).strip(".,;:()")
            if len(tok) < 3:
                continue
            if tok.lower() in _GENERIC_PROPER_WORDS or tok.upper() in _UNIVERSAL_ACRONYMS or is_metric_term(tok):
                continue
            # Skip single-word all-caps (already scanned in step 6)
            if tok.isupper():
                continue
            # Skip single-letter subscripted math variables (e.g. I_t, T_t, H_t, x_i)
            if re.fullmatch(r"[A-Za-z]_(?:\{?[A-Za-z0-9]+\}?)", tok):
                continue
            # Skip ordinary capitalized words immediately after sentence punctuation fallback
            prefix = text[:m.start(1)].rstrip()
            if prefix.endswith((":", ".", "!", "?")):
                continue
            _add(SpecificItem(
                tok,
                "named_entity",
                "Unlisted named tool, library, framework, or dataset not in user input",
                f"[TO BE FILLED: {_contextual_entity_label(text, m.start(1), m.end(1), 'tool name')}]",
                m.start(1),
                m.end(1),
            ))

    # 9. Standalone ungrounded numbers (mask publication years 1950-2029 only here so
    #    2048-dim / 2000 samples were already captured in step 1!)
    masked_with_years = re.sub(
        r"\b(?:19[5-9]\d|20[0-2]\d)\b",
        lambda ym: " " * (ym.end() - ym.start()),
        masked,
    )
    for m in re.finditer(
        r"(?<![A-Za-z0-9_.\-])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_.\-])",
        masked_with_years,
    ):
        tok = m.group(0)
        _add(SpecificItem(
            tok,
            "number",
            "Ungrounded standalone numeric value not in user input",
            "[TO BE FILLED: numeric value]",
            m.start(),
            m.end(),
        ))

    items.sort(key=lambda x: x.start)
    return items


def is_specific_allowed(
    item: SpecificItem,
    allowed_norm: str,
    allowed_compact: str,
    cited_norm: str = "",
    cited_compact: str = "",
    reference_surnames: Optional[Set[str]] = None,
) -> bool:
    """
    True if a SpecificItem is backed by the user's allow-list, OR (when in a sentence
    carrying [n] citations) by any cited reference's title/abstract/venue/authors, OR
    (for person/proper names) it matches an author surname of any listed reference.
    """
    if is_token_grounded(item.text, allowed_norm, allowed_compact):
        return True
    if cited_norm and is_token_grounded(item.text, cited_norm, cited_compact):
        return True
    if (
        reference_surnames
        and item.category in ("person_name", "named_entity")
        and norm_for_grounding(item.text) in reference_surnames
    ):
        return True
    return False


def reference_author_surnames(literature: Optional[LiteratureOutput]) -> Set[str]:
    """Normalized author surnames (and full names) of every listed reference."""
    names: Set[str] = set()
    if literature is None:
        return names
    for ref in literature.papers:
        for author in ref.authors or []:
            a = norm_for_grounding(author).strip(" .,")
            if not a:
                continue
            names.add(a)
            if "," in a:  # "Surname, Given"
                surname = a.split(",", 1)[0].strip()
            else:
                surname = a.split()[-1].strip(".") if a.split() else ""
            if surname and len(surname) > 1:
                names.add(surname)
    return names


# ── Placeholder readability ───────────────────────────────────────────────────

_PLACEHOLDER_RUN_RE = re.compile(
    r"\[TO BE FILLED: [^\]]+\]"
    r"(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+|\s*/\s*|\s+)\[TO BE FILLED: [^\]]+\])+"
)


_REDUNDANT_FOLLOWING_NOUNS: Set[str] = {
    "accuracy", "latency", "frequency", "power", "voltage", "current", "pressure",
    "speed", "duration", "precision", "recall", "throughput", "bandwidth",
    "bitrate", "size", "epochs", "ratio", "delay", "rate", "score", "scores",
    "metric", "metrics",
}


def _ph_mask_token(index: int) -> str:
    """Return a pure-lowercase alphabetical sentinel token invisible to regex/casing/numeric grounding rules."""
    hi = chr(ord("a") + (index // 26) % 26)
    lo = chr(ord("a") + (index % 26))
    return f"qzphmask{hi}{lo}"


_NESTED_PH_RE = re.compile(
    r"\[TO BE FILLED:[^\]]*\[TO BE FILLED:[^\]]*\](?:\s*[^\]]*\])?",
    re.IGNORECASE,
)


def sanitize_malformed_placeholders(text: str) -> str:
    """Collapse nested '[TO BE FILLED: ... TO BE FILLED: ...]' and repair empty '[TO BE FILLED:.]'."""
    if not text:
        return text

    out = text
    # First collapse explicit double-bracketed nested placeholders
    for _ in range(3):
        prev = out
        def _collapse_double(m: re.Match) -> str:
            inner = re.sub(r"\[?TO BE FILLED:\s*", "", m.group(0), flags=re.IGNORECASE)
            inner = inner.replace("[", "").replace("]", "").strip(" .,:;")
            return f"[TO BE FILLED: {inner or 'evaluation value'}]"
        out = _NESTED_PH_RE.sub(_collapse_double, out)
        if out == prev:
            break

    # Clean nested 'TO BE FILLED:' markers appearing inside a single '[TO BE FILLED: ...]' span
    def _clean_span(m: re.Match) -> str:
        body = m.group(1)
        body = re.sub(r"\[?\bTO BE FILLED:\s*", "", body, flags=re.IGNORECASE)
        body = body.replace("[", "").strip(" \t\r\n.,;:")
        if not body or re.fullmatch(r"[\.\,\;\:\!\?\-\s]+", body):
            return "[TO BE FILLED: evaluation value]"
        return f"[TO BE FILLED: {body}]"

    out = re.sub(r"\[TO BE FILLED\s*:\s*([^\]]*)\]", _clean_span, out, flags=re.IGNORECASE)
    return out


def mask_placeholders(text: str) -> Tuple[str, Dict[str, str]]:
    """Replace well-formed '[TO BE FILLED: ...]' spans with neutral alphabetical tokens."""
    mapping: Dict[str, str] = {}
    if not text or "[TO BE FILLED:" not in text.upper():
        return text, mapping

    def _repl(m: re.Match) -> str:
        tok = _ph_mask_token(len(mapping))
        mapping[tok] = m.group(0)
        return tok

    masked = re.sub(r"\[TO BE FILLED:[^\]]+\]", _repl, text, flags=re.IGNORECASE)
    return masked, mapping


def restore_placeholders(text: str, mapping: Dict[str, str]) -> str:
    if not text or not mapping:
        return text
    out = text
    for tok, orig in mapping.items():
        if tok in out:
            out = out.replace(tok, orig)
    return out


def merge_adjacent_placeholders(text: str) -> str:
    """
    Merge runs of adjacent placeholders into one readable placeholder:
      - Keep singular labels when preceded by a singular article ('a', 'an', 'one', 'each').
      - Deduplicate trailing metric nouns already named inside the placeholder label
        (e.g., '[TO BE FILLED: accuracy value] accuracy' -> '[TO BE FILLED: accuracy value]').
      - Fix 'an [TO BE FILLED ...' -> 'a [TO BE FILLED ...'.
    """
    cleaned_in = sanitize_malformed_placeholders(text)

    def _merge(m: re.Match) -> str:
        prefix = cleaned_in[max(0, m.start() - 12):m.start()]
        singular_ctx = bool(re.search(r"\b(?:a|an|this|one|each|every)\s+$", prefix, re.IGNORECASE))
        labels = [lab.strip() for lab in re.findall(r"\[TO BE FILLED: ([^\]]+)\]", m.group(0))]
        uniq: List[str] = []
        for lab in labels:
            if lab.lower() not in (u.lower() for u in uniq):
                uniq.append(lab)
        if len(uniq) == 1:
            lab = uniq[0]
            if len(labels) > 1 and not singular_ctx and not lab.endswith("s"):
                lab += "s"
            return f"[TO BE FILLED: {lab}]"
        if len(uniq) == 2:
            return f"[TO BE FILLED: {uniq[0]} and {uniq[1]}]"
        return "[TO BE FILLED: " + ", ".join(uniq[:-1]) + ", and " + uniq[-1] + "]"

    out = _PLACEHOLDER_RUN_RE.sub(_merge, cleaned_in)

    def _dedup_noun(m: re.Match) -> str:
        ph, label, next_word = m.group(1), m.group(2).lower(), m.group(3)
        nw = next_word.lower()
        if nw in _REDUNDANT_FOLLOWING_NOUNS and re.search(rf"\b{re.escape(nw)}\b", label):
            return ph
        return m.group(0)

    out = re.sub(r"(\[TO BE FILLED: ([^\]]+)\])\s+([A-Za-z][A-Za-z-]*)", _dedup_noun, out)
    out = re.sub(r"\b([Aa])n(\s+\[TO BE FILLED)", r"\1\2", out)
    return sanitize_malformed_placeholders(out)


# ── Fact-sheet coverage ───────────────────────────────────────────────────────

_COVERAGE_NUMERIC_CATEGORIES = {
    "chunk_param", "topk_param", "dimension_param", "sample_count", "domain_count",
    "split_ratio", "learning_rate", "scientific_number", "epochs", "batch_size",
    "metric_value", "percentage", "size_metric", "latency_metric", "domain_unit",
}


def fact_sheet_coverage_items(input_data: ResearchPaperInput) -> List[str]:
    """
    Facts the paper must mention at least once: every technology, the dataset name,
    and every stated metric/parameter value with a unit found in the user's input.
    """
    facts: List[str] = []
    seen: Set[str] = set()

    def _push(val: str) -> None:
        v = normalize_unicode_text(val).strip(" .,;:")
        key = norm_for_grounding(v)
        if v and key not in seen:
            seen.add(key)
            facts.append(v)

    for tech in input_data.technologies or []:
        if tech and tech.strip():
            _push(tech)

    if input_data.dataset and input_data.dataset.strip():
        ds = re.sub(r"\([^)]*\)", " ", input_data.dataset)
        ds = re.split(r"[,;]", ds)[0]
        ds = re.sub(r"\s+", " ", ds).strip()
        if ds:
            _push(ds)

    user_text = " . ".join(
        p for p in [
            input_data.methodology,
            input_data.results or "",
            input_data.description,
            input_data.problem_statement,
            input_data.dataset or "",
        ] + _extra_fact_fields(input_data)
        if p
    )
    for item in extract_concrete_specifics(user_text):
        if item.category in _COVERAGE_NUMERIC_CATEGORIES:
            _push(item.text)
    return facts


def _extra_fact_fields(input_data: ResearchPaperInput) -> List[str]:
    """Optional extended input fields (present when the schema defines them)."""
    out: List[str] = []
    for name in (
        "hardware_components", "key_parameters", "num_experiments",
        "evaluation_metrics", "tool_versions", "limitations", "future_work",
    ):
        val = getattr(input_data, name, None)
        if isinstance(val, str) and val.strip():
            out.append(val)
        elif isinstance(val, (int, float)):
            out.append(str(val))
    return out


def find_missing_facts(paper_text: str, input_data: ResearchPaperInput) -> List[str]:
    """Return coverage facts (case-insensitive, Unicode-normalized) absent from paper_text."""
    paper_norm = norm_for_grounding(paper_text)
    paper_compact = paper_norm.replace(" ", "")
    return [
        fact for fact in fact_sheet_coverage_items(input_data)
        if not is_token_grounded(fact, paper_norm, paper_compact)
    ]
