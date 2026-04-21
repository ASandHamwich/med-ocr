CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    ground_truth_document_type TEXT,
    ground_truth_json TEXT,
    notes TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL,
    pipeline_name TEXT NOT NULL,
    model_name TEXT,
    ocr_engine TEXT,
    predicted_document_type TEXT,
    predicted_json TEXT,
    raw_response TEXT,
    success INTEGER NOT NULL,
    error_message TEXT,
    latency_ms REAL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS ocr_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    page_number INTEGER,
    full_text TEXT,
    lines_json TEXT,
    average_confidence REAL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS field_evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    field_name TEXT NOT NULL,
    expected_value TEXT,
    predicted_value TEXT,
    exact_match INTEGER,
    normalized_match INTEGER,
    is_missing INTEGER,
    is_hallucinated INTEGER,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS run_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    classification_correct INTEGER,
    exact_match_score REAL,
    normalized_match_score REAL,
    missing_rate REAL,
    hallucination_rate REAL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);
