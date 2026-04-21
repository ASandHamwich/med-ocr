#!/usr/bin/env bash
set -u

usage() {
  cat <<'USAGE'
Batch-submit files to the OCR endpoint and write responses to a text file.

Usage:
  scripts/batch_ocr_curl.sh [options] [FILE ...]

Options:
  -l, --list PATH       Path to a text file with one input file path per line.
  -o, --output PATH     Output report path (default: logs/ocr_batch_results.txt).
  -u, --url URL         OCR endpoint URL (default: http://127.0.0.1:8000/ocr).
  -p, --pipeline NAME   Pipeline query arg: ocr or llm.
      --gt-doc-type T   Optional form field: ground_truth_document_type.
      --gt-json JSON    Optional form field: ground_truth_json (JSON object string).
      --gt-json-file P  Read ground_truth_json from file content.
      --eval-notes TXT  Optional form field: evaluation_notes.
  -a, --append          Append to output file instead of overwriting.
  -h, --help            Show this help message.

Notes:
  - Lines starting with # in --list files are ignored.
  - You can combine --list and positional FILE arguments.
  - Ground-truth/evaluation flags apply to all submitted files in this run.
  - --list supports per-line GT overrides in either format:
      /path/to/doc.pdf|{"claimant_name":"JOHN DOE"}
      /path/to/doc.pdf,@/path/to/ground_truth.json
    Delimiters accepted between file and GT spec: "|" or first ",".
  - Ground-truth JSON can be either:
      {"field_a": "...", ...}
    or:
      {"document_type":"receipt","fields":{...}}

Example:
  scripts/batch_ocr_curl.sh \
    --list /absolute/path/to/files.txt \
    --pipeline ocr \
    --output logs/ocr_run_2026-04-21.txt
USAGE
}

detect_content_type() {
  local file_path="$1"

  if command -v file >/dev/null 2>&1; then
    local detected
    detected="$(file --brief --mime-type "$file_path" 2>/dev/null || true)"
    if [[ -n "$detected" ]]; then
      printf '%s\n' "$detected"
      return
    fi
  fi

  case "${file_path,,}" in
    *.pdf) printf 'application/pdf\n' ;;
    *.png) printf 'image/png\n' ;;
    *.jpg|*.jpeg) printf 'image/jpeg\n' ;;
    *.tif|*.tiff) printf 'image/tiff\n' ;;
    *.bmp) printf 'image/bmp\n' ;;
    *.webp) printf 'image/webp\n' ;;
    *) printf 'application/octet-stream\n' ;;
  esac
}

build_request_url() {
  local base_url="$1"
  local pipeline_name="$2"

  if [[ -z "$pipeline_name" ]]; then
    printf '%s\n' "$base_url"
    return
  fi

  if [[ "$base_url" == *\?* ]]; then
    printf '%s&pipeline=%s\n' "$base_url" "$pipeline_name"
  else
    printf '%s?pipeline=%s\n' "$base_url" "$pipeline_name"
  fi
}

trim_whitespace() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

append_input_record() {
  local file_path="$1"
  local gt_spec="${2:-}"
  input_files+=("$file_path")
  input_gt_specs+=("$gt_spec")
}

parse_list_record() {
  local raw_line="$1"
  local file_path="$raw_line"
  local gt_spec=""

  # Prefer "|" as explicit delimiter; fallback to first comma for backwards
  # compatibility with older list-file formats.
  if [[ "$raw_line" == *"|"* ]]; then
    file_path="${raw_line%%|*}"
    gt_spec="${raw_line#*|}"
  elif [[ "$raw_line" == *,* ]]; then
    file_path="${raw_line%%,*}"
    gt_spec="${raw_line#*,}"
  fi

  file_path="$(trim_whitespace "$file_path")"
  gt_spec="$(trim_whitespace "$gt_spec")"

  printf '%s\t%s\n' "$file_path" "$gt_spec"
}

output_file="logs/ocr_batch_results.txt"
endpoint_url="http://127.0.0.1:8000/ocr"
pipeline_name=""
gt_doc_type=""
gt_json=""
gt_json_file=""
evaluation_notes=""
list_file=""
append_mode=0

declare -a input_files=()
declare -a input_gt_specs=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -l|--list)
      list_file="${2:-}"
      if [[ -z "$list_file" ]]; then
        echo "Error: --list requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    -o|--output)
      output_file="${2:-}"
      if [[ -z "$output_file" ]]; then
        echo "Error: --output requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    -u|--url)
      endpoint_url="${2:-}"
      if [[ -z "$endpoint_url" ]]; then
        echo "Error: --url requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    -p|--pipeline)
      pipeline_name="${2:-}"
      if [[ -z "$pipeline_name" ]]; then
        echo "Error: --pipeline requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    --gt-doc-type)
      gt_doc_type="${2:-}"
      if [[ -z "$gt_doc_type" ]]; then
        echo "Error: --gt-doc-type requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    --gt-json)
      gt_json="${2:-}"
      if [[ -z "$gt_json" ]]; then
        echo "Error: --gt-json requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    --gt-json-file)
      gt_json_file="${2:-}"
      if [[ -z "$gt_json_file" ]]; then
        echo "Error: --gt-json-file requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    --eval-notes)
      evaluation_notes="${2:-}"
      if [[ -z "$evaluation_notes" ]]; then
        echo "Error: --eval-notes requires a value." >&2
        exit 1
      fi
      shift 2
      ;;
    -a|--append)
      append_mode=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        append_input_record "$1" ""
        shift
      done
      ;;
    -*)
      echo "Error: Unknown option '$1'." >&2
      usage >&2
      exit 1
      ;;
    *)
      append_input_record "$1" ""
      shift
      ;;
  esac
done

if [[ -n "$pipeline_name" && "$pipeline_name" != "ocr" && "$pipeline_name" != "llm" ]]; then
  echo "Error: --pipeline must be either 'ocr' or 'llm'." >&2
  exit 1
fi

if [[ -n "$gt_json" && -n "$gt_json_file" ]]; then
  echo "Error: use only one of --gt-json or --gt-json-file." >&2
  exit 1
fi

if [[ -n "$gt_json_file" ]]; then
  if [[ ! -f "$gt_json_file" ]]; then
    echo "Error: --gt-json-file not found: $gt_json_file" >&2
    exit 1
  fi
  gt_json="$(cat "$gt_json_file")"
fi

if [[ -n "$list_file" ]]; then
  if [[ ! -f "$list_file" ]]; then
    echo "Error: list file not found: $list_file" >&2
    exit 1
  fi

  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -z "$line" ]] && continue
    [[ "$line" =~ ^[[:space:]]*# ]] && continue

    parsed_record="$(parse_list_record "$line")"
    parsed_file="${parsed_record%%$'\t'*}"
    parsed_gt="${parsed_record#*$'\t'}"

    if [[ -z "$parsed_file" ]]; then
      echo "Error: invalid list entry (empty file path): $line" >&2
      exit 1
    fi

    append_input_record "$parsed_file" "$parsed_gt"
  done < "$list_file"
fi

if [[ ${#input_files[@]} -eq 0 ]]; then
  echo "Error: No input files provided." >&2
  usage >&2
  exit 1
fi

mkdir -p "$(dirname "$output_file")"

if [[ $append_mode -eq 0 ]]; then
  : > "$output_file"
fi

request_url="$(build_request_url "$endpoint_url" "$pipeline_name")"

run_started="$(date '+%Y-%m-%d %H:%M:%S')"
{
  echo "============================================================"
  echo "OCR Batch Run Started: $run_started"
  echo "Endpoint: $request_url"
  echo "Pipeline: ${pipeline_name:-<default>}"
  echo "GT Document Type: ${gt_doc_type:-<none>}"
  if [[ -n "$gt_json" ]]; then
    echo "GT JSON: <provided>"
  else
    echo "GT JSON: <none>"
  fi
  echo "Evaluation Notes: ${evaluation_notes:-<none>}"
  echo "Input count: ${#input_files[@]}"
  echo "============================================================"
} >> "$output_file"

success_count=0
failure_count=0

for index in "${!input_files[@]}"; do
  file_path="${input_files[$index]}"
  line_gt_spec="${input_gt_specs[$index]}"

  timestamp="$(date '+%Y-%m-%d %H:%M:%S')"

  {
    echo
    echo "------------------------------------------------------------"
    echo "Timestamp: $timestamp"
    echo "File: $file_path"
  } >> "$output_file"

  if [[ ! -f "$file_path" ]]; then
    echo "Status: SKIPPED (file not found)" >> "$output_file"
    echo "Skipped (missing): $file_path" >&2
    ((failure_count+=1))
    continue
  fi

  content_type="$(detect_content_type "$file_path")"
  echo "Content-Type: $content_type" >> "$output_file"

  effective_gt_json="$gt_json"
  gt_source="global"
  if [[ -z "$effective_gt_json" ]]; then
    gt_source="none"
  fi

  # Per-line GT spec overrides any global --gt-json/--gt-json-file input.
  if [[ -n "$line_gt_spec" ]]; then
    if [[ "$line_gt_spec" == @* ]]; then
      line_gt_file="${line_gt_spec#@}"
      if [[ ! -f "$line_gt_file" ]]; then
        echo "Status: SKIPPED (ground truth file not found)" >> "$output_file"
        echo "GT File: $line_gt_file" >> "$output_file"
        echo "Skipped (missing GT file): $file_path" >&2
        ((failure_count+=1))
        continue
      fi
      effective_gt_json="$(cat "$line_gt_file")"
      gt_source="list:file:$line_gt_file"
    else
      effective_gt_json="$line_gt_spec"
      gt_source="list:inline"
    fi
  fi

  echo "GT JSON Source: $gt_source" >> "$output_file"

  curl_result=""
  declare -a curl_args
  curl_args=(
    -q
    -sS
    -X
    POST
    "$request_url"
    --connect-timeout
    0
    --max-time
    0
    -H
    "accept: application/json"
    -F
    "file=@${file_path};type=${content_type}"
  )

  if [[ -n "$gt_doc_type" ]]; then
    curl_args+=(-F "ground_truth_document_type=${gt_doc_type}")
  fi

  if [[ -n "$effective_gt_json" ]]; then
    curl_args+=(-F "ground_truth_json=${effective_gt_json}")
  fi

  if [[ -n "$evaluation_notes" ]]; then
    curl_args+=(-F "evaluation_notes=${evaluation_notes}")
  fi

  curl_args+=(-w $'\n__HTTP_STATUS__:%{http_code}')

  if ! curl_result="$(curl "${curl_args[@]}")"; then
    unset curl_args
    echo "Status: CURL_ERROR" >> "$output_file"
    echo "Response: curl request failed" >> "$output_file"
    echo "Failed (curl error): $file_path" >&2
    ((failure_count+=1))
    continue
  fi
  unset curl_args

  http_status="${curl_result##*$'\n'__HTTP_STATUS__:}"
  response_body="${curl_result%$'\n'__HTTP_STATUS__:*}"

  {
    echo "HTTP Status: $http_status"
    echo "Response:"
    echo "$response_body"
  } >> "$output_file"

  if [[ "$http_status" =~ ^2[0-9][0-9]$ ]]; then
    echo "OK: $file_path" >&2
    ((success_count+=1))
  else
    echo "Failed (HTTP $http_status): $file_path" >&2
    ((failure_count+=1))
  fi
done

run_finished="$(date '+%Y-%m-%d %H:%M:%S')"
{
  echo
  echo "============================================================"
  echo "OCR Batch Run Finished: $run_finished"
  echo "Success: $success_count"
  echo "Failure: $failure_count"
  echo "Output file: $output_file"
  echo "============================================================"
} >> "$output_file"

echo "Done. Success=$success_count Failure=$failure_count Output=$output_file"
