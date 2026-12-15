#!/usr/bin/env bash
set -euo pipefail

# Strict public-release sanitization scanner for Caldera.
# Scans all tracked files (or all files in --dir) AND git log --all (when in a git repo)
# for internal hostnames/infra, internal domains, user/local paths, internal wiki/tracker links
# or ticket keys, internal pre-release ROCm versions, and private credentials.
# Exits 0 on clean pass, 1 on any match, 2 on usage error.

TARGET_DIR=""
EXTRA_PATTERNS_FILE="${CALDERA_AUDIT_EXTRA_PATTERNS:-}"
SCAN_GIT_LOG=1

usage() {
  cat <<'EOF'
Usage: ./scripts/audit-public-sanitization.sh [options]

Options:
  --dir <path>             Directory or git repository to scan (default: repo root)
  --extra-patterns <file>  Optional newline-delimited regex file for extra private tokens
  --no-git-log             Skip scanning git log --all (still scans all tracked files)
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)
      [[ $# -ge 2 ]] || { echo "error: --dir requires a value" >&2; exit 2; }
      TARGET_DIR="$2"
      shift 2
      ;;
    --extra-patterns)
      [[ $# -ge 2 ]] || { echo "error: --extra-patterns requires a value" >&2; exit 2; }
      EXTRA_PATTERNS_FILE="$2"
      shift 2
      ;;
    --no-git-log)
      SCAN_GIT_LOG=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${TARGET_DIR}" ]]; then
  TARGET_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
else
  TARGET_DIR="$(cd -- "${TARGET_DIR}" && pwd)"
fi

if [[ -n "${EXTRA_PATTERNS_FILE}" ]] && [[ ! -f "${EXTRA_PATTERNS_FILE}" ]]; then
  echo "error: extra patterns file not found: ${EXTRA_PATTERNS_FILE}" >&2
  exit 2
fi

# Character-class escapes (e.g. [a]) prevent this script from matching its own rules.
RULE_NAMES=(
  "internal-path-scratch-or-vartmp"
  "internal-path-home-or-windows-local"
  "internal-domain-or-url"
  "internal-wiki-or-tracker-reference"
  "jira-ticket-key"
  "prerelease-rocm-version"
  "cluster-or-scheduler-infra"
  "private-key-or-token"
)

RULE_REGEXES=(
  '(/scr[a]tch/users/|/var/t[m]p/[a-zA-Z0-9._-]+_|/opt/int[e]rnal/)'
  '(C:[/\\]t[m]p[/\\]|C:[/\\]Us[e]rs[/\\][a-zA-Z0-9._-]+[/\\]|/ho[m]e/[a-zA-Z0-9._-]+/)'
  '(https?://[^[:space:]"'"'"']*\.(c[o]rp|int[e]rnal|l[o]cal|intr[a]net)\b|@[a-zA-Z0-9.-]+\.(c[o]rp|int[e]rnal|l[o]cal)\b|\b[a-zA-Z0-9.-]+\.(c[o]rp|int[e]rnal|intr[a]net)\b)'
  '(conf[l]uence\.|j[i]ra\.|atlass[i]an\.net|/br[o]wse/[A-Z]{2,10}-[0-9]{2,6})'
  '\b[A-Z]{2,10}-[0-9]{3,6}\b'
  '(\b[Rr][Oo][Cc][Mm][- /_]?1[0]\.[0-9]+(\.[0-9]+)?\b|(^|[^0-9.])1[0]\.[12]\.[0-9]+($|[^0-9.]))'
  '(\bsb[a]tch\b|\bsr[u]n\b|\bsal[l]oc\b|\bsqu[e]ue\b|\bsl[u]rm\b|\brt[m]ux\b|\bs[s]h://)'
  '(-----BEGIN (RSA |EC |OPENSSH )?PR[I]VATE KEY-----|gh[p]_[A-Za-z0-9]{36}|AT[A]TT3x)'
)

# Public tokens matching uppercase-prefix + hyphen + digits that are benign.
JIRA_ALLOWLIST_RE='^(UTF|ISO|SHA|AES|RFC|CVE|RX|RTX|PRO|RDNA|CDNA|MI|EPYC|AVX|SSE|IEEE|ANSI|POSIX|HTTP|TLS|PCI|NVME|DDR|LPDDR|HBM|VRAM|FP|BF|INT|UINT|NVFP|MXFP|HIP|ROCM|CUDA|SM|GFX|STQ|DQ|IQ|UD|Q|V|MIT|GPL|BSD|APACHE|CC|SPDX|CWE|SW|HW|PR|MR|CI|CD|AMD|ATI|WIN|MAC|ARM|X86|MTP|MODEL|MATH|FWHT|XL|OF|SECRET)-[0-9]+$'

# Benign upstream public literals (Docker standard host alias and SSRF unit-test mocks).
BENIGN_LINE_RE='(host\.docker\.internal|internal-dns\.corp|/home/someone/private/)'

HITS=0

filter_jira_hits() {
  local line token matched
  while IFS= read -r line; do
    matched=0
    while IFS= read -r token; do
      [[ -n "${token}" ]] || continue
      if [[ ! "${token}" =~ ${JIRA_ALLOWLIST_RE} ]]; then
        matched=1
        break
      fi
    done < <(printf '%s\n' "${line}" | grep -Eo '\b[A-Z]{2,10}-[0-9]{3,6}\b' || true)
    if [[ "${matched}" -eq 1 ]]; then
      printf '%s\n' "${line}"
    fi
  done
}

filter_benign() {
  grep -Ev "${BENIGN_LINE_RE}" || true
}

scan_git_files() {
  local repo="$1"
  local i name regex out
  for ((i = 0; i < ${#RULE_NAMES[@]}; i++)); do
    name="${RULE_NAMES[i]}"
    regex="${RULE_REGEXES[i]}"
    out="$(git -C "${repo}" grep -IEn -e "${regex}" 2>/dev/null || true)"
    if [[ -n "${out}" ]]; then
      out="$(printf '%s\n' "${out}" | filter_benign)"
    fi
    if [[ -n "${out}" ]] && [[ "${name}" == "jira-ticket-key" ]]; then
      out="$(printf '%s\n' "${out}" | filter_jira_hits)"
    fi
    if [[ -n "${out}" ]]; then
      while IFS= read -r line; do
        printf 'FAIL [file:%s] %s\n' "${name}" "${line}" >&2
        HITS=$((HITS + 1))
      done <<< "${out}"
    fi
  done

  if [[ -n "${EXTRA_PATTERNS_FILE}" ]]; then
    out="$(git -C "${repo}" grep -IEn -f "${EXTRA_PATTERNS_FILE}" 2>/dev/null || true)"
    if [[ -n "${out}" ]]; then
      while IFS= read -r line; do
        printf 'FAIL [file:extra-pattern] %s\n' "${line}" >&2
        HITS=$((HITS + 1))
      done <<< "${out}"
    fi
  fi
}

scan_git_history() {
  local repo="$1"
  local tmp_log
  tmp_log="$(mktemp)"
  trap 'rm -f "${tmp_log}"' RETURN

  # Scan commit metadata (author, email, subject, body) and all diffs across every ref.
  git -C "${repo}" log --all --format='COMMIT %H %an <%ae> %cn <%ce> %s%n%b' -p > "${tmp_log}" 2>/dev/null || true

  # Reject machine-FQDN commit emails (user@host.domain.tld) other than GitHub noreply.
  local bad_emails
  bad_emails="$(git -C "${repo}" log --all --format='%H %ae%n%H %ce' 2>/dev/null | grep -Ev 'users\.noreply\.github\.com$' | grep -E '@[a-zA-Z0-9-]+\.[a-zA-Z0-9-]+\.[a-zA-Z]{2,}$' || true)"
  if [[ -n "${bad_emails}" ]]; then
    while IFS= read -r line; do
      printf 'FAIL [git-log:machine-fqdn-email] %s\n' "${line}" >&2
      HITS=$((HITS + 1))
    done <<< "${bad_emails}"
  fi

  local i name regex out
  for ((i = 0; i < ${#RULE_NAMES[@]}; i++)); do
    name="${RULE_NAMES[i]}"
    regex="${RULE_REGEXES[i]}"
    out="$(grep -En -e "${regex}" "${tmp_log}" 2>/dev/null || true)"
    if [[ -n "${out}" ]]; then
      out="$(printf '%s\n' "${out}" | filter_benign)"
    fi
    if [[ -n "${out}" ]] && [[ "${name}" == "jira-ticket-key" ]]; then
      out="$(printf '%s\n' "${out}" | filter_jira_hits)"
    fi
    if [[ -n "${out}" ]]; then
      while IFS= read -r line; do
        printf 'FAIL [git-log:%s] %s\n' "${name}" "${line}" >&2
        HITS=$((HITS + 1))
      done <<< "${out}"
    fi
  done

  if [[ -n "${EXTRA_PATTERNS_FILE}" ]]; then
    out="$(grep -En -f "${EXTRA_PATTERNS_FILE}" "${tmp_log}" 2>/dev/null || true)"
    if [[ -n "${out}" ]]; then
      while IFS= read -r line; do
        printf 'FAIL [git-log:extra-pattern] %s\n' "${line}" >&2
        HITS=$((HITS + 1))
      done <<< "${out}"
    fi
  fi
}

IS_GIT=0
if git -C "${TARGET_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  IS_GIT=1
fi

FILE_COUNT=0
if [[ "${IS_GIT}" -eq 1 ]]; then
  FILE_COUNT="$(git -C "${TARGET_DIR}" ls-files | wc -l | tr -d ' ')"
  echo "[audit] scanning ${FILE_COUNT} tracked files in git repo: ${TARGET_DIR}"
  scan_git_files "${TARGET_DIR}"

  if [[ "${SCAN_GIT_LOG}" -eq 1 ]]; then
    echo "[audit] scanning git log --all"
    scan_git_history "${TARGET_DIR}"
  fi
else
  echo "error: ${TARGET_DIR} is not a git repository" >&2
  exit 2
fi

if [[ "${HITS}" -gt 0 ]]; then
  echo "[audit] FAILED: ${HITS} sanitization violation(s) found across ${FILE_COUNT} file(s)." >&2
  exit 1
fi

echo "[audit] PASSED: 0 sanitization violations across ${FILE_COUNT} file(s)."
exit 0
