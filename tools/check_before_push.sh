#!/usr/bin/env bash
# Pre-push privacy and portability check. Run from the repository root:
#   bash tools/check_before_push.sh
# Every section should print "OK". Anything listed must be fixed before pushing.

set -u
fail=0
code_files=$(git ls-files 2>/dev/null || find . -type f -not -path "./.git/*")

section () { printf "\n== %s\n" "$1"; }
report () {
  if [ -n "$1" ]; then printf "%s\n" "$1"; fail=1; else echo "OK"; fi
}

section "1. Hard-coded cluster or home paths"
report "$(grep -nE '/rds/|/home/|/Users/|kskc2|rds-pXaBn8E6hyM|/mnt/' $code_files 2>/dev/null | grep -v 'tools/check_before_push.sh')"

section "2. Data files tracked by git (should be none)"
report "$(printf '%s\n' $code_files | grep -E '\.(csv|tsv|xlsx?|nii(\.gz)?|mif|h5|rds|RData|pkl|npy)$')"

section "3. Possible participant identifiers (review each hit manually)"
# Adjust the pattern to the cohort's ID format if it differs.
report "$(grep -nE '\b(sub-?[0-9]{2,}|[A-Z]{2,4}_?[0-9]{3,})\b' $code_files 2>/dev/null | grep -v 'tools/check_before_push.sh' | head -50)"

section "4. Dates of birth, personal names or e-mail addresses"
report "$(grep -nE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|date_of_birth|\bDOB\b' $code_files 2>/dev/null | grep -v 'tools/check_before_push.sh')"

section "5. Large files (> 1 MB)"
report "$(find . -type f -size +1M -not -path './.git/*')"

echo
if [ "$fail" -eq 0 ]; then echo "All checks passed."; else echo "Fix the items above before pushing."; fi
exit "$fail"
