#!/bin/bash
# Checks the symptom checker project (Phase 1 + Phase 2) and prints PASS/FAIL lines.
# Run from inside the symptom_checker folder:   bash check_project.sh

pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1"; fail=$((fail+1)); }
check() { if eval "$2" >/dev/null 2>&1; then ok "$1"; else bad "$1"; fi; }
has()   { if echo "$2" | grep -qF -- "$3"; then ok "$1"; else bad "$1"; fi; }
lacks() { if echo "$2" | grep -qF -- "$3"; then bad "$1"; else ok "$1"; fi; }

echo
echo "=== 1. Environment"
check "Inside the symptom_checker folder (train.py found)" '[ -f train.py ]'
check "Virtual environment is active" '[ -n "$VIRTUAL_ENV" ]'
check "pandas, scikit-learn, joblib import correctly" 'python -c "import pandas, sklearn, joblib"'

echo
echo "=== 2. Files"
for f in train.py predict.py extractor.py README.md requirements.txt .gitignore data/dataset.csv; do
  check "$f exists" "[ -f $f ]"
done
check "predict.py has the --text option (new version)" 'grep -q -- "--text" predict.py'
check "No syntax errors in the Python files" 'python -m py_compile train.py predict.py extractor.py'

echo
echo "=== 3. Phase 1: training and evaluation"
out1=$(python train.py 2>&1)
out2=$(python train.py 2>&1)
has   "train.py runs and saves the best model" "$out1" "Saved best model"
has   "Data is de-duplicated (unique cases reported)" "$out1" "unique cases"
has   "Accuracy reported at 30% of symptoms" "$out1" "keep_0.3"
lacks "No FutureWarning from scikit-learn" "$out1" "FutureWarning"
if [ "$out1" = "$out2" ]; then ok "Results are reproducible (two runs identical)"; else bad "Results are reproducible (two runs identical)"; fi
check "models/model.joblib was created" '[ -f models/model.joblib ]'

echo
echo "=== 4. Phase 1: predictions and triage"
p1=$(python predict.py itching skin_rash nodal_skin_eruptions 2>&1)
top=$(echo "$p1" | python -c "import sys,json; print(json.load(sys.stdin)['possible_conditions'][0]['disease'])" 2>&1)
if [ "$top" = "Fungal infection" ]; then ok "itching + skin rash + nodal eruptions -> Fungal infection"; else bad "itching + skin rash + nodal eruptions -> Fungal infection (got: $top)"; fi
has "Disclaimer is shown" "$p1" "not a medical diagnosis"
p2=$(python predict.py chest_pain breathlessness sweating 2>&1)
if echo "$p2" | grep -A3 '"urgent"' | grep -q chest_pain; then ok "Chest pain triggers the urgent flag"; else bad "Chest pain triggers the urgent flag"; fi

echo
echo "=== 5. Phase 2: free-text input"
t1=$(python predict.py --text "I have a bad headache and my skin is itchy, but no fever" 2>&1)
has "Understands 'headache' and 'itchy'" "$t1" "['headache', 'itching']"
has "Negation: 'no fever' is recorded as NOT present" "$t1" "NOT have: ['high_fever']"
t2=$(python predict.py --text "my chest hurts and I am short of breath" 2>&1)
if echo "$t2" | grep -A3 '"urgent"' | grep -q chest_pain; then ok "Free text 'chest hurts' triggers the urgent flag"; else bad "Free text 'chest hurts' triggers the urgent flag"; fi
t3=$(python predict.py --text "I don't have a cough or chest pain, just a runny nose and sneezing" 2>&1)
first=$(echo "$t3" | head -1)
lacks "Denied symptoms are not added ('no chest pain')" "$first" "chest_pain"
has   "Understands 'runny nose'" "$first" "runny_nose"
t4=$(python predict.py --text "I feel great today" 2>&1)
has "Says so when no symptoms are recognised" "$t4" "could not recognise"

echo
echo "=== 6. GitHub"
check "Git repository exists" 'git rev-parse --git-dir'
check "GitHub remote is set" 'git remote get-url origin'
check "venv, models and CSV files are not tracked" '! git ls-files | grep -qE "^(venv/|models/|data/.*\.csv)"'
if [ -z "$(git status --porcelain 2>/dev/null)" ]; then
  ok "All changes are committed"
else
  bad "Uncommitted changes (list below; new Phase 3 files here are expected)"
  git status --short | sed 's/^/          /'
fi
check "Latest commit is pushed to GitHub" '[ "$(git rev-parse HEAD)" = "$(git rev-parse @{u})" ]'

echo
echo "=============================="
echo "  $pass checks passed, $fail failed"
echo "=============================="
