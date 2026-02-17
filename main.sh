setup () {
    # To create an environment with Python 3.13, PyTorch 2.9.1, and CUDA 12.6:
    # `setup 3.13 2.9.1 126`
    local p="$1"
    local t="$2"
    local c="$3"
    uv python install "$p"
    uv venv --clear --python "$p" env
    source env/bin/activate
    uv pip install --reinstall torch=="$t" tqdm numpy --index-url="https://download.pytorch.org/whl/cu$c"
}

run () {
    local p="$1"
    local t="$2"
    local c="$3"
    echo "{\"python\": \"$p\", \"torch\": \"$t\", \"cuda\": \"$c\"}"
    setup "$p" "$t" "$c" &> /dev/null
    python main.py "reports/p$p-t$t-c$c"
}


t="2.10.0"
for p in "3.10" "3.13"; do
  for c in "126" "128" "130"; do
    run "$p" "$t" "$c"
  done
done


t="2.9.1"
for p in "3.10" "3.13"; do
  for c in "126" "128" "130"; do
    run "$p" "$t" "$c"
  done
done


t="2.8.0"
for p in "3.10" "3.13"; do
  for c in "126" "128" "129"; do
    run "$p" "$t" "$c"
  done
done

t="2.7.1"
for p in "3.10" "3.13"; do
  for c in "118" "126" "128"; do
    run "$p" "$t" "$c"
  done
done


t="2.6.0"
for p in "3.10" "3.13"; do
  for c in "118" "124" "126"; do
    run "$p" "$t" "$c"
  done
done
