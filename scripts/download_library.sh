#!/usr/bin/env bash
# Downloads training data into library/ next to this project. Resumable: rerun to continue.
# Progress: library/download.log when run as
#   scripts/download_library.sh > library/download.log 2>&1 &
#
# Each file gets two markers next to it:
#   FILE.version  the server's ETag/Last-Modified when the download started. If the server
#                 publishes a new version (Wikipedia's "latest" dumps do), a partial file is
#                 restarted instead of resumed, so two versions are never spliced together.
#   FILE.done     written once the file is complete; finished files are never touched again.
# Don't edit this file while it runs: bash reads scripts as it goes.
set -u
LIB="$(cd "$(dirname "$0")/.." && pwd)/library"
HF=https://huggingface.co/datasets

size() { stat -c%s "$1" 2>/dev/null || echo 0; }

get() {  # get URL DEST
  local url=$1 dest=$2 meta="$2.version" done="$2.done" head want version
  mkdir -p "$(dirname "$dest")"
  [ -f "$done" ] && { echo "OK   $dest"; return 0; }
  head=$(curl -sIL --max-time 60 "$url" | tr -d '\r')
  want=$(grep -i '^content-length' <<< "$head" | tail -1 | tr -dc 0-9)
  version=$(grep -iE '^(etag|last-modified):' <<< "$head" | tail -2 | tr '\n' ' ')
  if [ -f "$dest" ] && [ ! -f "$meta" ] && [ -n "$want" ] && [ "$(size "$dest")" = "$want" ]; then
    touch "$done"; echo "OK   $dest"; return 0   # finished before these markers existed
  fi
  if [ -f "$dest" ] && [ -f "$meta" ] && [ "$(cat "$meta")" != "$version" ]; then
    echo "NEW  $dest changed on the server; restarting it"; rm -f "$dest"
  fi
  if [ -n "$want" ] && [ "$(size "$dest")" -gt "$want" ]; then rm -f "$dest"; fi
  printf '%s' "$version" > "$meta"
  for try in 1 2 3 4 5; do
    curl -sL --retry 5 --retry-delay 10 -C - -o "$dest" "$url"
    if [ -z "$want" ] && [ -s "$dest" ]; then touch "$done"; echo "OK?  $dest (size unknown)"; return 0; fi
    if [ "$(size "$dest")" = "$want" ]; then touch "$done"; echo "OK   $dest"; return 0; fi
    sleep 15
  done
  echo "FAIL $dest <- $url"
}

hf_dir() {  # hf_dir REPO SUBDIR DEST
  local files=""
  for try in 1 2 3 4 5 6; do  # the listing API sometimes answers with an error page
    files=$(curl -sf --max-time 60 "https://huggingface.co/api/datasets/$1/tree/main/$2" \
      | python3 -c "import sys,json;[print(x['path']) for x in json.load(sys.stdin) if x['type']=='file']" 2>/dev/null) \
      && [ -n "$files" ] && break
    files=""; sleep 30
  done
  [ -z "$files" ] && { echo "FAIL listing $1/$2"; return; }
  while read -r p; do get "$HF/$1/resolve/main/$p" "$3/$(basename "$p")"; done <<< "$files"
}

echo "== books"
mkdir -p "$LIB/books"
mv "$LIB"/*.txt "$LIB/books/" 2>/dev/null
rm -f "$LIB/books/war_and_peace.txt"
get https://gutenberg.pglaf.org/cache/epub/2600/pg2600.txt "$LIB/books/war_and_peace.txt"

echo "== emotion / colour"
E=$LIB/emotion
hf_dir google-research-datasets/go_emotions simplified "$E/go_emotions/simplified"
hf_dir google-research-datasets/go_emotions raw        "$E/go_emotions/raw"
get "$HF/google-research-datasets/go_emotions/resolve/main/README.md" "$E/go_emotions/README.md"
hf_dir dair-ai/emotion split "$E/dair_emotion"
get "$HF/dair-ai/emotion/resolve/main/README.md" "$E/dair_emotion/README.md"
for f in AnnotatedData/en-annotated.tsv AnnotatedData/fi-annotated.tsv AnnotatedData/neu_en.txt AnnotatedData/neu_fi.txt README.md; do
  get "https://raw.githubusercontent.com/Helsinki-NLP/XED/master/$f" "$E/xed/$(basename "$f")"
done
B="$HF/brighter-dataset/BRIGHTER-emotion-categories/resolve/main"
for s in train dev test; do get "$B/eng/$s-00000-of-00001.parquet" "$E/brighter/eng/$s.parquet"; done
get "$B/README.md" "$E/brighter/README.md"
get https://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Lexicon.zip      "$E/nrc/NRC-Emotion-Lexicon.zip"
get https://saifmohammad.com/Lexicons/NRC-Colour-Lexicon-v0.92.zip         "$E/nrc/NRC-Colour-Lexicon-v0.92.zip"
get https://saifmohammad.com/WebDocs/NRC-Hashtag-Emotion-Lexicon-v0.2.zip  "$E/nrc/NRC-Hashtag-Emotion-Lexicon-v0.2.zip"

echo "== wikipedia (small)"
W=https://dumps.wikimedia.org
get $W/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2 "$LIB/wikipedia/simplewiki-latest-pages-articles.xml.bz2"
get $W/fiwiki/latest/fiwiki-latest-pages-articles.xml.bz2         "$LIB/wikipedia/fiwiki-latest-pages-articles.xml.bz2"

echo "== tinystories"
for f in TinyStoriesV2-GPT4-train.txt TinyStoriesV2-GPT4-valid.txt README.md; do
  get "$HF/roneneldan/TinyStories/resolve/main/$f" "$LIB/llm/tinystories/$f"
done

echo "== english wikipedia (26 GB)"
get $W/enwiki/latest/enwiki-latest-pages-articles.xml.bz2 "$LIB/wikipedia/enwiki-latest-pages-articles.xml.bz2"

echo "== fineweb-edu sample-10BT (28.5 GB)"
hf_dir HuggingFaceFW/fineweb-edu sample/10BT "$LIB/llm/fineweb_edu_10BT"

echo "== openwebtext (24 GB)"
hf_dir Skylion007/openwebtext plain_text "$LIB/llm/openwebtext"

echo "== DONE"; du -sh "$LIB"/*
