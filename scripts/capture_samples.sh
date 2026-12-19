#!/usr/bin/env bash
# Captures real samples of every upstream data product Kessler uses into
# fixtures/, so parsers and tests are written against real payloads.
# Runs in GitHub Actions (the dev sandbox cannot reach these hosts).
set -u
OUT=fixtures
mkdir -p "$OUT/gp" "$OUT/socrates" "$OUT/swpc" "$OUT/ll2" "$OUT/spacedata" "$OUT/supgp" "$OUT/headers"
UA="Kessler/0.1 (+https://github.com/divensiyal/kessler)"
fetch() {  # relpath url
  local rel="$1" url="$2" hdr
  hdr="$OUT/headers/$(echo "$rel" | tr '/' '_').txt"
  if ! curl -sSL --compressed --max-time 180 -A "$UA" -D "$hdr" -o "$OUT/$rel" "$url"; then
    echo "FAILED $url" >> "$OUT/failures.txt"
  fi
  echo "$(wc -c < "$OUT/$rel" 2>/dev/null || echo 0) $(head -c 3 "$hdr" >/dev/null 2>&1; awk 'NR==1{print $2}' "$hdr") $url" >> "$OUT/index.txt"
  sleep 2
}
C=https://celestrak.org
for g in active stations visual last-30-days analyst fengyun-1c-debris iridium-33-debris cosmos-2251-debris cosmos-1408-debris; do
  fetch "gp/$g.csv" "$C/NORAD/elements/gp.php?GROUP=$g&FORMAT=csv"
done
fetch gp/gpz-plus.csv  "$C/NORAD/elements/gp.php?SPECIAL=GPZ-PLUS&FORMAT=csv"
fetch gp/decaying.csv  "$C/NORAD/elements/gp.php?SPECIAL=DECAYING&FORMAT=csv"
fetch satcat.csv       "$C/pub/satcat.csv"
fetch socrates/sort-minRange.csv "$C/SOCRATES/sort-minRange.csv"
fetch socrates/sort-maxProb.csv  "$C/SOCRATES/sort-maxProb.csv"
fetch spacedata/SW-Last5Years.csv "$C/SpaceData/SW-Last5Years.csv"
fetch supgp/starlink.csv "$C/NORAD/elements/supplemental/sup-gp.php?FILE=starlink&FORMAT=csv"
fetch gp-index.html "$C/NORAD/elements/"
S=https://services.swpc.noaa.gov
fetch swpc/noaa-planetary-k-index-forecast.json "$S/products/noaa-planetary-k-index-forecast.json"
fetch swpc/noaa-planetary-k-index.json          "$S/products/noaa-planetary-k-index.json"
fetch swpc/45-day-forecast.json                 "$S/json/45-day-forecast.json"
fetch swpc/f107_cm_flux.json                    "$S/json/f107_cm_flux.json"
fetch swpc/3-day-geomag-forecast.txt            "$S/text/3-day-geomag-forecast.txt"
fetch swpc/27-day-outlook.txt                   "$S/text/27-day-outlook.txt"
fetch ll2/upcoming.json "https://ll.thespacedevs.com/2.3.0/launches/upcoming/?limit=40&mode=normal&hide_recent_previous=true"
# Is Solarstorm's forecast API live yet? (Kessler falls back to NOAA if not.)
fetch solarstorm-probe.html "https://divensiyal.github.io/solarstorm/"
echo done
