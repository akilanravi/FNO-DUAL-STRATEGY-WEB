#!/usr/bin/env bash
# Waits until 08:40 IST, then starts every live workflow that is not already running. Safe to run more than once.
set -uo pipefail
export TZ=Asia/Kolkata
now=$(date +%s); start=$(date -d "today 08:40" +%s); close=$(date -d "today 15:20" +%s); open=$(date -d "today 09:15" +%s)
if [ "$(date +%u)" -gt 5 ]; then echo "Weekend: nothing to start."; exit 0; fi
if [ "$now" -ge "$close" ]; then echo "Market closed: nothing to start."; exit 0; fi
wait=$((start - now))
if [ "$wait" -gt 20400 ]; then echo "Too early to wait in one job; a later starter run takes over."; exit 0; fi
if [ "$wait" -gt 0 ]; then echo "Waiting ${wait}s until 08:40 IST"; sleep "$wait"; fi

failed=0
active() { # number of runs of workflow $1 that are running or waiting
  gh api "repos/$REPO/actions/workflows/$1/runs?per_page=20" --jq '[.workflow_runs[] | select(.status != "completed")] | length'
}
launch() { # workflow file, inputs...
  local wf=$1 n i; shift
  if ! n=$(active "$wf"); then n=0; fi
  # After the open, a running copy is enough: the take-over copy is only needed when starting the day.
  if [ "$(date +%s)" -ge "$open" ] && [ "$n" -ge 1 ]; then echo "$wf is already running"; return; fi
  for ((i = n; i < 2; i++)); do
    if gh workflow run "$wf" --repo "$REPO" --ref "$REF" "$@" || { sleep 15; gh workflow run "$wf" --repo "$REPO" --ref "$REF" "$@"; }; then
      echo "Started $wf"
    else echo "::error::Could not start $wf"; failed=1; fi
    sleep "${GAP:-20}"     # let the 1st run take the concurrency slot before the 2nd queues
  done
  if [ "$n" -ge 2 ]; then echo "$wf is already running"; fi
}
launch live_feed_and_1y_calendar.yaml -f run_mode=live_day
launch cpr-swing-scanner.yml -f mode=live
launch options_radar.yml -f loop=true
launch watchlist_alerts.yml -f mode=live
# keep the timetable alive too (it starts everything else through the day)
if [ "$(active timetable.yml || echo 0)" = 0 ]; then gh workflow run timetable.yml --repo "$REPO" --ref "$REF" || failed=1; fi
exit $failed
