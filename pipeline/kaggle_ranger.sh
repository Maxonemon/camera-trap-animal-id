#!/bin/bash
# Ranger SD-card tool tests on Kaggle (real photos -> ranger CSV + score). Input to attach: the notebook whose Output holds
# pipeline/stage3/convnext_t (fork-of-notebook0852af9561).
#   bash pipeline/kaggle_ranger.sh          Serengeti: 396 photos, 3 memory cards, 2 unseen cameras (no people: LILA removed them)
#   bash pipeline/kaggle_ranger.sh people   Seattle(ish) Camera Traps: 258 photos, 80 bursts, 30 with a (consenting) person
stamp() { echo "=== $(date -u '+%H:%M:%S') $*"; }
BEST=$(find /kaggle/input /kaggle/usr/lib -maxdepth 9 -type f -path '*pipeline/stage3/convnext_t/best.pt' 2>/dev/null | head -1)
echo "run: $BEST | SN_MODEL: $SN_MODEL"
[ -z "$BEST" ] && { echo "missing input"; exit 1; }
mkdir -p /kaggle/working/pipeline && cp -r $(dirname $BEST) /kaggle/working/pipeline/convnext_t
if [ "$1" == "people" ]; then
  stamp ranger test people
  python pipeline/ranger_test.py --run /kaggle/working/pipeline/convnext_t --manifest pipeline/ranger_test_people_manifest.csv \
      --banner 0 --card /kaggle/temp/sdcard_people --out /kaggle/working/ranger_test_people
else
  stamp ranger test
  python pipeline/ranger_test.py --run /kaggle/working/pipeline/convnext_t --out /kaggle/working/ranger_test
fi
stamp done
