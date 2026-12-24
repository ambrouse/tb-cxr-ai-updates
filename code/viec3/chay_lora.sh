#!/usr/bin/env bash
# Chạy LoRA từng khúc ngắn trên máy dùng chung: hết khúc, có người xếp hàng, hoặc máy không nguội nổi, thì lưu và nhả GPU.
# Dùng: CONG="<lệnh cổng việc nặng, có thể để trống>" PY=<python> chay_lora.sh <thư mục làm việc> [phút mỗi khúc]
set -uo pipefail
cd "$1"; PHUT="${2:-30}"; PY="${PY:-python}"; hong=0
cho_mat() {  # đợi ngoài hàng nên không giữ GPU: khi việc này nghỉ, máy phải dưới mức chạy lại (trung bình 1 phút)
  local tb muc
  while :; do
    tb=$(for _ in {1..12}; do cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1; sleep 5; done | awk '{s += $1} END {printf "%.1f", NR ? s / NR / 1000 : 0}')
    muc=$(awk 'NR == 1 && NF == 2 {print $2}' "${MUC_NHIET:-/dev/null}" 2>/dev/null); muc=${muc:-64}
    awk -v t="$tb" -v m="$muc" 'BEGIN {exit !(t < m)}' && { echo "$(date +'%F %T') máy lúc nghỉ $tb độ, vào hàng"; return; }
    echo "$(date +'%F %T') máy lúc nghỉ $tb độ, chưa dưới $muc, đợi thêm"; sleep "${DOI:-240}"
  done
}
while :; do
  cho_mat
  ${CONG:-} "$PY" -u code/lora.py --anh du-lieu/anh-hcm --dac-trung nguon.npz hcm.npz --csv "du-lieu/Lunit_Versions_-_Dryad_Data_Set.csv" --goc goc.pt --ra lora --phut "$PHUT"
  r=$?
  case $r in
    0) echo "$(date +'%F %T') XONG"; exit 0 ;;
    75) hong=0 ;;                                # còn việc: đợi máy mát rồi xếp hàng lại
    4) echo "$(date +%T) cổng chưa cho vào, thử lại"; sleep 60 ;;
    *) hong=$((hong + 1)); echo "$(date +%T) lỗi mã $r, lần $hong"; [ $hong -ge 3 ] && exit 1; sleep 60 ;;
  esac
done
