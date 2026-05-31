#!/usr/bin/env bash
# download_ref_images.sh — fetch the reference images used in our experiments.
#
# Creates two folders under data/ and downloads into each:
#   data/unitree_g1_ref_images/      → Unitree G1 identity references (IP-Adapter)
#   data/helix_02_ref_poses_images/  → robot pose references for the Depth experiments
#
# Images are saved with the correct extension (detected from content), so a
# .webp served as such stays .webp. Safe to re-run (existing files are skipped).
#
# Usage:  bash download_ref_images.sh
#
set -uo pipefail   # NOT -e: a single dead link must not abort the whole batch
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
G1_DIR="data/unitree_g1_ref_images"
POSE_DIR="data/helix_02_ref_poses_images"
mkdir -p "${G1_DIR}" "${POSE_DIR}"

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

# "<basename>|<url>"  — basename gets an auto-detected image extension.
UNITREE_G1=(
  "g1_01|https://encrypted-tbn1.gstatic.com/shopping?q=tbn:ANd9GcTI8yCEpv2T-zaTEQZQ8D-KMxMPYEXWrY8gFipMQTN0nXLWuVsZrV8ZlJF9AA3Pk14K0-nTQ4NuGMkoXhglEXMpexITZ-LHROvyzRzb3YPDvmFFnYtubx0VwnWx4a_SWuU0aaZAHg&usqp=CAc"
  "g1_02|https://encrypted-tbn2.gstatic.com/shopping?q=tbn:ANd9GcQrzVBumHQhwEKle7KHqSl_Tk-YQsQFrXOxwmJErNq7banwNR6KTLoqtMtygCW1v6woU8iGPTgB9JbmLxL-DEcimfML_A1ZTDsFXsuIfV7e14Pz55SXNvhHTz3_&usqp=CAc"
  "g1_03|https://encrypted-tbn3.gstatic.com/shopping?q=tbn:ANd9GcRaeOTTK850xx1QeeXMc70TF9Tti-2AUtkvF06VEChzOvy2N68T6nypRNnwsAP3dMzgIiyk_KJq7Mfgr4qP4Yg8aQH4r5NgD0G7KZY3h-pmRFUvhvWInLt0n05KPliHjjY3ykb10Q&usqp=CAc"
  "g1_04|https://encrypted-tbn1.gstatic.com/shopping?q=tbn:ANd9GcR4JE3VFmw2lyxi3NAmiFlxNmvhIVEh-HfkgTv7wBr_eAYtibOdIQMzgyAZvAVmwgSr-2YqJ1gE9h5_rjauMYsJ1Xws_lhw1-mz9NwCo4od4BU-rc6wqliztC_QGlpSJDB-3_MxiTY&usqp=CAc"
  "g1_05|https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcSHOkEBx_L2hqbai-o4DRdBqY2uatOh2rRih9zrsbPfOuE7RmKPlXVy3RZGWZBwXYV_8RfEB2b0fvNYm2cjVVgyFsumukNJMH-jPcjMm2h4mvJDxmXOASvhoEQWkEdkHzp9y_vM3w&usqp=CAc"
  "g1_06|https://encrypted-tbn3.gstatic.com/shopping?q=tbn:ANd9GcSYJpcVdv74dPv3E9rldjn2IHG7GqVaeYyJAh-iMP4tShJnahf4_1s8Zv_3dZf89EvHQUe6dQUnQ2BCVXlba0joMZxO8ZkHsyKd4XDF2ajM0-oeWOxb-VHSqfU&usqp=CAc"
  "g1_07|https://encrypted-tbn2.gstatic.com/shopping?q=tbn:ANd9GcSClW5usn22AahKr-42wWMGCtPGzZQTdAabZJXt6vD97h0Qv3Zq5-K4Y_zwQ274Y5jCdFbbauJYBTfrISek5keC5W2_02WjUrhFIX5RZbw&usqp=CAc"
  "g1_08|https://encrypted-tbn3.gstatic.com/shopping?q=tbn:ANd9GcTbxMXGg2FZCRJhK5GXOD9FeAMupM5h89kSVTp0W73xE-zOm-KNnJAM03vdhxYnXrcg3K8A1HmXEfGfys0avd7-XOXCDd7jjZEoO2a9KjMnuP4NhcdIcdiu&usqp=CAc"
  "g1_09|https://www.robotlab.com/hs-fs/hubfs/G1%20image%202.jpg?width=2000&name=G1%20image%202.jpg"
  "g1_10|https://www.generationrobots.com/20448-product_cover/robot-humanoide-g1.jpg"
  "g1_11|https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRcZbVCck3kb-qYCHE8XW_YQrZ-2Tue1xA-7A&s"
  "g1_12|https://www.maverickdrone.com/cdn/shop/files/a2Do0a1u_400x400_34932c3c-0dd6-4ace-b060-c8af7628c981.jpg?v=1716476244"
  "g1_13|https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcR8sAqe0JUCVH9loStqrXfEJtRR0kOmxjwJKw&s"
  "g1_14|https://images.techeblog.com/wp-content/uploads/2025/02/27194450/unitree-g1-humanoid-robot-kung-fu.jpg"
)

# Two robot-pose references used as depth sources in the DepthAnything experiments.
HELIX_POSES=(
  "cleaning_pose_youtube|https://i.ytimg.com/vi/VGTOP9sFA7U/hq720.jpg?sqp=-oaymwEhCK4FEIIDSFryq4qpAxMIARUAAAAAGAElAADIQj0AgKJD&rs=AOn4CLBTi6-Smx1LW11WIrNbCdgOW08isQ"
  "figure03_pose|https://parametric-architecture.com/wp-content/uploads/2025/10/Figure-03-humanoid-robots-Figure-AI-07.webp"
)

ok=0; fail=0

fetch() {
    local dir="$1" base="$2" url="$3"
    # Skip if already downloaded (any extension).
    if ls "${dir}/${base}".* >/dev/null 2>&1; then
        echo -e "  ${YELLOW}skip${NC}  ${dir}/${base}.* (exists)"; ok=$((ok+1)); return
    fi
    local tmp="${dir}/${base}.download"
    if curl -fsSL --retry 3 --connect-timeout 20 -A "${UA}" "${url}" -o "${tmp}"; then
        # Pick an extension from the actual content type.
        local mime ext
        mime=$(file -b --mime-type "${tmp}" 2>/dev/null || echo "")
        case "${mime}" in
            image/jpeg) ext=jpg ;;
            image/png)  ext=png ;;
            image/webp) ext=webp ;;
            image/gif)  ext=gif ;;
            image/*)    ext="${mime#image/}" ;;
            *)          ext="" ;;
        esac
        if [ -z "${ext}" ]; then
            rm -f "${tmp}"
            echo -e "  ${RED}fail${NC}  ${base}  (not an image: ${mime:-unknown})"; fail=$((fail+1)); return
        fi
        mv "${tmp}" "${dir}/${base}.${ext}"
        echo -e "  ${GREEN}ok${NC}    ${dir}/${base}.${ext}"; ok=$((ok+1))
    else
        rm -f "${tmp}"
        echo -e "  ${RED}fail${NC}  ${base}  (download error)"; fail=$((fail+1))
    fi
}

echo ""
echo "=== Unitree G1 references → ${G1_DIR} ==="
for entry in "${UNITREE_G1[@]}"; do fetch "${G1_DIR}" "${entry%%|*}" "${entry#*|}"; done

echo ""
echo "=== Robot pose references → ${POSE_DIR} ==="
for entry in "${HELIX_POSES[@]}"; do fetch "${POSE_DIR}" "${entry%%|*}" "${entry#*|}"; done

echo ""
echo "=========================================================="
echo -e "  Done: ${GREEN}${ok} ok${NC}, ${RED}${fail} failed${NC}"
echo "  ${G1_DIR}/      ($(ls "${G1_DIR}" 2>/dev/null | wc -l) files)"
echo "  ${POSE_DIR}/  ($(ls "${POSE_DIR}" 2>/dev/null | wc -l) files)"
[ "${fail}" -gt 0 ] && echo -e "  ${YELLOW}Note:${NC} some links (esp. Google CDN thumbnails) can expire; replace dead URLs in this script."
echo "=========================================================="
