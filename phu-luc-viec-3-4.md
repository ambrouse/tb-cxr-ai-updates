# Phụ lục kỹ thuật cho Việc 3 và Việc 4

- **Ngày khoá:** 22/12/2026, trước khi tải ảnh và trước khi train bất cứ model nào.
- **Đã biết lúc viết:** kết quả Việc 2 (11 người bị mất trên 253). Chưa biết gì về model mở.
- Bổ sung cho `ke-hoach-phan-tich.md`, không thay mục nào trong đó. Sửa sau ngày này thì ghi vào `ket-qua/thay-doi-ke-hoach.md`.

## 1. Dữ liệu và nhãn

| Vai trò | Bộ | Dương tính | Âm tính |
|---|---|---|---|
| Train nơi cũ | TBX11K train + Shenzhen | Lao hoạt động (kể cả vừa hoạt động vừa cũ); lao ở Shenzhen | Khoẻ, bệnh khác, chỉ có lao cũ |
| Kiểm tra nơi cũ, chọn ngưỡng | TBX11K val + Montgomery | như trên | như trên |
| Nơi mới | TP.HCM, 2.708 người | Xpert dương tính | Xpert âm tính |

Lao cũ đã khỏi tính là âm tính, vì Xpert cũng không coi đó là lao đang hoạt động.

## 2. Ảnh

Mọi bộ đi qua đúng một hàm: đổi sang xám, đảo nếu là âm bản, cắt 0,5% điểm tối nhất và sáng nhất, đưa cạnh ngắn về **512**, cắt giữa thành 512×512, rồi mới phóng lên 518×518 cho RAD-DINO. Đề cương ghi 518 ngay từ đầu; đổi sang 512 vì TBX11K chỉ có cỡ đó, làm vậy ảnh TP.HCM không nét hơn các bộ khác.

## 3. Model gốc

- RAD-DINO đứng yên. Đặc trưng là token CLS nối với trung bình các token ảnh, 1.536 số. Chuẩn hoá theo tập train nơi cũ, không tính lại khi cập nhật.
- 6 expert, mỗi expert là mạng 1.536 → 32 → 1. Bộ chọn là một lớp tuyến tính với softmax. Điểm cuối là tổng có trọng số.
- AdamW, lr 0,001, weight decay 0,01, lô 256, dropout 0,2, cân bằng hai lớp bằng trọng số, thêm phạt nhỏ (0,01) để các expert được dùng đều. Tối đa 50 vòng, dừng theo 10% tách ra từ tập train nơi cũ.
- Model gốc dùng seed 0. Mức nhiễu dùng seed 1–5.

## 4. Chấm điểm ở TP.HCM

- Chia 5 phần theo người, cân theo nhãn và hệ máy, seed 20261222.
- Trong mỗi phần, model gốc báo k người theo ngưỡng của nó; mọi model khác lấy đúng k người điểm cao nhất.
- Mức phụ, định trước vì model gốc có thể báo gần hết hoặc gần như không ai: lặp lại với k = 57,9% mỗi phần, bằng tỉ lệ của phần mềm bản cũ (1.568 / 2.708).
- Kết quả mỗi người là trung bình 5 seed. Bootstrap ghép cặp theo người, 10.000 lần.

## 5. Các cách cập nhật

Tất cả xuất phát từ model gốc và chỉ học từ 4 phần còn lại của TP.HCM. Mỗi cách được thử đúng 6 cấu hình, chọn bằng kiểm tra chéo 4 phần bên trong tập học: lấy cấu hình bắt được nhiều người bệnh nhất ở cùng số xét nghiệm, bằng nhau thì lấy cấu hình mất ít hơn. Chọn bằng seed 1, rồi train 5 seed.

| Cách | 6 cấu hình | Ghi chú |
|---|---|---|
| Train lại toàn bộ | lr {0,0003; 0,001} × vòng {10; 20; 40} | Đây là "cập nhật" của Việc 3 |
| LwF | lr như trên × λ {0,3; 1; 3} | Chưng cất, nhiệt độ 2 |
| Focal Distillation | lr như trên × λ {0,3; 1; 3} | α = 1, β = 5 và khoảng cách trên logit, theo Yan 2021 |
| Mỗi nơi một nhánh | lr như trên × vòng {10; 20; 40} | Nhánh mới cho TP.HCM, nhánh cũ đứng yên |
| LoRA | lr {0,0001; 0,0003} × hạng {4; 8; 16} | Cần GPU, chạy riêng; chọn cấu hình bằng một lần chia thay vì 4 |
| **Của ta** | lr như trên × số expert {1; 2; 3} | Xem dưới |

Các cách không ghi số vòng thì dùng 20 vòng.

**Của ta:** thử cập nhật riêng từng expert, bộ chọn và expert khác đứng yên. Đếm số người được thêm và bị mất trên phần kiểm tra bên trong. Xếp hạng theo (được thêm − bị mất), bằng nhau thì ưu tiên mất ít hơn. Lấy m expert đầu bảng và cập nhật cùng lúc. Nếu không expert nào có hiệu số dương thì giữ nguyên model gốc.

**Đối chứng của riêng cách này:** cập nhật m expert chọn ngẫu nhiên. Nếu cách của ta không hơn đối chứng thì phải viết rõ là việc chọn expert không có tác dụng.

## 6. Kết luận nào được viết

Theo mục 7 của kế hoạch. Với 280 người bệnh, chênh lệch vài người giữa các cách nhiều khả năng không vượt được khoảng tin cậy; khi đó bài là bài đo lường.
